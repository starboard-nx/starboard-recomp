//! Build script for `starboard_kit_tools`.
//!
//! Reads nothing outside this workspace except what the environment names:
//! per-title single-binary setup releases embed a specific `starboard-game.json`
//! via `STARBOARD_GAME_CONFIG=/path/to/starboard-game.json`.

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_embedded_game_config)");
    println!("cargo:rustc-check-cfg=cfg(has_embedded_default_shader)");
    println!("cargo:rustc-check-cfg=cfg(has_embedded_extra_fragment_states)");
    println!("cargo:rerun-if-env-changed=STARBOARD_GAME_CONFIG");
    println!("cargo:rerun-if-env-changed=STARBOARD_DEFAULT_SHADER_GLSL");
    println!("cargo:rerun-if-env-changed=STARBOARD_EXTRA_FRAGMENT_STATES");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    // 1. Optional embedded starboard-game.json
    let explicit_cfg = env::var_os("STARBOARD_GAME_CONFIG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(ref cfg_path) = explicit_cfg {
        println!("cargo:rerun-if-changed={}", cfg_path.display());
        let data = fs::read(cfg_path).unwrap_or_else(|e| {
            panic!(
                "failed to read STARBOARD_GAME_CONFIG {}: {e}",
                cfg_path.display()
            )
        });
        // A hash that is not 64 hex digits can never match a dump. Say so at
        // build time (a warning: the build still has to succeed so the other
        // releases keep working); the embedded-config tests fail on it.
        for (field, value) in manifest_hashes(&String::from_utf8_lossy(&data)) {
            if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
                println!(
                    "cargo:warning={}: {field} \"{value}\" is not a SHA-256 (64 hex digits, found {})",
                    cfg_path.display(),
                    value.chars().count()
                );
            }
        }
        fs::write(out_dir.join("embedded_game_config.json"), data)
            .expect("write OUT_DIR/embedded_game_config.json");
        println!("cargo:rustc-cfg=has_embedded_game_config");
    }

    // 2. Default OpenGL shader template packed into resources.o2r
    let explicit_shader = env::var_os("STARBOARD_DEFAULT_SHADER_GLSL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let local_asset_shader = {
        let p = manifest_dir.join("assets").join("default.shader.glsl");
        if p.is_file() {
            Some(p)
        } else {
            None
        }
    };
    let chosen_shader = explicit_shader.or(local_asset_shader);
    if let Some(shader_path) = chosen_shader {
        println!("cargo:rerun-if-changed={}", shader_path.display());
        let data = fs::read(&shader_path).unwrap_or_else(|e| {
            panic!(
                "failed to read default.shader.glsl {}: {e}",
                shader_path.display()
            )
        });
        fs::write(out_dir.join("default.shader.glsl"), data)
            .expect("write OUT_DIR/default.shader.glsl");
        println!("cargo:rustc-cfg=has_embedded_default_shader");
    }

    // 3. Optional embedded extra_fragment_states.txt (explicit env var, or sibling of
    //    STARBOARD_GAME_CONFIG in the title kit directory when env var is unset).
    let chosen_extra_states = match env::var_os("STARBOARD_EXTRA_FRAGMENT_STATES") {
        Some(v) if v.is_empty() => None,
        Some(v) => Some(PathBuf::from(v)),
        None => explicit_cfg.as_ref().and_then(|cfg_path| {
            let parent = cfg_path.parent()?;
            let sibling = parent.join("extra_fragment_states.txt");
            if sibling.is_file() {
                Some(sibling)
            } else {
                if parent.is_dir() {
                    println!("cargo:rerun-if-changed={}", parent.display());
                }
                None
            }
        }),
    };
    if let Some(extra_path) = chosen_extra_states {
        println!("cargo:rerun-if-changed={}", extra_path.display());
        let data = fs::read(&extra_path).unwrap_or_else(|e| {
            panic!(
                "failed to read extra_fragment_states.txt {}: {e}",
                extra_path.display()
            )
        });
        if !data.is_empty() {
            fs::write(out_dir.join("embedded_extra_fragment_states.txt"), data)
                .expect("write OUT_DIR/embedded_extra_fragment_states.txt");
            println!("cargo:rustc-cfg=has_embedded_extra_fragment_states");
        }
    }
}

/// Every `"code_sha256"` / `"exheader_sha256"` string value in a manifest's
/// text, in order, with its field name.
fn manifest_hashes(text: &str) -> Vec<(&'static str, String)> {
    let mut found = Vec::new();
    for field in ["code_sha256", "exheader_sha256"] {
        let key = format!("\"{field}\"");
        let mut rest = text;
        while let Some(pos) = rest.find(&key) {
            rest = &rest[pos + key.len()..];
            let after_colon = match rest.trim_start().strip_prefix(':') {
                Some(v) => v.trim_start(),
                None => continue,
            };
            if let Some(value) = after_colon.strip_prefix('"').and_then(|v| v.split('"').next()) {
                found.push((field, value.to_string()));
            }
        }
    }
    found
}
