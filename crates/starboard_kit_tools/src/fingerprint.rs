//! Deterministic SHA-256 fingerprints for Switch runtime sources and generated C++.
//!
//! Byte-for-bit compatible with `kit/runtime-fingerprint.py` and `kit/generated_digest.py`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use starboard_arm32::sha256::Sha256;

pub const RUNTIME_FINGERPRINT_ROOTS: &[&str] = &[
    "CMakeLists.txt",
    "CMake/runtime-cvars.cmake",
    "CMake/sm3dl_target_defaults.cmake",
    "CMake/starboard_ctr_runtime.cmake",
    "CMake/Utils.cmake",
    "CMake/sm3dl",
    "kit/Containerfile",
    "kit/build-prebuilt-runtime.sh",
    "kit/fetch-deps.sh",
    "port/patch-switch-libgcc-unwind.py",
    "runtime/sm3dl_module",
    "runtime/three_ds_recomp",
    "tools/ctr_services/y2r_service.h",
    "tools/sm3dl/native_a32_runtime/mass_cpp",
    "tools/sm3dl/native_a32_runtime/sm3dl_aot_architectural_state.h",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_aarch64.h",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_fast.h",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_ops.cpp",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_a32_vfp_ops.h",
    "tools/sm3dl/native_a32_runtime/sm3dl_native_mtx3x4_kernel.h",
    "tools/sm3dl/native_a32_runtime/upstream/recomp",
    "tools/sm3dl/native_a32_runtime/upstream/sm3dl_a32_provenance.h",
    "tools/sm3dl/native_demo_host",
    "tools/sm3dl/native_game_runtime",
    "tools/sm3dl/native_pica_frontend",
    "tools/sm3dl/third_party",
    "tools/sm3dl/uam",
    "tools/sm3dl_release/cmake/TitleSupport.cmake",
    "tools/three_ds/input",
];

const IGNORED_DIRS: &[&str] = &["__pycache__", ".git", "build"];
const IGNORED_SUFFIXES: &[&str] = &[".pyc", ".pyo", ".o", ".a", ".elf", ".nro"];

fn to_hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xF) as usize] as char);
    }
    s
}

fn has_ignored_dir(rel: &Path) -> bool {
    rel.components().any(|c| {
        c.as_os_str()
            .to_str()
            .is_some_and(|s| IGNORED_DIRS.contains(&s))
    })
}

fn has_ignored_suffix(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    // Match Path.suffix semantics in Python (text from last '.' onward).
    if let Some(dot) = name.rfind('.') {
        if dot > 0 {
            let suffix = &name[dot..];
            return IGNORED_SUFFIXES.contains(&suffix);
        }
    }
    false
}

fn collect_files(repo: &Path, dir: &Path, out: &mut BTreeSet<String>) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("dir entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        let meta = fs::metadata(&path).map_err(|e| format!("stat {}: {e}", path.display()))?;
        if meta.is_dir() {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if IGNORED_DIRS.contains(&name) {
                    continue;
                }
            }
            collect_files(repo, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(repo)
                .map_err(|e| format!("strip_prefix {}: {e}", path.display()))?;
            if has_ignored_dir(rel) || has_ignored_suffix(&path) {
                continue;
            }
            let rel_posix = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.insert(rel_posix);
        }
    }
    Ok(())
}

/// Exact Rust port of `kit/runtime-fingerprint.py::compute_fingerprint`.
/// Note: Python's `sorted(set(paths))` compares Path tuples (component-by-component),
/// which we replicate faithfully by sorting path components rather than raw strings
/// (important when a sibling filename has a prefix like `foo-bar` vs `foo/bar`).
pub fn compute_runtime_fingerprint(repo: &Path) -> Result<String, String> {
    let mut rel_set = BTreeSet::<String>::new();
    for &rel in RUNTIME_FINGERPRINT_ROOTS {
        let target = repo.join(rel);
        if target.is_file() {
            rel_set.insert(rel.to_string());
        } else if target.is_dir() {
            collect_files(repo, &target, &mut rel_set)?;
        }
    }

    // Match Python Path.__lt__ (tuple of path parts).
    let mut sorted_rels: Vec<(Vec<&str>, &str)> = rel_set
        .iter()
        .map(|s| (s.split('/').collect::<Vec<_>>(), s.as_str()))
        .collect();
    sorted_rels.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    for (_, rel_posix) in sorted_rels {
        let full = repo.join(rel_posix);
        let data = fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
        hasher.update(rel_posix.as_bytes());
        hasher.update(b"\0");
        hasher.update(data.len().to_string().as_bytes());
        hasher.update(b"\0");
        hasher.update(&data);
        hasher.update(b"\0");
    }
    Ok(to_hex(&hasher.finalize()))
}

/// Exact Rust port of `kit/generated_digest.py`.
pub fn compute_generated_digest(dir: &Path) -> Result<String, String> {
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("dir entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.ends_with(".cpp") || name.ends_with(".h") {
            entries.push((name.to_string(), path));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = Sha256::new();
    for (name, path) in entries {
        let data = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        hasher.update(name.as_bytes());
        hasher.update(b"\0");
        hasher.update(&data);
    }
    Ok(to_hex(&hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn fingerprint_roots_include_starboard_ctr_runtime_cmake() {
        assert!(RUNTIME_FINGERPRINT_ROOTS.contains(&"CMake/starboard_ctr_runtime.cmake"));
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sb_fp_test_{nanos}"));
        let cmake_dir = dir.join("CMake");
        fs::create_dir_all(&cmake_dir).unwrap();
        let target = cmake_dir.join("starboard_ctr_runtime.cmake");
        fs::write(&target, b"# initial\n").unwrap();
        let fp1 = compute_runtime_fingerprint(&dir).unwrap();
        fs::write(&target, b"# modified\n").unwrap();
        let fp2 = compute_runtime_fingerprint(&dir).unwrap();
        assert_ne!(fp1, fp2);
        let _ = fs::remove_dir_all(&dir);
    }
}
