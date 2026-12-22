//! Zero-dependency loader for `starboard-game.json` game port manifests.
//!
//! Decouples `starboard-recomp` (`starboard_arm32_to_a64` + `starboard_kit_tools`)
//! from any specific 3DS game so every title under Starboard supplies its
//! own supported dump hashes, native-override ABI access summaries, host-written
//! `.text` literal exclusions, SD card paths, and default Switch config files.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::abi::ExternalAccess;
use crate::json_loader::{parse_json, JVal};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupportedGameVersion {
    pub name: String,
    pub code_sha256: String,
    pub exheader_sha256: String,
    /// This release's own `external_access` table, when its addresses differ
    /// from the top-level one (another region's build of the same game).
    pub external_access: Option<HashMap<u32, ExternalAccess>>,
    /// This release's own `excluded_literal_ranges`, likewise.
    pub excluded_literal_ranges: Option<Vec<(u32, u32)>>,
}

#[derive(Debug, Clone)]
pub struct StarboardGameConfig {
    pub schema_version: u32,
    pub slug: String,
    pub display_name: String,
    pub sd_dir: String,
    pub nro_name: String,
    pub plugin_name: String,
    pub process_manifest_name: String,
    pub updater_manifest_url: String,
    pub supported_versions: Vec<SupportedGameVersion>,
    pub external_access: HashMap<u32, ExternalAccess>,
    pub excluded_literal_ranges: Vec<(u32, u32)>,
    pub default_config: Vec<(String, String)>,
}

fn parse_u32_val(v: &JVal, field: &str) -> Result<u32, String> {
    if let Some(n) = v.as_u32() {
        return Ok(n);
    }
    if let Some(s) = v.as_str() {
        let trimmed = s.trim();
        if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
            return u32::from_str_radix(hex, 16)
                .map_err(|e| format!("invalid hex u32 for '{field}' ('{s}'): {e}"));
        }
        return trimmed
            .parse::<u32>()
            .map_err(|e| format!("invalid u32 for '{field}' ('{s}'): {e}"));
    }
    Err(format!("expected integer or hex string for '{field}'"))
}

fn parse_u16_val(v: &JVal, field: &str) -> Result<u16, String> {
    let n = parse_u32_val(v, field)?;
    u16::try_from(n).map_err(|_| format!("value 0x{n:x} out of u16 range for '{field}'"))
}

fn parse_external_access(
    arr_val: &JVal,
    label: &str,
    field: &str,
) -> Result<HashMap<u32, ExternalAccess>, String> {
    let mut external_access = HashMap::new();
    let arr = arr_val
        .as_arr()
        .ok_or_else(|| format!("{label}: '{field}' must be an array"))?;
    for (idx, item) in arr.iter().enumerate() {
        let addr_val = item
            .get("address")
            .ok_or_else(|| format!("{label}: {field}[{idx}] missing 'address'"))?;
        let address = parse_u32_val(addr_val, "external_access.address")?;
        let in_gpr_mask = match item.get("in_gpr_mask") {
            Some(v) => parse_u16_val(v, "external_access.in_gpr_mask")?,
            None => 0xFFFF,
        };
        let out_gpr_mask = match item.get("out_gpr_mask") {
            Some(v) => parse_u16_val(v, "external_access.out_gpr_mask")?,
            None => 0xFFFF,
        };
        let in_flags = item.get("in_flags").and_then(|v| v.as_bool()).unwrap_or(false);
        let out_flags = item.get("out_flags").and_then(|v| v.as_bool()).unwrap_or(false);
        let touches_vfp = item.get("touches_vfp").and_then(|v| v.as_bool()).unwrap_or(false);
        external_access.insert(
            address,
            ExternalAccess {
                in_gpr_mask,
                out_gpr_mask,
                in_flags,
                out_flags,
                touches_vfp,
            },
        );
    }
    Ok(external_access)
}

fn parse_excluded_literal_ranges(
    arr_val: &JVal,
    label: &str,
    field: &str,
) -> Result<Vec<(u32, u32)>, String> {
    let arr = arr_val
        .as_arr()
        .ok_or_else(|| format!("{label}: '{field}' must be an array"))?;
    let mut ranges = Vec::new();
    for (idx, item) in arr.iter().enumerate() {
        let start_val = item
            .get("start")
            .ok_or_else(|| format!("{label}: {field}[{idx}] missing 'start'"))?;
        let len_val = item
            .get("len")
            .ok_or_else(|| format!("{label}: {field}[{idx}] missing 'len'"))?;
        let start = parse_u32_val(start_val, "excluded_literal_ranges.start")?;
        let len = parse_u32_val(len_val, "excluded_literal_ranges.len")?;
        ranges.push((start, len));
    }
    Ok(ranges)
}

/// Whether `value` is a SHA-256 as the manifests write it: exactly 64 hex digits.
pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The title ID a supported release's name carries ("..., title
/// 0004000000053F00)"): a run of exactly 16 hex digits, upper-cased. Dump
/// verification falls back to it when only the ExHeader differs, so a name
/// without one loses that match.
pub fn title_id_in_version_name(name: &str) -> Option<String> {
    let bytes = name.as_bytes();
    let mut start = 0;
    while start < bytes.len() {
        if !bytes[start].is_ascii_hexdigit() {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
            end += 1;
        }
        let bounded = (start == 0 || !bytes[start - 1].is_ascii_alphanumeric())
            && (end == bytes.len() || !bytes[end].is_ascii_alphanumeric());
        if end - start == 16 && bounded {
            return Some(name[start..end].to_ascii_uppercase());
        }
        start = end;
    }
    None
}

/// What is wrong with one supported release's identity fields, as messages
/// naming the release; empty when it is well formed. A hash that is not 64 hex
/// digits can never equal a dump's, so the entry silently stops matching.
pub fn supported_version_problems(
    name: &str,
    code_sha256: &str,
    exheader_sha256: &str,
) -> Vec<String> {
    let mut problems = Vec::new();
    for (field, value) in [("code_sha256", code_sha256), ("exheader_sha256", exheader_sha256)] {
        if !is_sha256_hex(value) {
            problems.push(format!(
                "'{name}': {field} is not a SHA-256 (64 hex digits, found {} characters)",
                value.chars().count()
            ));
        }
    }
    if title_id_in_version_name(name).is_none() {
        problems.push(format!("'{name}': the name carries no 16-digit title ID"));
    }
    problems
}

impl StarboardGameConfig {
    /// Every malformed identity field among the supported releases, and every
    /// release listed twice; empty for a well-formed manifest. Parsing accepts
    /// such a manifest (a release build must still run), so release checks and
    /// tests call this.
    pub fn supported_version_problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        for (idx, v) in self.supported_versions.iter().enumerate() {
            problems.extend(supported_version_problems(&v.name, &v.code_sha256, &v.exheader_sha256));
            let repeated = self.supported_versions[..idx].iter().any(|earlier| {
                earlier.code_sha256.eq_ignore_ascii_case(&v.code_sha256)
                    && earlier.exheader_sha256.eq_ignore_ascii_case(&v.exheader_sha256)
            });
            if repeated {
                problems.push(format!("'{}': listed twice (same code and ExHeader hashes)", v.name));
            }
        }
        problems
    }

    /// The external-access table and excluded literal ranges for the code.bin
    /// with this SHA-256 (hex): a supported release's own tables where its
    /// entry has them, otherwise the top-level ones.
    pub fn tables_for_code_sha256(
        &self,
        code_sha256: &str,
    ) -> (HashMap<u32, ExternalAccess>, Vec<(u32, u32)>) {
        let version = self
            .supported_versions
            .iter()
            .find(|v| v.code_sha256.eq_ignore_ascii_case(code_sha256));
        let external = version
            .and_then(|v| v.external_access.clone())
            .unwrap_or_else(|| self.external_access.clone());
        let excluded = version
            .and_then(|v| v.excluded_literal_ranges.clone())
            .unwrap_or_else(|| self.excluded_literal_ranges.clone());
        (external, excluded)
    }
}

fn validate_safe_rel_path(value: &str, field: &str) -> Result<(), String> {
    if value.is_empty()
        || value.starts_with('/')
        || value.starts_with('\\')
        || value.contains('\\')
        || value.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(format!("invalid relative path for '{field}': '{value}'"));
    }
    Ok(())
}

fn validate_safe_filename(value: &str, field: &str) -> Result<(), String> {
    if value.is_empty()
        || value.contains('/')
        || value.contains('\\')
        || value == "."
        || value == ".."
    {
        return Err(format!("invalid filename for '{field}': '{value}'"));
    }
    Ok(())
}

/// Parse a `starboard-game.json` document from a UTF-8 string.
pub fn parse_game_config_str(text: &str, label: &str) -> Result<StarboardGameConfig, String> {
    let root = parse_json(text.as_bytes()).map_err(|e| format!("parse {label}: {e}"))?;
    if root.as_obj().is_none() {
        return Err(format!("{label}: top-level JSON value must be an object"));
    }

    let schema_version = match root.get("schema_version") {
        Some(v) => parse_u32_val(v, "schema_version")?,
        None => 1,
    };
    if schema_version != 1 {
        return Err(format!(
            "{label}: unsupported schema_version {schema_version} (expected 1)"
        ));
    }

    let slug = root
        .get("slug")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("{label}: missing string field 'slug'"))?
        .trim()
        .to_string();
    if slug.is_empty()
        || !slug
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!("{label}: invalid slug '{slug}'"));
    }

    let display_name = root
        .get("display_name")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| slug.clone());

    let sd_dir = root
        .get("sd_dir")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("switch/{slug}"));
    validate_safe_rel_path(&sd_dir, "sd_dir")?;

    let nro_name = root
        .get("nro_name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("{slug}.nro"));
    validate_safe_filename(&nro_name, "nro_name")?;

    let plugin_name = root
        .get("plugin_name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("{slug}_title_aot.so"));
    validate_safe_filename(&plugin_name, "plugin_name")?;

    let process_manifest_name = root
        .get("process_manifest_name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("{slug}_native_process_manifest.json"));
    validate_safe_filename(&process_manifest_name, "process_manifest_name")?;

    let updater_manifest_url = root
        .get("updater_manifest_url")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let mut supported_versions = Vec::new();
    if let Some(arr_val) = root.get("supported_versions") {
        let arr = arr_val
            .as_arr()
            .ok_or_else(|| format!("{label}: 'supported_versions' must be an array"))?;
        for (idx, item) in arr.iter().enumerate() {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{label}: supported_versions[{idx}] missing 'name'"))?
                .to_string();
            let code_sha256 = item
                .get("code_sha256")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{label}: supported_versions[{idx}] missing 'code_sha256'"))?
                .to_ascii_lowercase();
            let exheader_sha256 = item
                .get("exheader_sha256")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    format!("{label}: supported_versions[{idx}] missing 'exheader_sha256'")
                })?
                .to_ascii_lowercase();
            let external_access = match item.get("external_access") {
                Some(v) => Some(parse_external_access(
                    v,
                    label,
                    &format!("supported_versions[{idx}].external_access"),
                )?),
                None => None,
            };
            let excluded_literal_ranges = match item.get("excluded_literal_ranges") {
                Some(v) => Some(parse_excluded_literal_ranges(
                    v,
                    label,
                    &format!("supported_versions[{idx}].excluded_literal_ranges"),
                )?),
                None => None,
            };
            supported_versions.push(SupportedGameVersion {
                name,
                code_sha256,
                exheader_sha256,
                external_access,
                excluded_literal_ranges,
            });
        }
    }

    let external_access = match root.get("external_access") {
        Some(v) => parse_external_access(v, label, "external_access")?,
        None => HashMap::new(),
    };
    let excluded_literal_ranges = match root.get("excluded_literal_ranges") {
        Some(v) => parse_excluded_literal_ranges(v, label, "excluded_literal_ranges")?,
        None => Vec::new(),
    };

    let mut default_config = Vec::new();
    if let Some(cfg_val) = root.get("default_config") {
        let entries = cfg_val
            .as_obj()
            .ok_or_else(|| format!("{label}: 'default_config' must be an object"))?;
        for (k, v) in entries {
            validate_safe_filename(k, "default_config key")?;
            let val_str = v
                .as_str()
                .ok_or_else(|| format!("{label}: default_config['{k}'] must be a string"))?;
            default_config.push((k.clone(), val_str.to_string()));
        }
    }

    Ok(StarboardGameConfig {
        schema_version,
        slug,
        display_name,
        sd_dir,
        nro_name,
        plugin_name,
        process_manifest_name,
        updater_manifest_url,
        supported_versions,
        external_access,
        excluded_literal_ranges,
        default_config,
    })
}

/// Load a `starboard-game.json` file from disk.
pub fn load_game_config(path: &Path) -> Result<StarboardGameConfig, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let cfg = parse_game_config_str(&text, &path.display().to_string())?;
    for problem in cfg.supported_version_problems() {
        eprintln!("warning: {}: {problem}", path.display());
    }
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{sm3dl_default_excluded_literal_ranges, sm3dl_default_external_access};

    #[test]
    fn sm3dl_starboard_game_json_matches_builtin_tables() {
        let raw = r#"{
            "schema_version": 1,
            "slug": "sm3dl",
            "display_name": "Super Mario 3D Land",
            "sd_dir": "switch/sm3dl",
            "nro_name": "sm3dl.nro",
            "plugin_name": "sm3dl_title_aot.so",
            "process_manifest_name": "sm3dl_native_process_manifest.json",
            "supported_versions": [
                {
                    "name": "Europe, v0 (CTR-P-AREP, title 0004000000053F00)",
                    "code_sha256": "e1d7e188ff88467df776c17cec45c44857fadf5b699944baa8cddcae7d939e64",
                    "exheader_sha256": "f5268dc8ded67760359a9290d835daa0b7b2ae07c318dfd3f7076a781083b229"
                }
            ],
            "external_access": [
                { "address": "0x00307BD8", "in_gpr_mask": "0x600F", "out_gpr_mask": "0x0000" },
                { "address": "0x0036C174", "in_gpr_mask": "0x4007", "out_gpr_mask": "0x0006" },
                { "address": "0x00372224", "in_gpr_mask": "0x4003", "out_gpr_mask": "0x0000" },
                { "address": "0x003A0D38", "in_gpr_mask": "0x4001", "out_gpr_mask": "0x0003" }
            ],
            "excluded_literal_ranges": [
                { "start": "0x003CC430", "len": 4 },
                { "start": "0x004673BC", "len": 4 },
                { "start": "0x00467688", "len": 4 },
                { "start": "0x002F0404", "len": 4 },
                { "start": "0x002F0410", "len": 4 },
                { "start": "0x0044262C", "len": 4 },
                { "start": "0x0044264C", "len": 4 },
                { "start": "0x0042D9F0", "len": 4 }
            ],
            "default_config": {
                "deko3d_swapchain_images": "4\n",
                "fps60": "1\n",
                "gpu_raw_copies": "1\n",
                "gx_worker": "1\n",
                "renderer": "deko3d\n",
                "resolution_scale": "3\n",
                "resolution_scale_docked": "4.5\n",
                "shader_fast": "1\n",
                "skip_right_eye": "1\n",
                "video_capture": ""
            }
        }"#;
        let cfg = parse_game_config_str(raw, "sm3dl fixture").expect("parse sm3dl");
        assert_eq!(cfg.schema_version, 1);
        assert_eq!(cfg.slug, "sm3dl");
        assert_eq!(cfg.display_name, "Super Mario 3D Land");
        assert_eq!(cfg.sd_dir, "switch/sm3dl");
        assert_eq!(cfg.nro_name, "sm3dl.nro");
        assert_eq!(cfg.plugin_name, "sm3dl_title_aot.so");
        assert_eq!(cfg.process_manifest_name, "sm3dl_native_process_manifest.json");
        assert_eq!(cfg.supported_versions.len(), 1);
        assert_eq!(cfg.default_config.len(), 10);

        let builtin_ext = sm3dl_default_external_access();
        assert_eq!(cfg.external_access.len(), builtin_ext.len());
        for (addr, exp) in &builtin_ext {
            let got = cfg.external_access.get(addr).expect("missing addr");
            assert_eq!(got.in_gpr_mask, exp.in_gpr_mask);
            assert_eq!(got.out_gpr_mask, exp.out_gpr_mask);
            assert_eq!(got.in_flags, exp.in_flags);
            assert_eq!(got.out_flags, exp.out_flags);
            assert_eq!(got.touches_vfp, exp.touches_vfp);
        }
        assert_eq!(
            cfg.excluded_literal_ranges,
            sm3dl_default_excluded_literal_ranges()
        );
    }

    #[test]
    fn minimal_other_title_config_fills_sensible_defaults() {
        let raw = r#"{ "slug": "demo3ds", "display_name": "Demo 3DS Title" }"#;
        let cfg = parse_game_config_str(raw, "demo").expect("parse minimal");
        assert_eq!(cfg.schema_version, 1);
        assert_eq!(cfg.sd_dir, "switch/demo3ds");
        assert_eq!(cfg.nro_name, "demo3ds.nro");
        assert_eq!(cfg.plugin_name, "demo3ds_title_aot.so");
        assert_eq!(cfg.process_manifest_name, "demo3ds_native_process_manifest.json");
        assert!(cfg.external_access.is_empty());
        assert!(cfg.excluded_literal_ranges.is_empty());
        assert!(cfg.supported_versions.is_empty());
        assert!(cfg.default_config.is_empty());
    }

    #[test]
    fn rejects_bad_schema_and_path_traversal() {
        let bad_ver = r#"{ "schema_version": 2, "slug": "x" }"#;
        assert!(parse_game_config_str(bad_ver, "v2").is_err());

        let bad_sd = r#"{ "slug": "x", "sd_dir": "../escape" }"#;
        assert!(parse_game_config_str(bad_sd, "sd").is_err());

        let bad_nro = r#"{ "slug": "x", "nro_name": "sub/x.nro" }"#;
        assert!(parse_game_config_str(bad_nro, "nro").is_err());
    }

    #[test]
    fn a_release_can_carry_its_own_tables() {
        let text = r#"{
            "schema_version": 1, "slug": "demo", "display_name": "Demo",
            "sd_dir": "switch/demo", "nro_name": "demo.nro", "plugin_name": "demo.so",
            "supported_versions": [
                {"name": "A", "code_sha256": "AA", "exheader_sha256": "a1"},
                {"name": "B", "code_sha256": "bb", "exheader_sha256": "b1",
                 "external_access": [{"address": "0x1000", "in_gpr_mask": "0x4001", "out_gpr_mask": "0x0001"}]},
                {"name": "C", "code_sha256": "cc", "exheader_sha256": "c1",
                 "excluded_literal_ranges": [{"start": "0x2004", "len": 4}]}
            ],
            "external_access": [{"address": "0x1008", "in_gpr_mask": "0x4001", "out_gpr_mask": "0x0001"}],
            "excluded_literal_ranges": [{"start": "0x200C", "len": 4}]
        }"#;
        let cfg = parse_game_config_str(text, "test").expect("parse");
        let (a_ext, a_excl) = cfg.tables_for_code_sha256("aa");
        assert_eq!(a_ext.keys().copied().collect::<Vec<_>>(), vec![0x1008]);
        assert_eq!(a_excl, vec![(0x200C, 4)]);
        let (b_ext, b_excl) = cfg.tables_for_code_sha256("BB");
        assert_eq!(b_ext.keys().copied().collect::<Vec<_>>(), vec![0x1000]);
        assert_eq!(b_excl, vec![(0x200C, 4)], "B keeps the top-level ranges");
        let (c_ext, c_excl) = cfg.tables_for_code_sha256("cc");
        assert_eq!(c_ext.keys().copied().collect::<Vec<_>>(), vec![0x1008], "C keeps the top-level table");
        assert_eq!(c_excl, vec![(0x2004, 4)]);
        let (other_ext, other_excl) = cfg.tables_for_code_sha256("dd");
        assert_eq!(other_ext.len(), 1);
        assert_eq!(other_excl, vec![(0x200C, 4)]);
        assert!(parse_game_config_str(
            &text.replace(r#""excluded_literal_ranges": [{"start": "0x2004", "len": 4}]"#,
                          r#""excluded_literal_ranges": {"start": 1}"#),
            "test"
        )
        .unwrap_err()
        .contains("supported_versions[2].excluded_literal_ranges"));
    }

    #[test]
    fn malformed_release_identity_fields_are_reported() {
        assert!(is_sha256_hex(&"aB".repeat(32)));
        assert!(!is_sha256_hex(&"ab".repeat(32)[1..]), "63 digits");
        assert!(!is_sha256_hex(&format!("{}g", &"ab".repeat(32)[1..])), "not hex");
        assert!(!is_sha256_hex(""));

        assert_eq!(
            title_id_in_version_name("China (CTR-N-JREC, title 0004000000089f00)").as_deref(),
            Some("0004000000089F00")
        );
        assert_eq!(title_id_in_version_name("0004000000053F00").as_deref(), Some("0004000000053F00"));
        // Neither a 15- or 17-digit run nor part of a longer word is a title ID.
        assert_eq!(title_id_in_version_name("title 000400000005300"), None);
        assert_eq!(title_id_in_version_name("title 00040000000530000"), None);
        assert_eq!(title_id_in_version_name("x0004000000053F00"), None);
        assert_eq!(title_id_in_version_name("Europe, v0 (CTR-P-AREP)"), None);

        let good = "ab".repeat(32);
        // One digit dropped from an ExHeader hash: the entry would never match strictly.
        let short = &good[1..];
        let text = format!(
            r#"{{ "slug": "demo", "supported_versions": [
                {{"name": "Europe (title 0004000000053F00)", "code_sha256": "{good}", "exheader_sha256": "{good}"}},
                {{"name": "China (title 0004000000089F00)", "code_sha256": "{good}", "exheader_sha256": "{short}"}},
                {{"name": "Unnamed", "code_sha256": "{good}", "exheader_sha256": "{good}"}}
            ] }}"#
        );
        let cfg = parse_game_config_str(&text, "test").expect("a malformed hash still parses");
        let problems = cfg.supported_version_problems();
        assert_eq!(problems.len(), 3, "{problems:?}");
        assert!(problems[0].contains("'China (title 0004000000089F00)': exheader_sha256"), "{problems:?}");
        assert!(problems[0].contains("found 63 characters"), "{problems:?}");
        assert!(problems[1].contains("'Unnamed': the name carries no 16-digit title ID"), "{problems:?}");
        assert!(problems[2].contains("'Unnamed': listed twice"), "{problems:?}");

        let clean = parse_game_config_str(
            &format!(
                r#"{{ "slug": "demo", "supported_versions": [
                    {{"name": "Europe (title 0004000000053F00)", "code_sha256": "{good}", "exheader_sha256": "{good}"}}
                ] }}"#
            ),
            "test",
        )
        .unwrap();
        assert!(clean.supported_version_problems().is_empty());
    }
}
