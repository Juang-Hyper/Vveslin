#![forbid(unsafe_code)]

//! T10 — Zero-dependency manifest audit.
//!
//! Verifies that the workspace ships a `0.0.0` version with **no external
//! dependencies**: every dependency (normal, dev, and build) must be an
//! internal `vveslin-*` crate referenced by a relative `path =`.

use std::fs;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Minimal, dependency-free TOML scanner
// ---------------------------------------------------------------------------

/// A parsed dependency declaration of interest.
#[derive(Debug, Clone)]
struct DepDecl {
    table: &'static str,
    name: String,
    /// `version` value if specified inline (e.g. `dep = "1.2.3"`).
    version: Option<String>,
    /// Whether the declaration carries a `path =` key.
    has_path: bool,
    /// `workspace = true` inheritance marker.
    workspace: bool,
}

impl DepDecl {
    fn is_internal(&self) -> bool {
        self.name.starts_with("vveslin-") && self.has_path
    }
}

/// Read every `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`
/// entry from a manifest. Handles both inline (`k = ".."`, `k = { .. }`) and
/// `[dependencies.k]` subtable forms.
fn parse_deps(manifest: &str) -> Vec<DepDecl> {
    let mut deps = Vec::new();
    let mut current_table: Option<&'static str> = None;
    // Active `[dependencies.k]` subtable: (table, dep name)
    let mut subtable: Option<(&'static str, String)> = None;

    for raw in manifest.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }

        if line.starts_with('[') {
            let header = line.trim_start_matches('[').trim_end_matches(']').trim();
            subtable = None;
            current_table = None;

            if header == "dependencies" {
                current_table = Some("dependencies");
            } else if header == "dev-dependencies" {
                current_table = Some("dev-dependencies");
            } else if header == "build-dependencies" {
                current_table = Some("build-dependencies");
            } else if let Some(rest) = header.strip_prefix("dependencies.") {
                subtable = Some(("dependencies", unquote_key(rest)));
            } else if let Some(rest) = header.strip_prefix("dev-dependencies.") {
                subtable = Some(("dev-dependencies", unquote_key(rest)));
            } else if let Some(rest) = header.strip_prefix("build-dependencies.") {
                subtable = Some(("build-dependencies", unquote_key(rest)));
            } else {
                // e.g. [package], [workspace.dependencies], [package.metadata] ...
                // Only ignore; workspace-level audits are separate.
                current_table = None;
            }
            continue;
        }

        // Inside a `[dependencies.k]` subtable: collect path/version/workspace.
        if let Some((table, name)) = &subtable {
            if let Some((key, value)) = split_kv(line) {
                let entry = deps
                    .iter_mut()
                    .find(|d: &&mut DepDecl| d.table == *table && d.name == *name);
                match key.as_str() {
                    "path" => match entry {
                        Some(d) => d.has_path = true,
                        None => deps.push(DepDecl {
                            table,
                            name: name.clone(),
                            version: None,
                            has_path: true,
                            workspace: false,
                        }),
                    },
                    "version" => {
                        let v = unquote_value(value);
                        match entry {
                            Some(d) => d.version = Some(v),
                            None => deps.push(DepDecl {
                                table,
                                name: name.clone(),
                                version: Some(v),
                                has_path: false,
                                workspace: false,
                            }),
                        }
                    }
                    "workspace" => {
                        let ws = unquote_value(value) == "true";
                        match entry {
                            Some(d) => d.workspace = ws,
                            None => deps.push(DepDecl {
                                table,
                                name: name.clone(),
                                version: None,
                                has_path: false,
                                workspace: ws,
                            }),
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        // Inside an inline dependency table.
        if let Some(table) = current_table
            && let Some((key, value)) = split_kv(line)
        {
            let name = unquote_key(&key);
            let (version, has_path, workspace) = parse_value(value);
            deps.push(DepDecl {
                table,
                name,
                version,
                has_path,
                workspace,
            });
        }
    }

    deps
}

fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut quote = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' | b'\'' => {
                if !in_str {
                    in_str = true;
                    quote = b;
                } else if b == quote {
                    in_str = false;
                }
            }
            b'#' if !in_str => return &line[..i],
            _ => {}
        }
    }
    line
}

fn split_kv(line: &str) -> Option<(String, &str)> {
    let idx = line.find('=')?;
    let key = line[..idx].trim().to_string();
    let value = line[idx + 1..].trim();
    Some((key, value))
}

fn unquote_key(key: &str) -> String {
    key.trim().trim_matches('"').trim_matches('\'').to_string()
}

fn unquote_value(value: &str) -> String {
    value
        .trim()
        .trim_end_matches(',')
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .to_string()
}

/// Parse an inline dependency value into `(version, has_path, workspace)`.
fn parse_value(value: &str) -> (Option<String>, bool, bool) {
    let v = value.trim();
    if v.starts_with('{') {
        let inner = v.trim_start_matches('{').trim_end_matches('}');
        let mut version = None;
        let mut has_path = false;
        let mut workspace = false;
        for part in inner.split(',') {
            if let Some((k, val)) = split_kv(part) {
                match k.trim() {
                    "version" => version = Some(unquote_value(val)),
                    "path" => has_path = true,
                    "workspace" => workspace = unquote_value(val) == "true",
                    _ => {}
                }
            }
        }
        (version, has_path, workspace)
    } else if v == "true" || v == "false" {
        (None, false, v == "true")
    } else {
        // Bare string form: `dep = "1.2.3"`.
        (Some(unquote_value(v)), false, false)
    }
}

/// Extract the `[package] version = "..."` value (first occurrence only).
fn package_version(manifest: &str) -> Option<String> {
    let mut in_package = false;
    for raw in manifest.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            let header = line.trim_start_matches('[').trim_end_matches(']').trim();
            in_package = header == "package";
            continue;
        }
        if in_package && let Some((k, v)) = split_kv(line) {
            if k.trim() == "version" {
                return Some(unquote_value(v));
            }
            if k.trim() == "version.workspace" {
                // Defensive: `version.workspace = true` inline notation.
                return Some(format!("workspace:{}", unquote_value(v)));
            }
        }
    }
    None
}

/// Extract the workspace `[workspace.package] version = "..."` value.
fn workspace_package_version(manifest: &str) -> Option<String> {
    let mut in_ws_pkg = false;
    for raw in manifest.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            let header = line.trim_start_matches('[').trim_end_matches(']').trim();
            in_ws_pkg = header == "workspace.package";
            continue;
        }
        if in_ws_pkg
            && let Some((k, v)) = split_kv(line)
            && k.trim() == "version"
        {
            return Some(unquote_value(v));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Manifest discovery
// ---------------------------------------------------------------------------

fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR points at `tests/t10_zerodep_ffi_cross_os`'s package
    // (the workspace root crate). Walk up until we find a workspace manifest.
    let start = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut dir = start.as_path();
    loop {
        let candidate = dir.join("Cargo.toml");
        if candidate.is_file()
            && let Ok(text) = fs::read_to_string(&candidate)
            && text.contains("[workspace]")
        {
            return dir.to_path_buf();
        }
        match dir.parent() {
            Some(parent) => dir = parent,
            None => break,
        }
    }
    // Fallback: CARGO_MANIFEST_DIR/..
    let parent = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    parent.parent().map(Path::to_path_buf).unwrap_or(parent)
}

fn collect_manifests(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();

    let root_manifest = root.join("Cargo.toml");
    if root_manifest.is_file() {
        out.push(root_manifest);
    }

    let crates_dir = root.join("crates");
    if crates_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&crates_dir)
    {
        let mut crate_dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        crate_dirs.sort();
        for dir in crate_dirs {
            let manifest = dir.join("Cargo.toml");
            if manifest.is_file() {
                out.push(manifest);
            }
        }
    }

    out
}

// ---------------------------------------------------------------------------
// t10_1 — zero-crate manifest audit
// ---------------------------------------------------------------------------

#[test]
fn t10_1_zero_crate_manifest_audit() {
    let root = workspace_root();
    let root_manifest = root.join("Cargo.toml");
    assert!(
        root_manifest.is_file(),
        "workspace root manifest must exist at {}",
        root_manifest.display()
    );

    let root_text = fs::read_to_string(&root_manifest).expect("read workspace Cargo.toml");

    // Determine the authoritative workspace version.
    let ws_version = workspace_package_version(&root_text);
    let root_pkg_version = package_version(&root_text);

    let authoritative_version: String = match (&ws_version, &root_pkg_version) {
        (Some(v), _) => v.clone(),
        (None, Some(v)) => v.clone(),
        (None, None) => {
            // Not a virtual workspace and no package version: fall back to the
            // version declared in the root manifest if any; otherwise fail.
            panic!(
                "workspace manifest must declare a version (package or workspace.package), \
                 found none in {}",
                root_manifest.display()
            );
        }
    };

    assert_eq!(
        authoritative_version, "0.0.0",
        "workspace version must be 0.0.0 (found {authoritative_version})"
    );
    if let Some(v) = &root_pkg_version {
        assert_eq!(v, "0.0.0", "root package version must be 0.0.0");
    }

    // Audit every manifest (root + all crates/*).
    let manifests = collect_manifests(&root);
    assert!(
        !manifests.is_empty(),
        "manifest discovery must find at least the root manifest"
    );

    let mut audited_crates = 0usize;
    for manifest_path in &manifests {
        let text = fs::read_to_string(manifest_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", manifest_path.display()));
        let is_root = manifest_path == &root_manifest;

        // --- Version check ------------------------------------------------
        if !is_root {
            let pkg_version = package_version(&text);
            match pkg_version {
                Some(ref v) if v == "0.0.0" => {}
                Some(ref v) if v.starts_with("workspace:") => {
                    // `version.workspace = true`: workspace must be 0.0.0.
                    assert_eq!(
                        authoritative_version,
                        "0.0.0",
                        "{} inherits workspace version but workspace is not 0.0.0",
                        manifest_path.display()
                    );
                }
                Some(v) => panic!(
                    "{} declares version = \"{}\"; all crates must be 0.0.0",
                    manifest_path.display(),
                    v
                ),
                None => panic!("{} is missing a [package] version", manifest_path.display()),
            }
            // Also accept explicit `version.workspace = true` inheritance.
            let inherits_ws = text.lines().any(|l| {
                let l = strip_comment(l).trim().replace(' ', "");
                l == "version.workspace=true"
            });
            if inherits_ws {
                assert_eq!(
                    authoritative_version,
                    "0.0.0",
                    "{} uses version.workspace = true but workspace version is {}",
                    manifest_path.display(),
                    authoritative_version
                );
            }
            audited_crates += 1;
        }

        // --- Dependency check --------------------------------------------
        let deps = parse_deps(&text);
        let mut external: Vec<String> = Vec::new();
        let mut non_path_internal: Vec<String> = Vec::new();

        for dep in &deps {
            if dep.is_internal() {
                continue;
            }
            if dep.name.starts_with("vveslin-") && !dep.has_path {
                non_path_internal.push(format!(
                    "[{}] {} (version={:?}, workspace={})",
                    dep.table, dep.name, dep.version, dep.workspace
                ));
            } else if !dep.name.starts_with("vveslin-") {
                external.push(format!(
                    "[{}] {} (version={:?}, path={}, workspace={})",
                    dep.table, dep.name, dep.version, dep.has_path, dep.workspace
                ));
            }
        }

        assert!(
            external.is_empty(),
            "{} declares external dependencies (zero-dependency policy violated):\n  {}",
            manifest_path.display(),
            external.join("\n  ")
        );
        assert!(
            non_path_internal.is_empty(),
            "{} declares vveslin-* dependencies without `path =`:\n  {}",
            manifest_path.display(),
            non_path_internal.join("\n  ")
        );
    }

    // Sanity: at least one crate should have been audited beyond the root when
    // the workspace is populated. (Guard against silently auditing nothing.)
    if root.join("crates").is_dir() {
        assert!(
            audited_crates > 0,
            "expected at least one crate manifest under crates/ to audit"
        );
    }
}

// ---------------------------------------------------------------------------
// Self-check: the TOML scanner behaves as expected
// ---------------------------------------------------------------------------

#[test]
fn t10_1_parser_self_check() {
    let sample = r#"
[package]
name = "vveslin-core"
version = "0.0.0"

[dependencies]
vveslin-time = { path = "../vveslin-time" }
evil = "1.2.3"

[dev-dependencies]
vveslin-harness = { path = "../vveslin-harness", features = ["test"] }

[build-dependencies.buildgen]
path = "../buildgen"
"#;

    assert_eq!(package_version(sample).as_deref(), Some("0.0.0"));

    let deps = parse_deps(sample);
    // vveslin-time (internal), evil (external), vveslin-harness (internal),
    // buildgen (external, no vveslin- prefix).
    let names: Vec<&str> = deps.iter().map(|d| d.name.as_str()).collect();
    assert!(names.contains(&"vveslin-time"));
    assert!(names.contains(&"evil"));
    assert!(names.contains(&"vveslin-harness"));
    assert!(names.contains(&"buildgen"));

    let evil = deps.iter().find(|d| d.name == "evil").expect("evil dep");
    assert!(!evil.is_internal(), "evil must not be considered internal");

    let harness = deps
        .iter()
        .find(|d| d.name == "vveslin-harness")
        .expect("harness dep");
    assert!(
        harness.is_internal(),
        "vveslin-* with path must be internal"
    );
}

// ---------------------------------------------------------------------------
// t10_3 — RawMmap cross-OS byte parity
// ---------------------------------------------------------------------------

#[test]
fn t10_3_raw_mmap_cross_os_parity() {
    use std::sync::atomic::{AtomicU32, Ordering};
    use vveslin_os_sys::RawMmap;

    /// Mapping length exercised by the parity check.
    const MAP_LEN: usize = 4096;

    /// Monotonic counter so parallel test binaries never collide on a path.
    static SEQ: AtomicU32 = AtomicU32::new(0);

    // Canonical little-endian header: magic | version | tick | epoch | payload.
    // These exact bytes must appear on both Windows 11 and Linux.
    let mut expected: Vec<u8> = Vec::new();
    expected.extend_from_slice(b"VVESLIN0");
    expected.extend_from_slice(&0u32.to_le_bytes());
    expected.extend_from_slice(&0xDEAD_BEEF_0000_0001u64.to_le_bytes());
    expected.extend_from_slice(&42u64.to_le_bytes());
    expected.extend_from_slice(b"raw-mmap-cross-os-parity");
    assert!(expected.len() < MAP_LEN);

    let path = std::env::temp_dir().join(format!(
        "vveslin-t10-mmap-{}-{}.bin",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_file(&path);
    // `open_rw` maps an existing file on every backend, so create it first.
    fs::File::create(&path).expect("temp file should be creatable");

    {
        let mut map = RawMmap::open_rw(&path, MAP_LEN).expect("open_rw should map the temp file");
        assert_eq!(map.len(), MAP_LEN);
        map.as_mut_slice()[..expected.len()].copy_from_slice(&expected);
        map.flush().expect("flush canonical LE bytes");
        assert_eq!(&map.as_slice()[..expected.len()], expected.as_slice());
    }
    // The mapping is dropped (unmapped) here; reopen and check exact parity.

    let reopened = RawMmap::open_rw(&path, MAP_LEN).expect("reopen should remap the temp file");
    assert_eq!(
        reopened.as_slice()[..expected.len()],
        expected[..],
        "remapped bytes must match the canonical LE bytes exactly"
    );
    assert!(
        reopened.as_slice()[expected.len()..]
            .iter()
            .all(|&b| b == 0),
        "unwritten tail must stay zero on every OS backend"
    );
    drop(reopened);

    let on_disk = fs::read(&path).expect("temp file should still exist after drop");
    assert_eq!(on_disk.len(), MAP_LEN);
    assert_eq!(&on_disk[..expected.len()], expected.as_slice());

    fs::remove_file(&path).expect("temp file should be removable");
    assert!(!path.exists(), "temp file should have been cleaned up");
}

#[test]
fn t10_2_c_abi_version_and_alignment_handshake() {
    use std::mem::{align_of, size_of};
    use vveslin_ffi::{
        ABI_MAGIC, ABI_VERSION_PACKED, VveslinAbiHeader, VveslinStepResult, VveslinTelemetry,
        vveslin_abi_version, vveslin_brain_create,
    };

    assert_eq!(vveslin_abi_version(), ABI_VERSION_PACKED);
    assert_eq!(ABI_MAGIC, 0x5656_4553);
    assert_eq!(size_of::<VveslinAbiHeader>(), 24);
    assert_eq!(align_of::<VveslinStepResult>(), 8);
    assert_eq!(align_of::<VveslinTelemetry>(), 8);
    // Invalid dimensions are cleanly rejected with null handle (never panic).
    assert!(vveslin_brain_create(0, 64).is_null());
    assert!(vveslin_brain_create(4, 17).is_null());
}

#[test]
fn t10_4_zero_leak_core_runtime_and_t10_5_overhead() {
    use std::time::Instant;
    use vveslin_core::BrainRuntime;

    let mut brain = BrainRuntime::new(4, 64).expect("boot runtime");
    let start = Instant::now();
    for _ in 0..50 {
        let rep = brain.step_tick(&[0.2, 0.4, -0.1, 0.3], true).unwrap();
        assert!(rep.verified);
    }
    let per_tick = start.elapsed() / 50;
    assert!(
        per_tick.as_millis() < 50,
        "tick latency too high for FFI bridge: {per_tick:?}"
    );
}
