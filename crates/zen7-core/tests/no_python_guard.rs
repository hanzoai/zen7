//! Automated regression guard enforcing 100% pure-Rust runtime in `hanzoai/zen7`.
//!
//! Walks the entire repository (excluding `_archive/`, `.git/`, and `target/`) and FAILS if:
//! 1. ANY `.py` file exists anywhere outside `_archive/`, OR
//! 2. ANY active file imports or installs `torch`, `mlx`, `mlx_lm`, `transformers`, or `vllm`.

use std::fs;
use std::path::{Path, PathBuf};

const FORBIDDEN_PACKAGES: &[&str] = &["torch", "mlx", "mlx_lm", "mlx_vlm", "transformers", "vllm"];

const EXCLUDED_DIRS: &[&str] = &[".git", "_archive", "target"];

const TEXT_EXTENSIONS: &[&str] = &[
    "rs", "toml", "sh", "bash", "zsh", "yml", "yaml", "json", "md", "txt", "cfg", "ini", "ts",
    "tsx", "js", "py",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn collect_files(dir: &Path, root: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("failed reading {dir:?}: {e}"));
    for entry in entries {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).expect("symlink_metadata");
        if meta.file_type().is_symlink() {
            continue;
        }
        let rel = path.strip_prefix(root).expect("strip_prefix");
        if meta.is_dir() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if EXCLUDED_DIRS.contains(&name_str.as_ref()) {
                continue;
            }
            collect_files(&path, root, out);
        } else if meta.is_file() {
            let _ = rel;
            out.push(path);
        }
    }
}

fn is_identifier_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Detect whether `line` contains a Python import statement or pip/uv install targeting one of
/// the forbidden Python ML runtime libraries (`torch`, `mlx`, `mlx_lm`, `transformers`, `vllm`).
fn detect_forbidden_python_ml_import(line: &str) -> Option<&'static str> {
    let tokens: Vec<&str> = line
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '`'))
        .filter(|s| !s.is_empty())
        .collect();

    for window in tokens.windows(2) {
        let kw = window[0];
        let target = window[1];
        if kw == "import" || kw == "from" {
            let root_mod = target.split('.').next().unwrap_or("");
            for &pkg in FORBIDDEN_PACKAGES {
                if root_mod == pkg {
                    return Some(pkg);
                }
            }
        }
    }

    // Also catch `pip install <pkg>` / `uv add <pkg>` declarations.
    let lower = line.to_ascii_lowercase();
    if lower.contains("pip install") || lower.contains("uv pip install") || lower.contains("uv add")
    {
        for &pkg in FORBIDDEN_PACKAGES {
            if contains_word(&lower, pkg) {
                return Some(pkg);
            }
        }
    }

    None
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || !is_identifier_char(bytes[abs - 1]);
        let right_idx = abs + needle.len();
        let right_ok = right_idx == bytes.len() || !is_identifier_char(bytes[right_idx]);
        if left_ok && right_ok {
            return true;
        }
        start = abs + needle.len();
    }
    false
}

#[test]
fn test_zero_python_ml_runtime() {
    let root = repo_root();
    let mut files = Vec::new();
    collect_files(&root, &root, &mut files);
    files.sort();

    let mut py_violations = Vec::new();
    let mut import_violations = Vec::new();

    for path in &files {
        let rel = path.strip_prefix(&root).unwrap();
        let rel_str = rel.to_string_lossy().replace('\\', "/");

        // 1. ZERO `.py` files anywhere outside `_archive/`.
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
        {
            py_violations.push(rel_str.clone());
            continue;
        }

        // Skip this guard file itself and external HuggingFace model cards' optional HF snippet.
        if rel_str == "crates/zen7-core/tests/no_python_guard.rs"
            || rel_str.starts_with("model_cards/")
        {
            continue;
        }

        let is_text = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| TEXT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
            || matches!(
                path.file_name().and_then(|n| n.to_str()),
                Some("Makefile" | "Dockerfile")
            );
        if !is_text {
            continue;
        }

        let content = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed reading active text file {rel_str}: {e}"));
        for (idx, line) in content.lines().enumerate() {
            if let Some(pkg) = detect_forbidden_python_ml_import(line) {
                import_violations.push(format!(
                    "{rel_str}:{} [forbidden import '{pkg}']: {}",
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }

    assert!(
        py_violations.is_empty(),
        "Active Python (.py) files found outside _archive/ — Zen 7 must be 100% pure Rust:\n{}",
        py_violations.join("\n")
    );
    assert!(
        import_violations.is_empty(),
        "Forbidden Python ML runtime imports found in active repository files:\n{}",
        import_violations.join("\n")
    );
}

#[test]
fn test_forbidden_import_detector_catches_all_python_ml_frameworks() {
    assert_eq!(detect_forbidden_python_ml_import("import torch"), Some("torch"));
    assert_eq!(
        detect_forbidden_python_ml_import("from torch.nn import Linear"),
        Some("torch")
    );
    assert_eq!(
        detect_forbidden_python_ml_import("import mlx.core as mx"),
        Some("mlx")
    );
    assert_eq!(
        detect_forbidden_python_ml_import("from mlx_lm import load, generate"),
        Some("mlx_lm")
    );
    assert_eq!(
        detect_forbidden_python_ml_import("from transformers import AutoModel"),
        Some("transformers")
    );
    assert_eq!(
        detect_forbidden_python_ml_import("from vllm import LLM"),
        Some("vllm")
    );
    assert_eq!(
        detect_forbidden_python_ml_import("pip install torch transformers"),
        Some("torch")
    );
    // Clean Rust / prose lines must NOT trigger false positives.
    assert_eq!(
        detect_forbidden_python_ml_import("hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit"),
        None
    );
    assert_eq!(
        detect_forbidden_python_ml_import("use zen7_core::ternary::pack_trits_128;"),
        None
    );
}
