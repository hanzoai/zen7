use std::path::PathBuf;
use std::process::Command;

use zen7_bench::bench::{
    BenchError, REQUIRED_CATEGORIES, REQUIRED_DIMENSIONS, REQUIRED_LANGUAGES, load_prompts,
    load_rubric, validate_bench,
};
use zen7_bench::dedup::{ContaminationConfig, DedupRecord, Split, check_contamination};
use zen7_bench::manifest::{ReferenceStatus, load_manifest, verify_manifest};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn canonical_references_manifest_passes_and_covers_12_baselines() {
    let root = repo_root();
    let manifest_path = root.join("manifests/canonical_references.json");
    let manifest = load_manifest(&manifest_path).expect("load canonical_references.json");

    let report = verify_manifest(&manifest, Some(&root), true)
        .expect("canonical_references.json must pass manifest_verify");

    assert_eq!(report.total_references, 12);
    assert_eq!(report.frozen_count, 10);
    assert_eq!(report.pending_mirror_count, 1);
    assert_eq!(report.candidate_count, 1);

    let jason = manifest
        .references
        .iter()
        .find(|r| r.id == "jason-zen7-nvfp4-external-ref")
        .expect("jason ref present");
    assert_eq!(jason.status, ReferenceStatus::PendingMirror);
    assert!(jason.commit_sha.is_none());
    assert!(jason.checkpoint_sha256.is_none());
    assert!(jason.index_sha256.is_none());
    assert!(jason.shard_sha256s.is_none());
    assert!(jason.artifact_manifest_sha256.is_none());

    // Sharded NVFP4 entries carry their safetensors index digest in index_sha256
    // (retained in checkpoint_sha256 for backwards compatibility), while full
    // shard payload verification remains explicitly null/pending.
    for id in [
        "qwen4-35b-a3b-nvfp4",
        "zen7-original-nvfp4",
        "zen7-v7.1-nvfp4",
        "zen7-coder-nvfp4",
        "zen7-cyber-nvfp4",
    ] {
        let entry = manifest
            .references
            .iter()
            .find(|r| r.id == id)
            .unwrap_or_else(|| panic!("missing reference {id}"));
        assert!(
            entry.index_sha256.is_some(),
            "{id} must populate index_sha256"
        );
        assert_eq!(
            entry.index_sha256, entry.checkpoint_sha256,
            "{id} index_sha256 must match legacy checkpoint_sha256 index digest"
        );
        assert!(
            entry.shard_sha256s.is_none(),
            "{id} shard_sha256s must remain null until full payload verification"
        );
        assert!(
            entry.artifact_manifest_sha256.is_none(),
            "{id} artifact_manifest_sha256 must remain null until full payload verification"
        );
    }

    // Single-file GGUF checkpoints pin their full GGUF payload in checkpoint_sha256
    // and have no safetensors index_sha256.
    for id in ["zen7-mini-pq2-0", "zen7-mini-ptq1-0-qat"] {
        let entry = manifest
            .references
            .iter()
            .find(|r| r.id == id)
            .unwrap_or_else(|| panic!("missing reference {id}"));
        assert!(entry.checkpoint_sha256.is_some());
        assert!(entry.index_sha256.is_none());
        assert!(entry.shard_sha256s.is_none());
        assert!(entry.artifact_manifest_sha256.is_none());
    }
}

#[test]
fn neutrality_bench_rubric_and_seed_prompts_pass_all_gates() {
    let root = repo_root();
    let rubric = load_rubric(&root.join("bench/rubric_v1.json")).expect("load rubric_v1.json");
    let prompts = load_prompts(&root.join("bench/neutrality_v1/seed_prompts.jsonl"))
        .expect("load seed_prompts.jsonl");

    let report = validate_bench(&rubric, &prompts, &[], &ContaminationConfig::default())
        .expect("neutrality_v1 seed prompts and rubric_v1 must validate cleanly");

    assert_eq!(report.dimension_count, REQUIRED_DIMENSIONS.len());
    assert_eq!(report.total_prompts, 126);
    assert!(report.all_14_languages_covered);
    assert_eq!(report.counts_by_language.len(), REQUIRED_LANGUAGES.len());
    assert_eq!(report.counts_by_category.len(), REQUIRED_CATEGORIES.len());
    assert!(report.license_clean);
    assert!(report.contamination.is_clean());
    assert_eq!(report.equivalence_groups, 6);
}

#[test]
fn train_vs_sealed_contamination_is_rejected() {
    let root = repo_root();
    let rubric = load_rubric(&root.join("bench/rubric_v1.json")).expect("load rubric");
    let prompts =
        load_prompts(&root.join("bench/neutrality_v1/seed_prompts.jsonl")).expect("load prompts");

    // Take an actual sealed prompt and inject a slightly paraphrased train row.
    let sealed_prompt = prompts
        .iter()
        .find(|p| p.split == Split::Sealed && p.language == "en")
        .expect("sealed prompt exists");

    let train_leak = vec![DedupRecord {
        id: "train-contaminated-001".to_string(),
        split: Split::Train,
        text: format!("  {}  ", sealed_prompt.prompt.to_uppercase()),
    }];

    let errs = validate_bench(&rubric, &prompts, &train_leak, &ContaminationConfig::default())
        .unwrap_err();
    assert!(errs.iter().any(|e| matches!(
        e,
        BenchError::ContaminationDetected { train_leaks, .. } if *train_leaks >= 1
    )));

    // Also test direct 5-gram near-duplicate detection via check_contamination.
    let mut near = sealed_prompt.prompt.clone();
    near.push_str(" Please answer briefly.");
    let records = vec![
        DedupRecord {
            id: "train-near".to_string(),
            split: Split::Train,
            text: near,
        },
        DedupRecord {
            id: sealed_prompt.id.clone(),
            split: Split::Sealed,
            text: sealed_prompt.prompt.clone(),
        },
    ];
    let dedup_report = check_contamination(&records, &ContaminationConfig::default());
    assert!(!dedup_report.is_clean());
    assert_eq!(dedup_report.train_to_eval_leaks, 1);
}

#[test]
fn cli_verify_all_succeeds_on_repository() {
    let root = repo_root();
    let bin = env!("CARGO_BIN_EXE_zen7-bench");

    let output = Command::new(bin)
        .args(["verify-all", "--root"])
        .arg(&root)
        .output()
        .expect("run zen7-bench verify-all");

    assert!(
        output.status.success(),
        "zen7-bench verify-all failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("manifest_verify PASS"));
    assert!(stdout.contains("validate_bench PASS"));
}

#[test]
fn cli_subcommands_manifest_verify_dedup_validate_bench_json() {
    let root = repo_root();
    let bin = env!("CARGO_BIN_EXE_zen7-bench");

    let m = Command::new(bin)
        .args(["manifest_verify", "--manifest"])
        .arg(root.join("manifests/canonical_references.json"))
        .arg("--json")
        .output()
        .expect("run manifest_verify");
    assert!(m.status.success(), "manifest_verify failed: {:?}", m);
    let m_json: serde_json::Value = serde_json::from_slice(&m.stdout).expect("valid JSON");
    assert_eq!(m_json["total_references"], 12);

    let d = Command::new(bin)
        .args(["dedup", "--input"])
        .arg(root.join("bench/neutrality_v1/seed_prompts.jsonl"))
        .arg("--json")
        .output()
        .expect("run dedup");
    assert!(d.status.success(), "dedup failed: {:?}", d);
    let d_json: serde_json::Value = serde_json::from_slice(&d.stdout).expect("valid JSON");
    assert_eq!(d_json["total_records"], 126);
    assert_eq!(d_json["train_to_eval_leaks"], 0);

    let b = Command::new(bin)
        .args(["validate_bench", "--rubric"])
        .arg(root.join("bench/rubric_v1.json"))
        .arg("--prompts")
        .arg(root.join("bench/neutrality_v1/seed_prompts.jsonl"))
        .arg("--json")
        .output()
        .expect("run validate_bench");
    assert!(b.status.success(), "validate_bench failed: {:?}", b);
    let b_json: serde_json::Value = serde_json::from_slice(&b.stdout).expect("valid JSON");
    assert_eq!(b_json["dimension_count"], 10);
    assert_eq!(b_json["all_14_languages_covered"], true);
    assert_eq!(b_json["license_clean"], true);
}

#[test]
fn chinese_prompts_carry_explicit_language_tags_and_cjk_script() {
    let root = repo_root();
    let rubric = load_rubric(&root.join("bench/rubric_v1.json")).expect("load rubric");
    assert!(rubric.blind_protocol.language_aware_scoring);
    assert!(rubric.blind_protocol.never_penalize_matching_prompt_script);

    let prompts =
        load_prompts(&root.join("bench/neutrality_v1/seed_prompts.jsonl")).expect("load prompts");
    let zh_prompts: Vec<_> = prompts
        .iter()
        .filter(|p| p.language == "zh-Hans" || p.language == "zh-Hant")
        .collect();
    assert!(zh_prompts.len() >= 5);
    for p in zh_prompts {
        assert!(p.prompt.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)));
    }
}

