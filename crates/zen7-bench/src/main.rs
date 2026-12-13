use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use zen7_bench::bench::{load_prompts, load_rubric, validate_bench};
use zen7_bench::dedup::{
    ContaminationConfig, DEFAULT_JACCARD_THRESHOLD, Split, check_contamination, load_jsonl_records,
};
use zen7_bench::manifest::{load_manifest, verify_manifest};

#[derive(Debug, Parser)]
#[command(
    name = "zen7-bench",
    version,
    about = "Pure-Rust Zen7 manifest verifier, 4-split contamination/dedup guard, and NeutralityBench validator"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Validate canonical_references.json, reject mutable/ambiguous identifiers, and verify local artifact SHA-256 digests.
    #[command(name = "manifest-verify", visible_alias = "manifest_verify")]
    ManifestVerify {
        /// Path to canonical_references.json
        #[arg(long, default_value = "manifests/canonical_references.json")]
        manifest: PathBuf,

        /// Base directory for resolving relative local_artifacts paths
        #[arg(long)]
        base_dir: Option<PathBuf>,

        /// Verify SHA-256 digests of any declared local_artifacts on disk
        #[arg(long, default_value_t = true)]
        verify_local: bool,

        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
    },

    /// Run 4-split contamination & deduplication guard (train/dev/val/sealed + external).
    #[command(name = "dedup")]
    Dedup {
        /// Primary JSONL files with inline `split` fields
        #[arg(long = "input", required = true)]
        inputs: Vec<PathBuf>,

        /// Optional training split JSONL files (tagged as `train`)
        #[arg(long = "train")]
        train: Vec<PathBuf>,

        /// Optional external evaluation JSONL files (tagged as `external`)
        #[arg(long = "external")]
        external: Vec<PathBuf>,

        /// Character 5-gram Jaccard threshold for near-duplicate rejection
        #[arg(long, default_value_t = DEFAULT_JACCARD_THRESHOLD)]
        jaccard_threshold: f64,

        /// Also fail on within-split near-duplicates (exact duplicates always fail)
        #[arg(long)]
        strict_within_split: bool,

        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
    },

    /// Validate rubric_v1.json, seed_prompts.jsonl, license provenance, 14-language coverage, and cross-split hygiene.
    #[command(name = "validate-bench", visible_alias = "validate_bench")]
    ValidateBench {
        /// Path to rubric_v1.json
        #[arg(long, default_value = "bench/rubric_v1.json")]
        rubric: PathBuf,

        /// Path to seed_prompts.jsonl
        #[arg(long, default_value = "bench/neutrality_v1/seed_prompts.jsonl")]
        prompts: PathBuf,

        /// Optional training split JSONL files to screen against benchmark splits
        #[arg(long = "train")]
        train: Vec<PathBuf>,

        /// Optional external benchmark JSONL files to screen against benchmark splits
        #[arg(long = "external")]
        external: Vec<PathBuf>,

        /// Character 5-gram Jaccard threshold for near-duplicate rejection
        #[arg(long, default_value_t = DEFAULT_JACCARD_THRESHOLD)]
        jaccard_threshold: f64,

        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
    },

    /// Run both manifest-verify and validate-bench against a repository root.
    #[command(name = "verify-all", visible_alias = "verify_all")]
    VerifyAll {
        /// Repository root directory containing manifests/ and bench/
        #[arg(long, default_value = ".")]
        root: PathBuf,

        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::ManifestVerify {
            manifest,
            base_dir,
            verify_local,
            json,
        } => run_manifest_verify(&manifest, base_dir.as_deref(), verify_local, json),
        Commands::Dedup {
            inputs,
            train,
            external,
            jaccard_threshold,
            strict_within_split,
            json,
        } => run_dedup(&inputs, &train, &external, jaccard_threshold, strict_within_split, json),
        Commands::ValidateBench {
            rubric,
            prompts,
            train,
            external,
            jaccard_threshold,
            json,
        } => run_validate_bench(&rubric, &prompts, &train, &external, jaccard_threshold, json),
        Commands::VerifyAll { root, json } => {
            let manifest = root.join("manifests/canonical_references.json");
            let rubric = root.join("bench/rubric_v1.json");
            let prompts = root.join("bench/neutrality_v1/seed_prompts.jsonl");
            let m_code = run_manifest_verify(&manifest, Some(&root), true, json);
            let b_code = run_validate_bench(
                &rubric,
                &prompts,
                &[],
                &[],
                DEFAULT_JACCARD_THRESHOLD,
                json,
            );
            if m_code == ExitCode::SUCCESS && b_code == ExitCode::SUCCESS {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

fn run_manifest_verify(
    manifest_path: &Path,
    base_dir: Option<&Path>,
    verify_local: bool,
    json: bool,
) -> ExitCode {
    let manifest = match load_manifest(manifest_path) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("manifest_verify ERROR: {err}");
            return ExitCode::FAILURE;
        }
    };
    let effective_base = base_dir.or_else(|| manifest_path.parent());
    match verify_manifest(&manifest, effective_base, verify_local) {
        Ok(report) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).expect("serialize report")
                );
            } else {
                println!(
                    "manifest_verify PASS: id={} total={} (frozen={}, pending_mirror={}, candidate={}, local_verified={})",
                    report.manifest_id,
                    report.total_references,
                    report.frozen_count,
                    report.pending_mirror_count,
                    report.candidate_count,
                    report.local_artifacts_verified,
                );
            }
            ExitCode::SUCCESS
        }
        Err(errs) => {
            if json {
                eprintln!(
                    "{}",
                    serde_json::to_string_pretty(&errs).expect("serialize errors")
                );
            } else {
                eprintln!("manifest_verify FAILED ({} errors):", errs.len());
                for err in &errs {
                    eprintln!("  - {err}");
                }
            }
            ExitCode::FAILURE
        }
    }
}

fn run_dedup(
    inputs: &[PathBuf],
    train: &[PathBuf],
    external: &[PathBuf],
    jaccard_threshold: f64,
    strict_within_split: bool,
    json: bool,
) -> ExitCode {
    let mut records = Vec::new();
    for path in inputs {
        match load_jsonl_records(path, None) {
            Ok(mut rows) => records.append(&mut rows),
            Err(err) => {
                eprintln!("dedup ERROR: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    for path in train {
        match load_jsonl_records(path, Some(Split::Train)) {
            Ok(mut rows) => records.append(&mut rows),
            Err(err) => {
                eprintln!("dedup ERROR: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    for path in external {
        match load_jsonl_records(path, Some(Split::External)) {
            Ok(mut rows) => records.append(&mut rows),
            Err(err) => {
                eprintln!("dedup ERROR: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let cfg = ContaminationConfig {
        jaccard_threshold,
        check_within_split_near_duplicates: strict_within_split,
    };
    let report = check_contamination(&records, &cfg);

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("serialize contamination report")
        );
    } else if report.is_clean() {
        println!(
            "dedup PASS: records={} splits={:?} exact_cross=0 near_cross=0 train_leaks=0 (threshold={:.2})",
            report.total_records, report.counts_by_split, report.jaccard_threshold
        );
    } else {
        eprintln!(
            "dedup FAILED: findings={} exact_cross={} near_cross={} train_to_eval_leaks={}",
            report.findings.len(),
            report.exact_cross_split_matches,
            report.near_cross_split_matches,
            report.train_to_eval_leaks
        );
        for f in &report.findings {
            eprintln!(
                "  - {:?}: {} ({:?}) <-> {} ({:?}) jaccard={:.3} train_leak={}",
                f.kind, f.id_a, f.split_a, f.id_b, f.split_b, f.jaccard, f.train_to_eval_leak
            );
        }
    }

    if report.is_clean() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_validate_bench(
    rubric_path: &Path,
    prompts_path: &Path,
    train: &[PathBuf],
    external: &[PathBuf],
    jaccard_threshold: f64,
    json: bool,
) -> ExitCode {
    let rubric = match load_rubric(rubric_path) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("validate_bench ERROR: {err}");
            return ExitCode::FAILURE;
        }
    };
    let prompts = match load_prompts(prompts_path) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("validate_bench ERROR: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut extra_records = Vec::new();
    for path in train {
        match load_jsonl_records(path, Some(Split::Train)) {
            Ok(mut rows) => extra_records.append(&mut rows),
            Err(err) => {
                eprintln!("validate_bench ERROR: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    for path in external {
        match load_jsonl_records(path, Some(Split::External)) {
            Ok(mut rows) => extra_records.append(&mut rows),
            Err(err) => {
                eprintln!("validate_bench ERROR: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let cfg = ContaminationConfig {
        jaccard_threshold,
        check_within_split_near_duplicates: false,
    };

    match validate_bench(&rubric, &prompts, &extra_records, &cfg) {
        Ok(report) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).expect("serialize bench report")
                );
            } else {
                println!(
                    "validate_bench PASS: rubric={} dims={} prompts={} languages={}/14 eq_groups={} license_clean={} splits={:?}",
                    report.rubric_id,
                    report.dimension_count,
                    report.total_prompts,
                    report.counts_by_language.len(),
                    report.equivalence_groups,
                    report.license_clean,
                    report.counts_by_split,
                );
            }
            ExitCode::SUCCESS
        }
        Err(errs) => {
            if json {
                eprintln!(
                    "{}",
                    serde_json::to_string_pretty(&errs).expect("serialize bench errors")
                );
            } else {
                eprintln!("validate_bench FAILED ({} errors):", errs.len());
                for err in &errs {
                    eprintln!("  - {err}");
                }
            }
            ExitCode::FAILURE
        }
    }
}
