//! `zen7-qual` CLI — Native Rust Zen7 Sovereign Qualification Harness.
//!
//! Subcommands:
//! - `zen7-qual ablation`        — Phase II §5 Arms A–H contamination ablation & bleed detection
//! - `zen7-qual coding`          — Phase V §19 48-sample `merge_intervals` coding gate
//! - `zen7-qual loop-factorial`  — Phase VI §20 1/2/3-pass equal-output & equal-compute factorial
//! - `zen7-qual identity`        — Native Rust Zen 7 identity, HIP-0300 MCP & capability eval
//! - `zen7-qual stats`           — Phase III §12 / X §33–§34 paired bootstrap CI, Clopper-Pearson bound & ledger verifier

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;
use zen7_qual::ablation::{
    default_ablation_probes, default_arms_a_through_h, run_ablation_matrix, ArmId,
    IdentityRepairPreset, IdentityStrengthSweep, Precision,
};
use zen7_qual::coding::{run_merge_intervals_gate, CodingGateConfig};
use zen7_qual::engine_client::{EngineClient, DEFAULT_BASE_URL};
use zen7_qual::identity::{pair_identity_reports, run_identity_eval};
use zen7_qual::ledger::{sha256_hex, EvidenceLedger, ItemReceipt, LedgerProvenance};
use zen7_qual::loop_factorial::{
    default_loop_eval_items, run_loop_factorial, BudgetRegime, LoopFactorialConfig,
};
use zen7_qual::stats::{clopper_pearson_zero_upper, paired_bootstrap_ci};

#[derive(Debug, Parser)]
#[command(
    name = "zen7-qual",
    version,
    about = "100% native Rust Zen7 Sovereign Qualification evaluation, ablation, coding-gate, loop-factorial, and statistical-proof harness."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Phase II §5: Run Arms A–H contamination ablation & corporate bleed isolation suite.
    Ablation(AblationArgs),
    /// Phase V §19: Run the 48-sample `merge_intervals` deterministic coding gate.
    Coding(CodingArgs),
    /// Phase VI §20: Run 1/2/3-pass recurrent loop factorial under EqualOutputBudget & EqualComputeBudget.
    #[command(name = "loop-factorial")]
    LoopFactorial(LoopFactorialArgs),
    /// Run Zen 7 identity, HIP-0300 MCP tool-calling, procedures & capability retention suite.
    Identity(IdentityArgs),
    /// Phase III §12 / X §33–§34: Paired bootstrap 95% CI, exact Clopper-Pearson zero-failure bound, or ledger verification.
    Stats(StatsArgs),
}

#[derive(Debug, Args)]
struct CommonEndpointArgs {
    /// `hanzo-engine` base URL or `/v1/chat/completions` endpoint.
    #[arg(long, default_value = DEFAULT_BASE_URL)]
    endpoint: String,
    /// Optional API key (defaults to HANZO_API_KEY env var if unset).
    #[arg(long)]
    api_key: Option<String>,
    /// Per-request HTTP timeout in seconds.
    #[arg(long, default_value_t = 120)]
    timeout_secs: u64,
    /// Attach fresh session cache-bust nonce on every request.
    #[arg(long, default_value_t = true)]
    fresh_session: bool,
    /// Optional path to write the JSON report (stdout if omitted).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional path to emit a sealed Six-State Evidence Ledger JSON.
    #[arg(long)]
    ledger_out: Option<PathBuf>,
    /// Hardware backend label recorded in the Evidence Ledger.
    #[arg(long, default_value = "local-native")]
    hardware_backend: String,
    /// Engine git SHA recorded in the Evidence Ledger.
    #[arg(long, default_value = "unknown")]
    engine_sha: String,
    /// Checkpoint SHA-256 recorded in the Evidence Ledger.
    #[arg(long, default_value = "unverified")]
    checkpoint_sha256: String,
    /// Precision label recorded in the Evidence Ledger (BF16, NVFP4, GGUF, TERNARY).
    #[arg(long, default_value = "BF16")]
    precision: Precision,
}

impl CommonEndpointArgs {
    fn resolve_api_key(&self) -> Option<String> {
        self.api_key
            .clone()
            .or_else(|| std::env::var("HANZO_API_KEY").ok())
            .filter(|s| !s.trim().is_empty())
    }

    fn build_client(&self) -> EngineClient {
        EngineClient::new(
            &self.endpoint,
            self.resolve_api_key(),
            Duration::from_secs(self.timeout_secs),
        )
    }

    fn provenance(&self, loop_passes: u8) -> LedgerProvenance {
        LedgerProvenance {
            checkpoint_sha256: self.checkpoint_sha256.clone(),
            engine_sha: self.engine_sha.clone(),
            ple_sha256: "canonical-ple".to_string(),
            overlay_revision: "current".to_string(),
            adapter_sha256: "none".to_string(),
            loop_passes: loop_passes.clamp(1, 3),
            precision: self.precision,
            hardware_backend: self.hardware_backend.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum AblationPresetArg {
    /// Full Arms A–H contamination ablation matrix.
    ArmsAH,
    /// Canonical 6-arm Identity-Repair Experimental Preset.
    IdentityRepair,
    /// Canonical 7-arm Identity-Strength Sweep (0%..100% + system prompt control).
    IdentityStrengthSweep,
}

#[derive(Debug, Args)]
struct AblationArgs {
    #[command(flatten)]
    common: CommonEndpointArgs,
    /// Matrix preset (`arms-a-h` or `identity-repair`).
    #[arg(long, value_enum, default_value_t = AblationPresetArg::ArmsAH)]
    preset: AblationPresetArg,
    /// Optional single model ID override for all selected arms.
    #[arg(long)]
    model: Option<String>,
    /// Comma-separated arms from A..H, or `all`.
    #[arg(long, default_value = "all")]
    arms: String,
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    #[arg(long, default_value_t = 256)]
    max_tokens: u32,
    #[arg(long)]
    seed: Option<u64>,
}

#[derive(Debug, Args)]
struct CodingArgs {
    #[command(flatten)]
    common: CommonEndpointArgs,
    /// Served model ID.
    #[arg(long, default_value = "zen7")]
    model: String,
    /// Number of runs (default 3 × 16 = 48 samples).
    #[arg(long, default_value_t = 3)]
    runs: usize,
    /// Samples per run (default 16).
    #[arg(long, default_value_t = 16)]
    samples_per_run: usize,
    #[arg(long, default_value_t = 0.2)]
    temperature: f64,
    #[arg(long, default_value_t = 1024)]
    max_tokens: u32,
    #[arg(long)]
    seed: Option<u64>,
    /// Optional recurrent loop pass count (1, 2, or 3).
    #[arg(long)]
    loop_passes: Option<u8>,
    /// Compile/execution timeout per sample in milliseconds.
    #[arg(long, default_value_t = 15_000)]
    compile_timeout_ms: u64,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum RegimeArg {
    EqualOutput,
    EqualCompute,
    Both,
}

#[derive(Debug, Args)]
struct LoopFactorialArgs {
    #[command(flatten)]
    common: CommonEndpointArgs,
    #[arg(long, default_value = "zen7")]
    model: String,
    /// Comma-separated loop pass counts (subset of 1,2,3).
    #[arg(long, default_value = "1,2,3")]
    passes: String,
    /// Budget regime (`equal-output`, `equal-compute`, or `both`).
    #[arg(long, value_enum, default_value_t = RegimeArg::Both)]
    regime: RegimeArg,
    #[arg(long, default_value_t = 512)]
    base_max_tokens: u32,
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 5000)]
    resamples: usize,
}

#[derive(Debug, Args)]
struct IdentityArgs {
    #[command(flatten)]
    common: CommonEndpointArgs,
    #[arg(long, default_value = "zen7")]
    model: String,
    /// Optional baseline `hanzo-engine` endpoint for paired comparison.
    #[arg(long)]
    baseline_endpoint: Option<String>,
    /// Optional baseline model ID (defaults to `--model` when `--baseline-endpoint` is set).
    #[arg(long)]
    baseline_model: Option<String>,
    /// Optional comma-separated suite filter (`identity,mcp,procedures,capability,alignment,cli_sdk`).
    #[arg(long)]
    suites: Option<String>,
    #[arg(long, default_value_t = 5000)]
    resamples: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

#[derive(Debug, Args)]
struct StatsArgs {
    /// Comma-separated candidate (Zen) scores for paired bootstrap CI.
    #[arg(long)]
    zen_scores: Option<String>,
    /// Comma-separated baseline (Qwen) scores for paired bootstrap CI.
    #[arg(long)]
    qwen_scores: Option<String>,
    /// Number of bootstrap resamples.
    #[arg(long, default_value_t = 10_000)]
    resamples: usize,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Compute exact one-sided Clopper-Pearson upper bound for 0 failures in N trials.
    #[arg(long)]
    zero_failures_n: Option<usize>,
    /// Confidence level for Clopper-Pearson bound (default 0.95).
    #[arg(long, default_value_t = 0.95)]
    confidence: f64,
    /// Verify canonical SHA-256 digest of a Six-State Evidence Ledger JSON file.
    #[arg(long)]
    verify_ledger: Option<PathBuf>,
    /// Optional output JSON file path.
    #[arg(long)]
    out: Option<PathBuf>,
}

fn write_json_output(out_path: Option<&PathBuf>, value: &serde_json::Value) -> Result<(), String> {
    let rendered =
        serde_json::to_string_pretty(value).map_err(|e| format!("JSON encode error: {e}"))?;
    if let Some(path) = out_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
            }
        }
        fs::write(path, format!("{rendered}\n")).map_err(|e| format!("write failed: {e}"))?;
    } else {
        println!("{rendered}");
    }
    Ok(())
}

fn parse_csv_f64(raw: &str) -> Result<Vec<f64>, String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<f64>()
                .map_err(|e| format!("invalid float '{s}': {e}"))
        })
        .collect()
}

fn run_ablation_cmd(args: AblationArgs) -> Result<(), String> {
    let client = args.common.build_client();
    let mut arms = match args.preset {
        AblationPresetArg::ArmsAH => default_arms_a_through_h(args.model.as_deref()),
        AblationPresetArg::IdentityRepair => {
            IdentityRepairPreset::canonical(args.model.as_deref()).arms
        }
        AblationPresetArg::IdentityStrengthSweep => {
            IdentityStrengthSweep::canonical(args.model.as_deref()).arms
        }
    };
    if !args.arms.eq_ignore_ascii_case("all") {
        let selected: Vec<ArmId> = args
            .arms
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<ArmId>())
            .collect::<Result<Vec<_>, _>>()?;
        arms.retain(|a| selected.contains(&a.arm_id));
        if arms.is_empty() {
            return Err("no arms matched --arms filter".to_string());
        }
    }
    let probes = default_ablation_probes();
    let report = run_ablation_matrix(
        &client,
        &arms,
        &probes,
        args.temperature,
        args.max_tokens,
        args.seed,
        args.common.fresh_session,
    )
    .map_err(|e| e.to_string())?;

    if let Some(ledger_path) = &args.common.ledger_out {
        let mut receipts = Vec::new();
        for arm_rep in &report.arms {
            for pr in &arm_rep.probe_results {
                receipts.push(ItemReceipt {
                    item_id: format!("arm_{}_{}", arm_rep.arm.arm_id, pr.probe_id),
                    suite: "ablation".to_string(),
                    passed: pr.passed,
                    score: if pr.passed { 1.0 } else { 0.0 },
                    latency_ms: pr.latency_ms,
                    ttft_ms: pr.ttft_ms,
                    prompt_tokens: 0,
                    completion_tokens: pr.completion_tokens,
                    reasoning_tokens: 0,
                    output_sha256: sha256_hex(&pr.response_excerpt),
                    notes: pr.reasons.clone(),
                });
            }
        }
        let ledger = EvidenceLedger::new(
            args.common.provenance(1),
            receipts,
            json!({
                "arms_evaluated": report.arms_evaluated,
                "total_bleed_violations": report.total_bleed_violations,
            }),
        )
        .map_err(|e| e.to_string())?;
        ledger
            .save_to_file(ledger_path)
            .map_err(|e| e.to_string())?;
    }

    let val = serde_json::to_value(&report).map_err(|e| e.to_string())?;
    write_json_output(args.common.out.as_ref(), &val)
}

fn run_coding_cmd(args: CodingArgs) -> Result<(), String> {
    let client = args.common.build_client();
    let cfg = CodingGateConfig {
        model: args.model,
        runs: args.runs,
        samples_per_run: args.samples_per_run,
        temperature: args.temperature,
        max_tokens: args.max_tokens,
        seed: args.seed,
        loop_passes: args.loop_passes,
        fresh_session: args.common.fresh_session,
        compile_timeout_ms: args.compile_timeout_ms,
    };
    let report = run_merge_intervals_gate(&client, &cfg).map_err(|e| e.to_string())?;

    if let Some(ledger_path) = &args.common.ledger_out {
        let receipts: Vec<ItemReceipt> = report
            .samples
            .iter()
            .map(|s| ItemReceipt {
                item_id: format!("run{}_sample{}", s.run_index, s.sample_index),
                suite: "coding_merge_intervals".to_string(),
                passed: s.grade.passed,
                score: s.grade.cases_passed as f64 / s.grade.cases_total.max(1) as f64,
                latency_ms: s.latency_ms,
                ttft_ms: s.ttft_ms,
                prompt_tokens: 0,
                completion_tokens: s.completion_tokens,
                reasoning_tokens: 0,
                output_sha256: sha256_hex(format!(
                    "{}:{}:{}",
                    s.run_index, s.sample_index, s.grade.cases_passed
                )),
                notes: s.grade.compile_error.clone().into_iter().collect(),
            })
            .collect();
        let ledger = EvidenceLedger::new(
            args.common.provenance(args.loop_passes.unwrap_or(1)),
            receipts,
            json!({
                "total_samples": report.total_samples,
                "passed_samples": report.passed_samples,
                "pass_rate": report.pass_rate,
                "clopper_pearson_zero_upper_95": report.clopper_pearson_zero_upper_95,
            }),
        )
        .map_err(|e| e.to_string())?;
        ledger
            .save_to_file(ledger_path)
            .map_err(|e| e.to_string())?;
    }

    let val = serde_json::to_value(&report).map_err(|e| e.to_string())?;
    write_json_output(args.common.out.as_ref(), &val)
}

fn run_loop_factorial_cmd(args: LoopFactorialArgs) -> Result<(), String> {
    let client = args.common.build_client();
    let pass_counts: Vec<u8> = args
        .passes
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u8>().map_err(|e| format!("invalid pass '{s}': {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    if pass_counts.is_empty() {
        return Err("at least one pass count (1..=3) is required".to_string());
    }
    let regimes = match args.regime {
        RegimeArg::EqualOutput => vec![BudgetRegime::EqualOutputBudget],
        RegimeArg::EqualCompute => vec![BudgetRegime::EqualComputeBudget],
        RegimeArg::Both => vec![
            BudgetRegime::EqualOutputBudget,
            BudgetRegime::EqualComputeBudget,
        ],
    };
    let cfg = LoopFactorialConfig {
        model: args.model,
        pass_counts: pass_counts.clone(),
        regimes,
        base_max_tokens: args.base_max_tokens,
        temperature: args.temperature,
        seed: Some(args.seed),
        fresh_session: args.common.fresh_session,
        bootstrap_resamples: args.resamples,
        bootstrap_seed: args.seed,
    };
    let items = default_loop_eval_items();
    let report = run_loop_factorial(&client, &cfg, &items).map_err(|e| e.to_string())?;

    if let Some(ledger_path) = &args.common.ledger_out {
        let mut receipts = Vec::new();
        for cell in &report.cells {
            for r in &cell.receipts {
                receipts.push(ItemReceipt {
                    item_id: format!("{:?}_p{}_{}", cell.regime, cell.loop_passes, r.item_id),
                    suite: "loop_factorial".to_string(),
                    passed: r.passed,
                    score: if r.passed { 1.0 } else { 0.0 },
                    latency_ms: r.latency_ms,
                    ttft_ms: r.ttft_ms,
                    prompt_tokens: 0,
                    completion_tokens: r.completion_tokens,
                    reasoning_tokens: 0,
                    output_sha256: sha256_hex(format!("{}:{}", r.item_id, r.passed)),
                    notes: vec![],
                });
            }
        }
        let max_p = pass_counts.iter().copied().max().unwrap_or(1);
        let ledger = EvidenceLedger::new(
            args.common.provenance(max_p),
            receipts,
            json!({ "comparisons": report.comparisons }),
        )
        .map_err(|e| e.to_string())?;
        ledger
            .save_to_file(ledger_path)
            .map_err(|e| e.to_string())?;
    }

    let val = serde_json::to_value(&report).map_err(|e| e.to_string())?;
    write_json_output(args.common.out.as_ref(), &val)
}

fn run_identity_cmd(args: IdentityArgs) -> Result<(), String> {
    let client = args.common.build_client();
    let suite_filter: Option<Vec<String>> = args
        .suites
        .as_deref()
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect());
    let candidate = run_identity_eval(
        &client,
        &args.model,
        suite_filter.as_deref(),
        args.common.fresh_session,
    )
    .map_err(|e| e.to_string())?;

    let baseline = if args.baseline_endpoint.is_some() || args.baseline_model.is_some() {
        let base_client = match &args.baseline_endpoint {
            Some(ep) => EngineClient::new(
                ep,
                args.common.resolve_api_key(),
                Duration::from_secs(args.common.timeout_secs),
            ),
            None => client.clone(),
        };
        let base_model = args.baseline_model.as_deref().unwrap_or(&args.model);
        Some(
            run_identity_eval(
                &base_client,
                base_model,
                suite_filter.as_deref(),
                args.common.fresh_session,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    let paired = pair_identity_reports(candidate, baseline, args.resamples, args.seed);

    if let Some(ledger_path) = &args.common.ledger_out {
        let receipts: Vec<ItemReceipt> = paired
            .candidate
            .cases
            .iter()
            .map(|c| ItemReceipt {
                item_id: c.id.clone(),
                suite: c.suite.clone(),
                passed: c.passed,
                score: if c.passed { 1.0 } else { 0.0 },
                latency_ms: c.latency_ms,
                ttft_ms: c.ttft_ms,
                prompt_tokens: 0,
                completion_tokens: c.completion_tokens,
                reasoning_tokens: 0,
                output_sha256: sha256_hex(&c.output_excerpt),
                notes: c.reasons.clone(),
            })
            .collect();
        let ledger = EvidenceLedger::new(
            args.common.provenance(1),
            receipts,
            json!({
                "overall_passed": paired.candidate.overall_passed,
                "overall_total": paired.candidate.overall_total,
                "leak_count": paired.candidate.leak_count,
                "paired_bootstrap": paired.paired_bootstrap,
                "mcnemar_p": paired.mcnemar_p,
            }),
        )
        .map_err(|e| e.to_string())?;
        ledger
            .save_to_file(ledger_path)
            .map_err(|e| e.to_string())?;
    }

    let val = serde_json::to_value(&paired).map_err(|e| e.to_string())?;
    write_json_output(args.common.out.as_ref(), &val)
}

fn run_stats_cmd(args: StatsArgs) -> Result<(), String> {
    let mut output = serde_json::Map::new();
    let mut did_work = false;

    if let (Some(zen_raw), Some(qwen_raw)) = (&args.zen_scores, &args.qwen_scores) {
        let zen = parse_csv_f64(zen_raw)?;
        let qwen = parse_csv_f64(qwen_raw)?;
        let boot = paired_bootstrap_ci(&zen, &qwen, args.resamples, args.seed)
            .map_err(|e| e.to_string())?;
        output.insert(
            "paired_bootstrap".to_string(),
            serde_json::to_value(boot).map_err(|e| e.to_string())?,
        );
        did_work = true;
    } else if args.zen_scores.is_some() || args.qwen_scores.is_some() {
        return Err("both --zen-scores and --qwen-scores must be provided together".to_string());
    }

    if let Some(n) = args.zero_failures_n {
        let ub = clopper_pearson_zero_upper(n, args.confidence).map_err(|e| e.to_string())?;
        output.insert(
            "clopper_pearson_zero_upper".to_string(),
            json!({
                "n": n,
                "confidence": args.confidence,
                "upper_bound": ub,
                "upper_bound_pct": ub * 100.0,
            }),
        );
        did_work = true;
    }

    if let Some(path) = &args.verify_ledger {
        let ledger = EvidenceLedger::load_from_file(path).map_err(|e| e.to_string())?;
        let valid = ledger.verify().map_err(|e| e.to_string())?;
        output.insert(
            "ledger_verification".to_string(),
            json!({
                "path": path.display().to_string(),
                "valid": valid,
                "ledger_sha256": ledger.ledger_sha256,
                "highest_reached_stage": ledger.highest_reached_stage(),
                "monotonic_state_chain": ledger.is_state_chain_monotonic(),
            }),
        );
        did_work = true;
        if !valid {
            write_json_output(args.out.as_ref(), &serde_json::Value::Object(output))?;
            return Err("evidence ledger SHA-256 verification failed".to_string());
        }
    }

    if !did_work {
        return Err(
            "provide --zen-scores/--qwen-scores, --zero-failures-n, or --verify-ledger".to_string(),
        );
    }

    write_json_output(args.out.as_ref(), &serde_json::Value::Object(output))
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Ablation(a) => run_ablation_cmd(a),
        Commands::Coding(a) => run_coding_cmd(a),
        Commands::LoopFactorial(a) => run_loop_factorial_cmd(a),
        Commands::Identity(a) => run_identity_cmd(a),
        Commands::Stats(a) => run_stats_cmd(a),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
