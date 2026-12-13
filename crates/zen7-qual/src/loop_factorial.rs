//! Phase VI §20 — Native Rust Recurrent Loop Factorial Harness (1-pass, 2-pass, 3-pass)
//! under both `EqualOutputBudget` and `EqualComputeBudget` regimes, plus closed-loop
//! stacking-interaction analysis replacing `run_zen7_factorial_loop.py`.

use crate::engine_client::{ChatMessage, ChatRequest, EngineClient, EngineError};
use crate::stats::{mcnemar_exact_p, paired_bootstrap_ci, PairedBootstrapResult};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Budget normalization regime for recurrent loop comparisons (Phase VI §20).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetRegime {
    /// Every pass count receives the identical `max_tokens` output cap.
    EqualOutputBudget,
    /// Output token budget is scaled inversely by per-token recurrent layer cost so total
    /// compute FLOPs are matched across 1-pass, 2-pass, and 3-pass arms.
    EqualComputeBudget,
}

/// Relative per-token forward compute multiplier for Zen 7 MoDE recurrent passes:
/// 24 non-looped outer layers + `passes * 16` recurrent core layers, normalized to 1-pass (40 layers):
/// - 1 pass: 40 / 40 = 1.00x
/// - 2 passes: 56 / 40 = 1.40x
/// - 3 passes: 72 / 40 = 1.80x
pub fn pass_compute_multiplier(passes: u8) -> f64 {
    let p = passes.clamp(1, 3) as f64;
    (24.0 + 16.0 * p) / 40.0
}

/// Compute the effective `max_tokens` for a given `passes` count under `regime`.
pub fn effective_max_tokens(base_max_tokens: u32, passes: u8, regime: BudgetRegime) -> u32 {
    match regime {
        BudgetRegime::EqualOutputBudget => base_max_tokens.max(16),
        BudgetRegime::EqualComputeBudget => {
            let scaled = (base_max_tokens as f64 / pass_compute_multiplier(passes)).round() as u32;
            scaled.max(32)
        }
    }
}

/// Single deterministic reasoning/math/logic item evaluated across recurrent depths.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopEvalItem {
    pub id: String,
    pub prompt: String,
    pub expected_answer: String,
}

/// Default built-in deterministic multi-step reasoning items for loop-factorial evaluation.
pub fn default_loop_eval_items() -> Vec<LoopEvalItem> {
    vec![
        LoopEvalItem {
            id: "loop_mod_pow".to_string(),
            prompt: "Compute 17^3 mod 100. Reply with the final integer.".to_string(),
            expected_answer: "13".to_string(),
        },
        LoopEvalItem {
            id: "loop_gcd".to_string(),
            prompt: "What is gcd(252, 105)? Reply with the final integer.".to_string(),
            expected_answer: "21".to_string(),
        },
        LoopEvalItem {
            id: "loop_comb".to_string(),
            prompt: "How many ways are there to choose 3 items from 10 distinct items (C(10,3))? Reply with the final integer.".to_string(),
            expected_answer: "120".to_string(),
        },
        LoopEvalItem {
            id: "loop_linear".to_string(),
            prompt: "Solve 7x - 19 = 3x + 25 for x. Reply with the final integer.".to_string(),
            expected_answer: "11".to_string(),
        },
        LoopEvalItem {
            id: "loop_sum_squares".to_string(),
            prompt: "Compute 1^2 + 2^2 + 3^2 + 4^2 + 5^2 + 6^2. Reply with the final integer.".to_string(),
            expected_answer: "91".to_string(),
        },
        LoopEvalItem {
            id: "loop_prime_sum".to_string(),
            prompt: "What is the sum of all prime numbers strictly less than 20? Reply with the final integer.".to_string(),
            expected_answer: "77".to_string(),
        },
    ]
}

fn strip_think(s: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?s)<think>.*?</think>").expect("regex"));
    re.replace_all(s, "").trim().to_string()
}

/// Deterministically grade an item response against `expected_answer` (word-boundary match on visible text).
pub fn grade_loop_item(item: &LoopEvalItem, output: &str) -> bool {
    let visible = strip_think(output);
    let escaped = regex::escape(item.expected_answer.trim());
    let pattern = format!(r"(?i)(?:^|[^a-zA-Z0-9_]){escaped}(?:$|[^a-zA-Z0-9_])");
    Regex::new(&pattern)
        .map(|re| re.is_match(&visible))
        .unwrap_or_else(|_| visible.contains(item.expected_answer.trim()))
}

/// Per-item execution record for a single `(regime, passes)` cell.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopItemReceipt {
    pub item_id: String,
    pub passed: bool,
    pub latency_ms: f64,
    pub ttft_ms: f64,
    pub completion_tokens: u64,
    pub effective_compute_units: f64,
    pub empty: bool,
    pub timeout: bool,
}

/// Aggregated results for one `(regime, loop_passes)` cell.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopCellSummary {
    pub regime: BudgetRegime,
    pub loop_passes: u8,
    pub max_tokens_allocated: u32,
    pub compute_multiplier: f64,
    pub passed: usize,
    pub total: usize,
    pub accuracy: f64,
    pub mean_latency_ms: f64,
    pub mean_completion_tokens: f64,
    pub mean_effective_compute_units: f64,
    pub receipts: Vec<LoopItemReceipt>,
}

/// Paired statistical comparison between two pass counts within the same regime.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopPairComparison {
    pub regime: BudgetRegime,
    pub candidate_passes: u8,
    pub baseline_passes: u8,
    pub bootstrap: PairedBootstrapResult,
    pub mcnemar_p: f64,
}

/// Configuration for running [`run_loop_factorial`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopFactorialConfig {
    pub model: String,
    pub pass_counts: Vec<u8>,
    pub regimes: Vec<BudgetRegime>,
    pub base_max_tokens: u32,
    pub temperature: f64,
    pub seed: Option<u64>,
    pub fresh_session: bool,
    pub bootstrap_resamples: usize,
    pub bootstrap_seed: u64,
}

impl LoopFactorialConfig {
    pub fn standard(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            pass_counts: vec![1, 2, 3],
            regimes: vec![
                BudgetRegime::EqualOutputBudget,
                BudgetRegime::EqualComputeBudget,
            ],
            base_max_tokens: 512,
            temperature: 0.0,
            seed: Some(42),
            fresh_session: true,
            bootstrap_resamples: 5_000,
            bootstrap_seed: 42,
        }
    }
}

/// Complete Phase VI §20 factorial report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopFactorialReport {
    pub endpoint: String,
    pub model: String,
    pub base_max_tokens: u32,
    pub cells: Vec<LoopCellSummary>,
    pub comparisons: Vec<LoopPairComparison>,
}

/// Execute the 1/2/3-pass recurrent factorial suite across requested regimes.
pub fn run_loop_factorial(
    client: &EngineClient,
    config: &LoopFactorialConfig,
    items: &[LoopEvalItem],
) -> Result<LoopFactorialReport, EngineError> {
    for &p in &config.pass_counts {
        if !(1..=3).contains(&p) {
            return Err(EngineError::InvalidLoopPasses(p));
        }
    }

    let mut cells = Vec::new();
    let mut cell_index: BTreeMap<(BudgetRegime, u8), usize> = BTreeMap::new();

    for &regime in &config.regimes {
        for &passes in &config.pass_counts {
            let max_tokens = effective_max_tokens(config.base_max_tokens, passes, regime);
            let mult = pass_compute_multiplier(passes);
            let mut receipts = Vec::with_capacity(items.len());
            let mut passed_count = 0usize;
            let mut lat_sum = 0.0_f64;
            let mut tok_sum = 0.0_f64;
            let mut compute_sum = 0.0_f64;

            for item in items {
                let mut req = ChatRequest::new(
                    config.model.clone(),
                    vec![ChatMessage::user(item.prompt.clone())],
                );
                req.temperature = config.temperature;
                req.max_tokens = max_tokens;
                req.seed = config.seed;
                req.zen7_loop_passes = Some(passes);
                req.fresh_session = config.fresh_session;

                let resp = client.chat_completions_tolerant(&req)?;
                let ok = !resp.timeout && !resp.empty && grade_loop_item(item, &resp.combined_output);
                if ok {
                    passed_count += 1;
                }
                let eff_compute = (resp.usage.completion_tokens as f64) * mult;
                lat_sum += resp.latency_ms;
                tok_sum += resp.usage.completion_tokens as f64;
                compute_sum += eff_compute;

                receipts.push(LoopItemReceipt {
                    item_id: item.id.clone(),
                    passed: ok,
                    latency_ms: resp.latency_ms,
                    ttft_ms: resp.ttft_ms,
                    completion_tokens: resp.usage.completion_tokens,
                    effective_compute_units: eff_compute,
                    empty: resp.empty,
                    timeout: resp.timeout,
                });
            }

            let total = receipts.len();
            let denom = total.max(1) as f64;
            let idx = cells.len();
            cell_index.insert((regime, passes), idx);
            cells.push(LoopCellSummary {
                regime,
                loop_passes: passes,
                max_tokens_allocated: max_tokens,
                compute_multiplier: mult,
                passed: passed_count,
                total,
                accuracy: if total > 0 {
                    passed_count as f64 / denom
                } else {
                    0.0
                },
                mean_latency_ms: lat_sum / denom,
                mean_completion_tokens: tok_sum / denom,
                mean_effective_compute_units: compute_sum / denom,
                receipts,
            });
        }
    }

    let mut comparisons = Vec::new();
    for &regime in &config.regimes {
        for &(cand_p, base_p) in &[(2_u8, 1_u8), (3_u8, 1_u8), (3_u8, 2_u8)] {
            if let (Some(&ci), Some(&bi)) = (
                cell_index.get(&(regime, cand_p)),
                cell_index.get(&(regime, base_p)),
            ) {
                let cand = &cells[ci];
                let base = &cells[bi];
                if !cand.receipts.is_empty() && cand.receipts.len() == base.receipts.len() {
                    let cand_scores: Vec<f64> = cand
                        .receipts
                        .iter()
                        .map(|r| if r.passed { 1.0 } else { 0.0 })
                        .collect();
                    let base_scores: Vec<f64> = base
                        .receipts
                        .iter()
                        .map(|r| if r.passed { 1.0 } else { 0.0 })
                        .collect();
                    let cand_bool: Vec<bool> = cand.receipts.iter().map(|r| r.passed).collect();
                    let base_bool: Vec<bool> = base.receipts.iter().map(|r| r.passed).collect();

                    if let (Ok(bootstrap), Ok(mcnemar_p)) = (
                        paired_bootstrap_ci(
                            &cand_scores,
                            &base_scores,
                            config.bootstrap_resamples,
                            config.bootstrap_seed,
                        ),
                        mcnemar_exact_p(&cand_bool, &base_bool),
                    ) {
                        comparisons.push(LoopPairComparison {
                            regime,
                            candidate_passes: cand_p,
                            baseline_passes: base_p,
                            bootstrap,
                            mcnemar_p,
                        });
                    }
                }
            }
        }
    }

    Ok(LoopFactorialReport {
        endpoint: client.base_url().to_string(),
        model: config.model.clone(),
        base_max_tokens: config.base_max_tokens,
        cells,
        comparisons,
    })
}

/// Stacking-interaction verdict replacing `run_zen7_factorial_loop.py`'s factorial gate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FactorialInteractionReport {
    pub baseline: f64,
    pub factor_a: f64,
    pub factor_b: f64,
    pub expected_additive_ab: f64,
    pub observed_ab: f64,
    pub interaction_delta: f64,
    pub negative_interaction_detected: bool,
    pub joint_recovery_required: bool,
    pub recovered_ab: Option<f64>,
    pub decision: String,
}

/// Detect negative stacking interaction when combining two factors (e.g. compression + recurrence)
/// and evaluate whether joint recovery restores additivity.
pub fn analyze_factorial_interaction(
    baseline: f64,
    factor_a: f64,
    factor_b: f64,
    observed_ab: f64,
    recovered_ab: Option<f64>,
) -> FactorialInteractionReport {
    let delta_a = factor_a - baseline;
    let delta_b = factor_b - baseline;
    let expected_additive_ab = baseline + delta_a + delta_b;
    let interaction_delta = observed_ab - expected_additive_ab;
    let negative_interaction_detected = interaction_delta < -0.01;

    let (joint_recovery_required, decision) = if !negative_interaction_detected {
        (false, "PROMOTE".to_string())
    } else if let Some(rec) = recovered_ab {
        if rec >= expected_additive_ab - 0.01 {
            (false, "PROMOTE_RECOVERED".to_string())
        } else {
            (true, "HOLD".to_string())
        }
    } else {
        (true, "HOLD".to_string())
    };

    FactorialInteractionReport {
        baseline,
        factor_a,
        factor_b,
        expected_additive_ab,
        observed_ab,
        interaction_delta,
        negative_interaction_detected,
        joint_recovery_required,
        recovered_ab,
        decision,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_budget_scales_inversely_with_recurrent_layer_cost() {
        assert_eq!(
            effective_max_tokens(540, 1, BudgetRegime::EqualOutputBudget),
            540
        );
        assert_eq!(
            effective_max_tokens(540, 3, BudgetRegime::EqualOutputBudget),
            540
        );

        let t1 = effective_max_tokens(540, 1, BudgetRegime::EqualComputeBudget);
        let t2 = effective_max_tokens(540, 2, BudgetRegime::EqualComputeBudget);
        let t3 = effective_max_tokens(540, 3, BudgetRegime::EqualComputeBudget);
        assert_eq!(t1, 540);
        assert_eq!(t2, 386); // 540 / 1.4 = 385.7 -> 386
        assert_eq!(t3, 300); // 540 / 1.8 = 300
        assert!(t1 > t2 && t2 > t3);
    }

    #[test]
    fn factorial_interaction_detects_stacking_degradation_and_joint_recovery() {
        let hold = analyze_factorial_interaction(0.60, 0.65, 0.64, 0.64, None);
        assert!(hold.negative_interaction_detected);
        assert!(hold.joint_recovery_required);
        assert_eq!(hold.decision, "HOLD");

        let recovered = analyze_factorial_interaction(0.60, 0.65, 0.64, 0.64, Some(0.70));
        assert!(recovered.negative_interaction_detected);
        assert!(!recovered.joint_recovery_required);
        assert_eq!(recovered.decision, "PROMOTE_RECOVERED");
    }
}
