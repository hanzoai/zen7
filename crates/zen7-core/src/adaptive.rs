//! Phase VI §21 Adaptive Confidence Probes, Cost-Benefit Recurrence Policy, and KV Delta Compression.
//!
//! Pure-Rust replacement for `zen7_adaptive.py`:
//! - Lightweight linear/logistic hidden-state confidence probes (`p_correct`, `p_pass_improves`,
//!   `p_budget_exhaustion`, `p_needs_tool_or_kb`) over RMS-normalized residual states.
//! - Platt affine scaling + temperature calibration (`PlattCalibrator`) with deterministic fitting.
//! - Cost-benefit recurrence controller (`should_run_extra_pass`): adds an extra recurrent pass
//!   strictly when expected correctness gain exceeds compute/latency + budget-exhaustion cost
//!   and the query does not require external tool or KB lookup.
//! - Per-pass residual KV-cache delta compression (Pass 1 FP16 + Pass 2..T INT8 or packed Q4).

use serde::{Deserialize, Serialize};
use std::fmt;

pub const RMS_EPS: f32 = 1e-6;
pub const STATUS_EXPERIMENTAL_PROPOSAL: &str = "experimental_proposal";

#[derive(Debug, Clone, PartialEq)]
pub enum AdaptiveError {
    EmptyInput(&'static str),
    DimensionMismatch { expected: usize, actual: usize },
    NonFiniteValue(&'static str),
    InvalidParameter(&'static str),
}

impl fmt::Display for AdaptiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput(ctx) => write!(f, "empty input: {ctx}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::NonFiniteValue(ctx) => write!(f, "non-finite value in {ctx}"),
            Self::InvalidParameter(ctx) => write!(f, "invalid parameter: {ctx}"),
        }
    }
}

impl std::error::Error for AdaptiveError {}

/// Numerically stable logistic sigmoid.
#[inline]
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

/// FP32 RMSNorm along a hidden-state vector.
pub fn rms_norm(x: &[f32], eps: f32) -> Result<Vec<f32>, AdaptiveError> {
    if x.is_empty() {
        return Err(AdaptiveError::EmptyInput("rms_norm"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(AdaptiveError::NonFiniteValue("rms_norm"));
    }
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv_rms = (mean_sq + f64::from(eps)).sqrt().recip() as f32;
    Ok(x.iter().map(|&v| v * inv_rms).collect())
}

/// Softmax entropy (nats), top-1 probability, and top-1 vs top-2 margin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogitConfidence {
    pub entropy: f64,
    pub top1_prob: f64,
    pub margin: f64,
}

pub fn logit_confidence_metrics(logits: &[f32]) -> Result<LogitConfidence, AdaptiveError> {
    if logits.is_empty() {
        return Err(AdaptiveError::EmptyInput("logits"));
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(AdaptiveError::NonFiniteValue("logits"));
    }
    if logits.len() == 1 {
        return Ok(LogitConfidence {
            entropy: 0.0,
            top1_prob: 1.0,
            margin: 1.0,
        });
    }
    let max_l = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits.iter().map(|&v| (f64::from(v) - max_l).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();

    let mut entropy = 0.0_f64;
    let mut top1 = 0.0_f64;
    let mut top2 = 0.0_f64;
    for e in exps {
        let p = e / sum_exp;
        if p > 1e-12 {
            entropy -= p * p.ln();
        }
        if p >= top1 {
            top2 = top1;
            top1 = p;
        } else if p > top2 {
            top2 = p;
        }
    }
    Ok(LogitConfidence {
        entropy,
        top1_prob: top1,
        margin: top1 - top2,
    })
}

/// Platt affine + temperature probability calibrator:
/// `p = sigmoid((scale_a * logit + shift_b) / temperature)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlattCalibrator {
    pub scale_a: f64,
    pub shift_b: f64,
    pub temperature: f64,
}

impl Default for PlattCalibrator {
    fn default() -> Self {
        Self {
            scale_a: 1.0,
            shift_b: 0.0,
            temperature: 1.0,
        }
    }
}

impl PlattCalibrator {
    pub fn new(scale_a: f64, shift_b: f64, temperature: f64) -> Result<Self, AdaptiveError> {
        if !scale_a.is_finite() || !shift_b.is_finite() || !temperature.is_finite() {
            return Err(AdaptiveError::NonFiniteValue("PlattCalibrator"));
        }
        if temperature <= 0.0 {
            return Err(AdaptiveError::InvalidParameter("temperature must be > 0"));
        }
        Ok(Self {
            scale_a,
            shift_b,
            temperature,
        })
    }

    pub fn temperature_only(temperature: f64) -> Result<Self, AdaptiveError> {
        Self::new(1.0, 0.0, temperature)
    }

    #[inline]
    pub fn calibrate(&self, raw_logit: f64) -> f64 {
        sigmoid((self.scale_a * raw_logit + self.shift_b) / self.temperature)
    }

    /// Fit temperature scaling `T > 0` by minimizing binary NLL over `(raw_logit, label)` pairs.
    pub fn fit_temperature(samples: &[(f64, bool)]) -> Result<Self, AdaptiveError> {
        if samples.is_empty() {
            return Err(AdaptiveError::EmptyInput("fit_temperature samples"));
        }
        let mut best_t = 1.0_f64;
        let mut best_nll = f64::INFINITY;

        // Coarse log-space search followed by local refinement.
        for i in 0..=200 {
            let log_t = -2.0 + (i as f64) * (4.0 / 200.0); // [e^-2, e^2] ~= [0.135, 7.389]
            let t = log_t.exp();
            let nll = binary_nll(samples, 1.0, 0.0, t);
            if nll < best_nll {
                best_nll = nll;
                best_t = t;
            }
        }
        let lo = (best_t * 0.8).max(1e-3);
        let hi = best_t * 1.25;
        for i in 0..=200 {
            let t = lo + (hi - lo) * (i as f64 / 200.0);
            let nll = binary_nll(samples, 1.0, 0.0, t);
            if nll < best_nll {
                best_nll = nll;
                best_t = t;
            }
        }
        Self::temperature_only(best_t)
    }

    /// Fit Platt scaling `(a, b)` via damped 2x2 Newton-Raphson with backtracking line search
    /// minimizing regularized binary cross-entropy.
    pub fn fit_platt(samples: &[(f64, bool)], steps: usize, ridge: f64) -> Result<Self, AdaptiveError> {
        if samples.is_empty() {
            return Err(AdaptiveError::EmptyInput("fit_platt samples"));
        }
        if !ridge.is_finite() || ridge < 0.0 {
            return Err(AdaptiveError::InvalidParameter("ridge must be >= 0"));
        }

        let n = samples.len() as f64;
        let mut a = 1.0_f64;
        let mut b = 0.0_f64;

        let obj = |a_v: f64, b_v: f64| -> f64 {
            binary_nll(samples, a_v, b_v, 1.0)
                + 0.5 * ridge * ((a_v - 1.0).powi(2) + b_v.powi(2))
        };

        let mut cur_obj = obj(a, b);
        for _ in 0..steps.max(1) {
            let mut g_a = ridge * (a - 1.0);
            let mut g_b = ridge * b;
            let mut h_aa = ridge + 1e-6;
            let mut h_ab = 0.0_f64;
            let mut h_bb = ridge + 1e-6;

            for &(z, label) in samples {
                let y = if label { 1.0 } else { 0.0 };
                let p = sigmoid(a * z + b);
                let w = (p * (1.0 - p)).max(1e-9);
                let diff = p - y;
                g_a += (diff * z) / n;
                g_b += diff / n;
                h_aa += (w * z * z) / n;
                h_ab += (w * z) / n;
                h_bb += w / n;
            }

            let det = h_aa * h_bb - h_ab * h_ab;
            if det.abs() < 1e-15 {
                break;
            }
            let step_a = (h_bb * g_a - h_ab * g_b) / det;
            let step_b = (-h_ab * g_a + h_aa * g_b) / det;
            if step_a.abs() < 1e-9 && step_b.abs() < 1e-9 {
                break;
            }

            let mut alpha = 1.0_f64;
            let mut improved = false;
            for _ in 0..20 {
                let na = a - alpha * step_a;
                let nb = b - alpha * step_b;
                let nobj = obj(na, nb);
                if nobj < cur_obj {
                    a = na;
                    b = nb;
                    cur_obj = nobj;
                    improved = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !improved {
                break;
            }
        }
        Self::new(a, b, 1.0)
    }
}

pub fn binary_nll(samples: &[(f64, bool)], a: f64, b: f64, temperature: f64) -> f64 {
    let eps = 1e-12;
    let total: f64 = samples
        .iter()
        .map(|&(z, y)| {
            let p = sigmoid((a * z + b) / temperature).clamp(eps, 1.0 - eps);
            if y {
                -p.ln()
            } else {
                -(1.0 - p).ln()
            }
        })
        .sum();
    total / (samples.len().max(1) as f64)
}

/// Expected Calibration Error (ECE) over `num_bins` equal-width probability bins.
pub fn expected_calibration_error(probs_and_labels: &[(f64, bool)], num_bins: usize) -> f64 {
    if probs_and_labels.is_empty() || num_bins == 0 {
        return 0.0;
    }
    let mut bin_sum_p = vec![0.0_f64; num_bins];
    let mut bin_sum_y = vec![0.0_f64; num_bins];
    let mut bin_cnt = vec![0usize; num_bins];

    for &(p, y) in probs_and_labels {
        let p_clamped = p.clamp(0.0, 1.0);
        let idx = ((p_clamped * (num_bins as f64)).floor() as usize).min(num_bins - 1);
        bin_sum_p[idx] += p_clamped;
        bin_sum_y[idx] += if y { 1.0 } else { 0.0 };
        bin_cnt[idx] += 1;
    }

    let n = probs_and_labels.len() as f64;
    let mut ece = 0.0_f64;
    for i in 0..num_bins {
        if bin_cnt[i] > 0 {
            let cnt = bin_cnt[i] as f64;
            let avg_p = bin_sum_p[i] / cnt;
            let avg_y = bin_sum_y[i] / cnt;
            ece += (cnt / n) * (avg_p - avg_y).abs();
        }
    }
    ece
}

/// Lightweight linear/logistic hidden-state confidence probe:
/// `p(h) = calibrator.calibrate(w^T RMSNorm(h) + b)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearLogisticProbe {
    pub weights: Vec<f32>,
    pub bias: f32,
    pub calibrator: PlattCalibrator,
}

impl LinearLogisticProbe {
    pub fn new(
        weights: Vec<f32>,
        bias: f32,
        calibrator: PlattCalibrator,
    ) -> Result<Self, AdaptiveError> {
        if weights.is_empty() {
            return Err(AdaptiveError::EmptyInput("probe weights"));
        }
        if !bias.is_finite() || weights.iter().any(|w| !w.is_finite()) {
            return Err(AdaptiveError::NonFiniteValue("probe weights/bias"));
        }
        Ok(Self {
            weights,
            bias,
            calibrator,
        })
    }

    pub fn raw_logit(&self, hidden: &[f32]) -> Result<f64, AdaptiveError> {
        if hidden.len() != self.weights.len() {
            return Err(AdaptiveError::DimensionMismatch {
                expected: self.weights.len(),
                actual: hidden.len(),
            });
        }
        let normed = rms_norm(hidden, RMS_EPS)?;
        let dot: f64 = normed
            .iter()
            .zip(self.weights.iter())
            .map(|(&h, &w)| f64::from(h) * f64::from(w))
            .sum();
        Ok(dot + f64::from(self.bias))
    }

    pub fn predict(&self, hidden: &[f32]) -> Result<f64, AdaptiveError> {
        let z = self.raw_logit(hidden)?;
        Ok(self.calibrator.calibrate(z))
    }
}

/// Pool a 4-stream Hyper-Connection state `[hc_count][hidden_size]` into `[hidden_size]`.
pub fn pool_hyper_connection_streams(streams: &[&[f32]]) -> Result<Vec<f32>, AdaptiveError> {
    if streams.is_empty() || streams[0].is_empty() {
        return Err(AdaptiveError::EmptyInput("hyper-connection streams"));
    }
    let dim = streams[0].len();
    let mut pooled = vec![0.0_f32; dim];
    for s in streams {
        if s.len() != dim {
            return Err(AdaptiveError::DimensionMismatch {
                expected: dim,
                actual: s.len(),
            });
        }
        for (dst, &val) in pooled.iter_mut().zip(s.iter()) {
            if !val.is_finite() {
                return Err(AdaptiveError::NonFiniteValue("hyper-connection stream"));
            }
            *dst += val;
        }
    }
    let scale = (streams.len() as f32).recip();
    for v in &mut pooled {
        *v *= scale;
    }
    Ok(pooled)
}

/// All four Phase VI §21 calibrated confidence probe probabilities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ProbeScores {
    /// Probability the current pass's answer is already correct.
    pub p_correct: f64,
    /// Probability that an extra recurrent pass improves answer correctness.
    pub p_pass_improves: f64,
    /// Probability that continuing will exhaust the latency / token budget.
    pub p_budget_exhaustion: f64,
    /// Probability the query needs an external tool call or knowledge-bank lookup.
    pub p_needs_tool_or_kb: f64,
}

/// Suite of four lightweight hidden-state probes for adaptive recurrence control.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceProbeSuite {
    pub p_correct: LinearLogisticProbe,
    pub p_pass_improves: LinearLogisticProbe,
    pub p_budget_exhaustion: LinearLogisticProbe,
    pub p_needs_tool_or_kb: LinearLogisticProbe,
}

impl ConfidenceProbeSuite {
    pub fn evaluate(&self, hidden: &[f32]) -> Result<ProbeScores, AdaptiveError> {
        Ok(ProbeScores {
            p_correct: self.p_correct.predict(hidden)?,
            p_pass_improves: self.p_pass_improves.predict(hidden)?,
            p_budget_exhaustion: self.p_budget_exhaustion.predict(hidden)?,
            p_needs_tool_or_kb: self.p_needs_tool_or_kb.predict(hidden)?,
        })
    }
}

/// Cost-benefit decision policy governing extra recurrent passes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RecurrenceCostPolicy {
    /// Utility weight for flipping an incorrect answer to correct.
    pub utility_per_correct: f64,
    /// Base compute/latency cost of running one additional recurrent pass.
    pub extra_pass_cost: f64,
    /// Additional expected penalty scaled by `p_budget_exhaustion`.
    pub budget_exhaustion_penalty: f64,
    /// Threshold above which `p_needs_tool_or_kb` deflects to tool/KB instead of extra passes.
    pub tool_deflection_threshold: f64,
    /// High-confidence short-circuit threshold on `p_correct`.
    pub confident_exit_threshold: f64,
}

impl Default for RecurrenceCostPolicy {
    fn default() -> Self {
        Self {
            utility_per_correct: 1.0,
            extra_pass_cost: 0.12,
            budget_exhaustion_penalty: 0.35,
            tool_deflection_threshold: 0.65,
            confident_exit_threshold: 0.92,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PassDecisionReason {
    RunExtraPassNetPositiveGain,
    MaxPassesReached,
    AlreadyConfident,
    DeflectToToolOrKb,
    ExpectedGainBelowCost,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PassDecision {
    pub pass_id: usize,
    pub max_passes: usize,
    pub run_extra_pass: bool,
    pub deflect_to_tool_or_kb: bool,
    pub expected_gain: f64,
    pub expected_cost: f64,
    pub net_benefit: f64,
    pub reason: PassDecisionReason,
}

/// Cost-benefit recurrence policy: add an extra pass strictly when expected gain > cost
/// and neither pass budget, high confidence, nor tool/KB deflection halts recurrence.
pub fn should_run_extra_pass(
    scores: &ProbeScores,
    pass_id: usize,
    max_passes: usize,
    policy: &RecurrenceCostPolicy,
) -> PassDecision {
    let expected_gain =
        (1.0 - scores.p_correct.clamp(0.0, 1.0)) * scores.p_pass_improves.clamp(0.0, 1.0)
            * policy.utility_per_correct;
    let expected_cost = policy.extra_pass_cost
        + scores.p_budget_exhaustion.clamp(0.0, 1.0) * policy.budget_exhaustion_penalty;
    let net_benefit = expected_gain - expected_cost;

    if pass_id >= max_passes {
        return PassDecision {
            pass_id,
            max_passes,
            run_extra_pass: false,
            deflect_to_tool_or_kb: false,
            expected_gain,
            expected_cost,
            net_benefit,
            reason: PassDecisionReason::MaxPassesReached,
        };
    }

    if scores.p_needs_tool_or_kb >= policy.tool_deflection_threshold {
        return PassDecision {
            pass_id,
            max_passes,
            run_extra_pass: false,
            deflect_to_tool_or_kb: true,
            expected_gain,
            expected_cost,
            net_benefit,
            reason: PassDecisionReason::DeflectToToolOrKb,
        };
    }

    if scores.p_correct >= policy.confident_exit_threshold {
        return PassDecision {
            pass_id,
            max_passes,
            run_extra_pass: false,
            deflect_to_tool_or_kb: false,
            expected_gain,
            expected_cost,
            net_benefit,
            reason: PassDecisionReason::AlreadyConfident,
        };
    }

    if expected_gain > expected_cost {
        PassDecision {
            pass_id,
            max_passes,
            run_extra_pass: true,
            deflect_to_tool_or_kb: false,
            expected_gain,
            expected_cost,
            net_benefit,
            reason: PassDecisionReason::RunExtraPassNetPositiveGain,
        }
    } else {
        PassDecision {
            pass_id,
            max_passes,
            run_extra_pass: false,
            deflect_to_tool_or_kb: false,
            expected_gain,
            expected_cost,
            net_benefit,
            reason: PassDecisionReason::ExpectedGainBelowCost,
        }
    }
}

/// Compute layer-pass reduction and TTCA summary for Zen 7 (12 Prelude + 16 Core + 12 Coda = 40 layers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveRunSummary {
    pub status: String,
    pub num_items: usize,
    pub max_passes: usize,
    pub mean_depth: f64,
    pub core_compute_reduction_frac: f64,
    pub total_layer_compute_reduction_frac: f64,
    pub mean_latency_s: f64,
    pub fixed_max_pass_latency_s: f64,
}

pub fn summarize_adaptive_depths(
    depths: &[usize],
    max_passes: usize,
    prelude_layers: usize,
    core_layers: usize,
    coda_layers: usize,
    base_pass1_latency_s: f64,
    per_extra_pass_latency_s: f64,
) -> Result<AdaptiveRunSummary, AdaptiveError> {
    if depths.is_empty() {
        return Err(AdaptiveError::EmptyInput("depths"));
    }
    if max_passes == 0 {
        return Err(AdaptiveError::InvalidParameter("max_passes must be >= 1"));
    }
    let n = depths.len();
    let mean_depth = depths.iter().sum::<usize>() as f64 / (n as f64);
    let core_reduction = 1.0 - (mean_depth / (max_passes as f64));
    let fixed_layers = (prelude_layers + max_passes * core_layers + coda_layers) as f64;
    let adaptive_layers =
        (prelude_layers as f64) + mean_depth * (core_layers as f64) + (coda_layers as f64);
    let total_reduction = 1.0 - (adaptive_layers / fixed_layers);
    let mean_latency_s =
        base_pass1_latency_s + (mean_depth - 1.0).max(0.0) * per_extra_pass_latency_s;
    let fixed_latency_s =
        base_pass1_latency_s + ((max_passes - 1) as f64) * per_extra_pass_latency_s;

    Ok(AdaptiveRunSummary {
        status: STATUS_EXPERIMENTAL_PROPOSAL.to_string(),
        num_items: n,
        max_passes,
        mean_depth,
        core_compute_reduction_frac: core_reduction,
        total_layer_compute_reduction_frac: total_reduction,
        mean_latency_s,
        fixed_max_pass_latency_s: fixed_latency_s,
    })
}

/// Pack signed 4-bit values in `[-7, +7]` (2 values per byte, offset-binary `+8`).
pub fn pack_signed_int4(values: &[i8]) -> Result<Vec<u8>, AdaptiveError> {
    if values.iter().any(|&v| !(-7..=7).contains(&v)) {
        return Err(AdaptiveError::InvalidParameter(
            "Q4 delta values must be in [-7, +7]",
        ));
    }
    let mut out = Vec::with_capacity(values.len().div_ceil(2));
    for chunk in values.chunks(2) {
        let lo = (chunk[0] + 8) as u8;
        let hi = if chunk.len() == 2 {
            (chunk[1] + 8) as u8
        } else {
            8_u8
        };
        out.push(lo | (hi << 4));
    }
    Ok(out)
}

/// Unpack signed 4-bit values packed with [`pack_signed_int4`].
pub fn unpack_signed_int4(bytes: &[u8], count: usize) -> Result<Vec<i8>, AdaptiveError> {
    let expected = count.div_ceil(2);
    if bytes.len() != expected {
        return Err(AdaptiveError::DimensionMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = Vec::with_capacity(count);
    for &b in bytes {
        let lo = ((b & 0x0F) as i8) - 8;
        out.push(lo);
        if out.len() < count {
            let hi = (((b >> 4) & 0x0F) as i8) - 8;
            out.push(hi);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_probes_and_cost_benefit_policy() {
        let policy = RecurrenceCostPolicy::default();

        // Uncertain + likely to improve + low budget pressure => run extra pass
        let run_case = ProbeScores {
            p_correct: 0.25,
            p_pass_improves: 0.80,
            p_budget_exhaustion: 0.05,
            p_needs_tool_or_kb: 0.10,
        };
        let dec = should_run_extra_pass(&run_case, 1, 3, &policy);
        assert!(dec.run_extra_pass);
        assert_eq!(dec.reason, PassDecisionReason::RunExtraPassNetPositiveGain);
        assert!(dec.expected_gain > dec.expected_cost);

        // High confidence => exit early
        let confident = ProbeScores {
            p_correct: 0.96,
            p_pass_improves: 0.70,
            p_budget_exhaustion: 0.0,
            p_needs_tool_or_kb: 0.05,
        };
        let dec_conf = should_run_extra_pass(&confident, 1, 3, &policy);
        assert!(!dec_conf.run_extra_pass);
        assert_eq!(dec_conf.reason, PassDecisionReason::AlreadyConfident);

        // Needs tool or KB => deflect instead of silent looping
        let needs_tool = ProbeScores {
            p_correct: 0.10,
            p_pass_improves: 0.90,
            p_budget_exhaustion: 0.0,
            p_needs_tool_or_kb: 0.82,
        };
        let dec_tool = should_run_extra_pass(&needs_tool, 1, 3, &policy);
        assert!(!dec_tool.run_extra_pass);
        assert!(dec_tool.deflect_to_tool_or_kb);
        assert_eq!(dec_tool.reason, PassDecisionReason::DeflectToToolOrKb);

        // Budget exhaustion drives expected cost above gain
        let budget_tight = ProbeScores {
            p_correct: 0.55,
            p_pass_improves: 0.40,
            p_budget_exhaustion: 0.90,
            p_needs_tool_or_kb: 0.10,
        };
        let dec_budget = should_run_extra_pass(&budget_tight, 1, 3, &policy);
        assert!(!dec_budget.run_extra_pass);
        assert_eq!(dec_budget.reason, PassDecisionReason::ExpectedGainBelowCost);

        // Max passes reached => always halt
        let dec_max = should_run_extra_pass(&run_case, 3, 3, &policy);
        assert!(!dec_max.run_extra_pass);
        assert_eq!(dec_max.reason, PassDecisionReason::MaxPassesReached);
    }

    #[test]
    fn test_temperature_and_platt_calibration_reduce_nll() {
        // Overconfident logits (true probability ~ sigmoid(z / 3.0))
        let mut samples = Vec::new();
        for i in -20..=20 {
            let z = (i as f64) * 0.4;
            let label = i >= 0;
            samples.push((z, label));
            // Add slight label noise near boundary to penalize overconfidence
            if (-4..=4).contains(&i) {
                samples.push((z, !label));
            }
        }
        let raw_nll = binary_nll(&samples, 1.0, 0.0, 1.0);
        let temp_cal = PlattCalibrator::fit_temperature(&samples).unwrap();
        let temp_nll = binary_nll(&samples, 1.0, 0.0, temp_cal.temperature);
        assert!(
            temp_nll <= raw_nll,
            "temperature calibration must not worsen NLL: {temp_nll} > {raw_nll}"
        );

        let platt_cal = PlattCalibrator::fit_platt(&samples, 30, 1e-4).unwrap();
        let platt_nll = binary_nll(&samples, platt_cal.scale_a, platt_cal.shift_b, 1.0);
        assert!(
            platt_nll <= raw_nll,
            "Platt calibration must improve or match NLL: {platt_nll} > {raw_nll}"
        );

        let probs: Vec<(f64, bool)> = samples
            .iter()
            .map(|&(z, y)| (temp_cal.calibrate(z), y))
            .collect();
        let ece = expected_calibration_error(&probs, 10);
        assert!((0.0..=1.0).contains(&ece));
    }

    #[test]
    fn test_linear_probe_suite_and_q4_delta_roundtrip() {
        let suite = ConfidenceProbeSuite {
            p_correct: LinearLogisticProbe::new(
                vec![1.0, 0.0, 0.0, 0.0],
                0.0,
                PlattCalibrator::default(),
            )
            .unwrap(),
            p_pass_improves: LinearLogisticProbe::new(
                vec![0.0, 1.0, 0.0, 0.0],
                0.0,
                PlattCalibrator::default(),
            )
            .unwrap(),
            p_budget_exhaustion: LinearLogisticProbe::new(
                vec![0.0, 0.0, 1.0, 0.0],
                -1.0,
                PlattCalibrator::default(),
            )
            .unwrap(),
            p_needs_tool_or_kb: LinearLogisticProbe::new(
                vec![0.0, 0.0, 0.0, 1.0],
                -2.0,
                PlattCalibrator::default(),
            )
            .unwrap(),
        };
        let scores = suite.evaluate(&[0.2, 4.0, 0.1, 0.0]).unwrap();
        assert!(scores.p_pass_improves > scores.p_correct);
        assert!(scores.p_needs_tool_or_kb < 0.2);

        let q4_vals: Vec<i8> = (-7..=7).collect();
        let packed = pack_signed_int4(&q4_vals).unwrap();
        let unpacked = unpack_signed_int4(&packed, q4_vals.len()).unwrap();
        assert_eq!(unpacked, q4_vals);
    }

    #[test]
    fn test_adaptive_summary_and_logit_confidence() {
        let summary = summarize_adaptive_depths(&[1, 1, 2, 3], 3, 12, 16, 12, 1.0, 0.4).unwrap();
        assert!((summary.mean_depth - 1.75).abs() < 1e-9);
        assert!(summary.core_compute_reduction_frac > 0.4);
        assert!(summary.total_layer_compute_reduction_frac > 0.25);

        let conf = logit_confidence_metrics(&[6.0, 0.1, -1.0, -2.0]).unwrap();
        assert!(conf.top1_prob > 0.99);
        assert!(conf.margin > 0.98);
        assert!(conf.entropy < 0.05);
    }
}
