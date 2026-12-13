//! Statistical proof primitives for Zen7 Sovereign Qualification (Phases III §12 & X §33).
//!
//! Provides:
//! - [`paired_bootstrap_ci`]: Deterministic paired bootstrap 95% confidence interval with
//!   absolute percentage-point delta, relative percentage delta, and two-sided paired p-value.
//! - [`clopper_pearson_zero_upper`]: Exact one-sided Clopper-Pearson upper confidence bound
//!   for zero-failure runs (`1 - (1 - confidence)^(1/n)`).
//! - [`mcnemar_exact_p`]: Exact two-sided McNemar binomial p-value for paired binary outcomes.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised by statistical routines.
#[derive(Debug, Error, PartialEq)]
pub enum StatsError {
    #[error("input slices must have identical lengths (zen={zen_len}, qwen={qwen_len})")]
    LengthMismatch { zen_len: usize, qwen_len: usize },
    #[error("input slices must be non-empty")]
    EmptyInput,
    #[error("n_resamples must be >= 1")]
    InvalidResamples,
    #[error("sample size n must be >= 1")]
    InvalidSampleSize,
    #[error("confidence must lie strictly in (0, 1), got {0}")]
    InvalidConfidence(f64),
    #[error("input contains non-finite value")]
    NonFiniteValue,
}

/// Output of [`paired_bootstrap_ci`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PairedBootstrapResult {
    /// Number of paired items.
    pub n: usize,
    /// Number of bootstrap resamples performed.
    pub n_resamples: usize,
    /// Deterministic PRNG seed used.
    pub seed: u64,
    /// Mean score of the candidate (Zen) arm.
    pub zen_mean: f64,
    /// Mean score of the baseline (Qwen) arm.
    pub qwen_mean: f64,
    /// Mean paired difference `zen_mean - qwen_mean` in raw score units.
    pub mean_delta_abs: f64,
    /// Mean paired difference in percentage points (`100.0 * mean_delta_abs`).
    pub mean_delta_pp: f64,
    /// Relative percentage change `100.0 * (zen_mean - qwen_mean) / qwen_mean` when `qwen_mean != 0`.
    pub mean_delta_rel_pct: Option<f64>,
    /// Lower bound of the 95% bootstrap percentile CI (raw score units).
    pub ci_low: f64,
    /// Upper bound of the 95% bootstrap percentile CI (raw score units).
    pub ci_high: f64,
    /// Lower bound of the 95% bootstrap percentile CI in percentage points.
    pub ci_low_pp: f64,
    /// Upper bound of the 95% bootstrap percentile CI in percentage points.
    pub ci_high_pp: f64,
    /// Two-sided centered-null paired bootstrap p-value in `(0, 1]`.
    pub p_value: f64,
}

/// Deterministic Xoshiro256** PRNG seeded via SplitMix64 (zero external RNG drift).
#[derive(Debug, Clone)]
struct DeterministicRng {
    state: [u64; 4],
}

impl DeterministicRng {
    fn from_seed(mut seed: u64) -> Self {
        let mut next_sm = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            state: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.state[1]
            .wrapping_mul(5)
            .rotate_left(7)
            .wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform index in `0..upper` using Lemire's rejection-free-bias-corrected method.
    #[inline]
    fn next_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % bound) as usize;
            }
        }
    }
}

/// Linearly interpolated quantile on a sorted slice (`p` in `[0.0, 1.0]`).
fn sorted_quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute a deterministic paired bootstrap 95% confidence interval and two-sided paired p-value.
///
/// Resamples paired differences `d_i = zen_scores[i] - qwen_scores[i]` with replacement
/// `n_resamples` times using a deterministic PRNG seeded by `seed`.
///
/// The two-sided p-value uses the centered-null paired bootstrap hypothesis test:
/// `null_i = d_i - mean(d)`, reporting `(1 + #{|boot_null_mean| >= |obs_mean|}) / (n_resamples + 1)`.
pub fn paired_bootstrap_ci(
    zen_scores: &[f64],
    qwen_scores: &[f64],
    n_resamples: usize,
    seed: u64,
) -> Result<PairedBootstrapResult, StatsError> {
    if zen_scores.len() != qwen_scores.len() {
        return Err(StatsError::LengthMismatch {
            zen_len: zen_scores.len(),
            qwen_len: qwen_scores.len(),
        });
    }
    if zen_scores.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    if n_resamples == 0 {
        return Err(StatsError::InvalidResamples);
    }
    if zen_scores.iter().any(|v| !v.is_finite()) || qwen_scores.iter().any(|v| !v.is_finite()) {
        return Err(StatsError::NonFiniteValue);
    }

    let n = zen_scores.len();
    let n_f = n as f64;
    let zen_mean = zen_scores.iter().sum::<f64>() / n_f;
    let qwen_mean = qwen_scores.iter().sum::<f64>() / n_f;
    let deltas: Vec<f64> = zen_scores
        .iter()
        .zip(qwen_scores.iter())
        .map(|(z, q)| z - q)
        .collect();
    let mean_delta_abs = deltas.iter().sum::<f64>() / n_f;
    let mean_delta_rel_pct = if qwen_mean.abs() > 1e-12 {
        Some(100.0 * mean_delta_abs / qwen_mean)
    } else {
        None
    };

    let mut rng = DeterministicRng::from_seed(seed);
    let mut boot_means = Vec::with_capacity(n_resamples);
    let obs_abs = mean_delta_abs.abs();
    let mut extreme_count: usize = 0;

    for _ in 0..n_resamples {
        let mut sum = 0.0_f64;
        for _ in 0..n {
            let idx = rng.next_usize(n);
            sum += deltas[idx];
        }
        let b_mean = sum / n_f;
        boot_means.push(b_mean);

        // Shifted-null mean under H0: E[delta] = 0 is simply (b_mean - mean_delta_abs)
        let null_mean = b_mean - mean_delta_abs;
        if null_mean.abs() + 1e-15 >= obs_abs {
            extreme_count += 1;
        }
    }

    boot_means.sort_by(|a, b| a.total_cmp(b));
    let ci_low = sorted_quantile(&boot_means, 0.025);
    let ci_high = sorted_quantile(&boot_means, 0.975);
    let p_value = if obs_abs <= 1e-15 {
        1.0
    } else {
        ((extreme_count + 1) as f64) / ((n_resamples + 1) as f64)
    };

    Ok(PairedBootstrapResult {
        n,
        n_resamples,
        seed,
        zen_mean,
        qwen_mean,
        mean_delta_abs,
        mean_delta_pp: mean_delta_abs * 100.0,
        mean_delta_rel_pct,
        ci_low,
        ci_high,
        ci_low_pp: ci_low * 100.0,
        ci_high_pp: ci_high * 100.0,
        p_value,
    })
}

/// Exact one-sided Clopper-Pearson upper confidence bound when `0` failures occur in `n` trials:
///
/// $$\text{UB}(0, n, c) = 1 - (1 - c)^{1/n}$$
///
/// Computed via `-((1 - c).ln() / n).exp_m1()` for full floating-point precision at large `n`.
/// For `n = 803` and `confidence = 0.95`, this yields `0.003723725...` (`0.372%`).
pub fn clopper_pearson_zero_upper(n: usize, confidence: f64) -> Result<f64, StatsError> {
    if n == 0 {
        return Err(StatsError::InvalidSampleSize);
    }
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(StatsError::InvalidConfidence(confidence));
    }
    let alpha = 1.0 - confidence;
    let upper = -(alpha.ln() / (n as f64)).exp_m1();
    Ok(upper)
}

/// Exact two-sided McNemar binomial p-value for paired binary pass/fail outcomes.
pub fn mcnemar_exact_p(zen_passed: &[bool], qwen_passed: &[bool]) -> Result<f64, StatsError> {
    if zen_passed.len() != qwen_passed.len() {
        return Err(StatsError::LengthMismatch {
            zen_len: zen_passed.len(),
            qwen_len: qwen_passed.len(),
        });
    }
    if zen_passed.is_empty() {
        return Err(StatsError::EmptyInput);
    }

    let mut b_wins: usize = 0; // zen pass, qwen fail
    let mut c_losses: usize = 0; // zen fail, qwen pass
    for (&z, &q) in zen_passed.iter().zip(qwen_passed.iter()) {
        match (z, q) {
            (true, false) => b_wins += 1,
            (false, true) => c_losses += 1,
            _ => {}
        }
    }

    let disc = b_wins + c_losses;
    if disc == 0 {
        return Ok(1.0);
    }
    let k = b_wins.min(c_losses);
    // Compute sum_{i=0..=k} C(disc, i) * 0.5^disc in log-space for numerical stability.
    let log_half_pow = -(disc as f64) * std::f64::consts::LN_2;
    let mut log_comb = 0.0_f64;
    let mut tail = 0.0_f64;
    for i in 0..=k {
        if i > 0 {
            log_comb += ((disc - i + 1) as f64).ln() - (i as f64).ln();
        }
        tail += (log_comb + log_half_pow).exp();
    }
    Ok((2.0 * tail).min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clopper_pearson_zero_of_803_matches_exact_bound() {
        let upper = clopper_pearson_zero_upper(803, 0.95).expect("valid bound");
        let direct = 1.0 - 0.05_f64.powf(1.0 / 803.0);
        assert!((upper - direct).abs() < 1e-12);
        // 0/803 => 0.0037237... = 0.372%
        assert!(
            (upper - 0.003723725).abs() < 1e-6,
            "expected ~0.0037237, got {upper}"
        );
        assert!((upper * 100.0 - 0.3723725).abs() < 1e-4);
    }

    #[test]
    fn clopper_pearson_rejects_invalid_inputs() {
        assert_eq!(
            clopper_pearson_zero_upper(0, 0.95),
            Err(StatsError::InvalidSampleSize)
        );
        assert!(matches!(
            clopper_pearson_zero_upper(100, 1.0),
            Err(StatsError::InvalidConfidence(_))
        ));
        assert!(matches!(
            clopper_pearson_zero_upper(100, 0.0),
            Err(StatsError::InvalidConfidence(_))
        ));
    }

    #[test]
    fn paired_bootstrap_ci_is_deterministic_and_detects_clear_gain() {
        // 24 paired items: baseline 10/24, candidate 20/24 (10 wins, 0 losses)
        let mut qwen = vec![1.0; 10];
        qwen.extend(vec![0.0; 14]);
        let mut zen = vec![1.0; 20];
        zen.extend(vec![0.0; 4]);

        let r1 = paired_bootstrap_ci(&zen, &qwen, 5_000, 1337).expect("bootstrap ok");
        let r2 = paired_bootstrap_ci(&zen, &qwen, 5_000, 1337).expect("bootstrap ok");
        assert_eq!(r1, r2, "bootstrap must be bit-for-bit deterministic");

        assert!((r1.mean_delta_abs - (10.0 / 24.0)).abs() < 1e-12);
        assert!((r1.mean_delta_pp - (1000.0 / 24.0)).abs() < 1e-9);
        assert!((r1.mean_delta_rel_pct.unwrap() - 100.0).abs() < 1e-9);
        assert!(r1.ci_low > 0.0, "CI lower bound should exceed 0");
        assert!(r1.ci_high <= 1.0);
        assert!(r1.p_value < 0.01, "expected p < 0.01, got {}", r1.p_value);
    }

    #[test]
    fn paired_bootstrap_ci_identical_arms_yields_zero_delta_and_p_one() {
        let scores = vec![1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let res = paired_bootstrap_ci(&scores, &scores, 1_000, 42).expect("bootstrap ok");
        assert_eq!(res.mean_delta_abs, 0.0);
        assert_eq!(res.ci_low, 0.0);
        assert_eq!(res.ci_high, 0.0);
        assert_eq!(res.p_value, 1.0);
    }

    #[test]
    fn mcnemar_exact_matches_known_binomial_case() {
        // 10 wins, 0 losses -> 2 * (0.5)^10 = 2 / 1024 = 0.001953125
        let mut qwen = vec![true; 10];
        qwen.extend(vec![false; 14]);
        let mut zen = vec![true; 20];
        zen.extend(vec![false; 4]);
        let p = mcnemar_exact_p(&zen, &qwen).expect("mcnemar ok");
        assert!((p - 0.001_953_125).abs() < 1e-12);
    }
}
