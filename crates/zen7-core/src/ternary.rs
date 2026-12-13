//! Phase VII §22–§24 Pure-Rust 1.75 bpp Base-3 Ternary Packing, FWHT-128 Rotation,
//! Sensitivity-Aware Mixed-Precision Policy, and Effective Weight Decomposition.
//!
//! Pure-Rust replacement for `zen7_ternary.py`:
//! - Exact **1.75 bpp** base-3 trit block layout (`pack_trits_128` / `unpack_trits_128`):
//!   `26` bytes base-3 trits (5 trits/byte since `3^5 = 243 <= 255`, 25 full bytes + 1 tail byte
//!   holding 3 trits) + `2` bytes IEEE-754 binary16 (FP16) block scale = `28` bytes per `128`
//!   weights (`28 * 8 / 128 = 1.75` bits/weight).
//! - Orthogonal **Walsh-Hadamard block-128** rotation (`fwht_128`) suppressing outliers prior to
//!   ternary quantization (`H_128 = H_128^T`, `H_128^2 = I_128`).
//! - Sensitivity-aware mixed-precision policy table protecting GDN, router, hyper-connections,
//!   norms, shared experts, and canonical `Q8_0` PLE n-gram table while quantizing routed MoE
//!   experts to NVFP4 or 1.75 bpp ternary.
//! - Effective weight decomposition: `W_eff = Q(W) + U V^T + S + DeltaW_domain`.

use serde::{Deserialize, Serialize};
use std::fmt;

pub const BLOCK_SIZE: usize = 128;
pub const TRIT_PACKED_BYTES: usize = 26;
pub const BLOCK_128_BYTES: usize = 28; // 26 bytes trits + 2 bytes FP16 scale = 1.75 bpp
pub const EFFECTIVE_BPP_128: f64 = (BLOCK_128_BYTES as f64 * 8.0) / (BLOCK_SIZE as f64);

#[derive(Debug, Clone, PartialEq)]
pub enum TernaryError {
    InvalidTrit { index: usize, value: i8 },
    CorruptBase3Byte { byte_index: usize, value: u8, max_valid: u8 },
    NonFiniteValue(&'static str),
    DimensionMismatch { expected: usize, actual: usize },
    InvalidShape(&'static str),
}

impl fmt::Display for TernaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTrit { index, value } => {
                write!(f, "invalid trit at index {index}: {value} (must be in {{-1, 0, +1}})")
            }
            Self::CorruptBase3Byte {
                byte_index,
                value,
                max_valid,
            } => write!(
                f,
                "corrupt base-3 byte at {byte_index}: {value} (must be < {max_valid})"
            ),
            Self::NonFiniteValue(ctx) => write!(f, "non-finite value in {ctx}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidShape(msg) => write!(f, "invalid shape: {msg}"),
        }
    }
}

impl std::error::Error for TernaryError {}

/// Exact IEEE-754 binary16 (FP16) conversion from FP32 (round-to-nearest-even).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7C00 | ((frac >> 13) as u16).max(1);
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow to Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // underflow to signed zero
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_lsb = 1_u32 << (shift - 1);
        let rounded = mant + half_lsb + ((mant >> shift) & 1) - 1;
        return sign | ((rounded >> shift) as u16);
    }

    let round_bit = 0x0000_1000_u32;
    let rounded_frac = frac + round_bit - 1 + ((frac >> 13) & 1);
    if (rounded_frac & 0x0080_0000) != 0 {
        // Mantissa overflow increments exponent
        let inc_exp = (new_exp + 1) as u16;
        if inc_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | (inc_exp << 10);
    }

    sign | ((new_exp as u16) << 10) | ((rounded_frac >> 13) as u16)
}

/// Exact IEEE-754 binary16 (FP16) conversion to FP32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal binary16 -> normalized binary32
            let mut m = frac;
            let mut e = 127_i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Pack 128 ternary trits (`{-1, 0, +1}`) + FP16 block scale into exact 28 bytes (1.75 bpp):
/// - bytes `0..26`: base-3 packed trits (25 bytes × 5 trits + 1 tail byte × 3 trits)
/// - bytes `26..28`: little-endian IEEE-754 binary16 scale.
pub fn pack_trits_128(trits: &[i8; BLOCK_SIZE], scale: f32) -> Result<[u8; BLOCK_128_BYTES], TernaryError> {
    if !scale.is_finite() {
        return Err(TernaryError::NonFiniteValue("pack_trits_128 scale"));
    }
    let mut out = [0_u8; BLOCK_128_BYTES];

    // 25 full groups of 5 trits (125 trits)
    for (group, slot) in out.iter_mut().enumerate().take(25) {
        let base = group * 5;
        let mut acc: u8 = 0;
        let mut pow3: u8 = 1;
        for offset in 0..5 {
            let t = trits[base + offset];
            if !(-1..=1).contains(&t) {
                return Err(TernaryError::InvalidTrit {
                    index: base + offset,
                    value: t,
                });
            }
            let digit = (t + 1) as u8;
            acc += digit * pow3;
            if offset < 4 {
                pow3 *= 3;
            }
        }
        *slot = acc;
    }

    // Final 3 trits (indices 125, 126, 127) in byte 25
    let mut tail_acc: u8 = 0;
    let mut pow3: u8 = 1;
    for offset in 0..3 {
        let idx = 125 + offset;
        let t = trits[idx];
        if !(-1..=1).contains(&t) {
            return Err(TernaryError::InvalidTrit {
                index: idx,
                value: t,
            });
        }
        tail_acc += ((t + 1) as u8) * pow3;
        if offset < 2 {
            pow3 *= 3;
        }
    }
    out[25] = tail_acc;

    let scale_bits = f32_to_f16(scale).to_le_bytes();
    out[26] = scale_bits[0];
    out[27] = scale_bits[1];
    Ok(out)
}

/// Unpack a 28-byte (1.75 bpp) base-3 block into 128 trits (`{-1, 0, +1}`) and FP32 scale.
pub fn unpack_trits_128(block: &[u8; BLOCK_128_BYTES]) -> Result<([i8; BLOCK_SIZE], f32), TernaryError> {
    let mut trits = [0_i8; BLOCK_SIZE];

    for (group, &byte_val) in block.iter().enumerate().take(25) {
        let mut val = byte_val;
        if val >= 243 {
            return Err(TernaryError::CorruptBase3Byte {
                byte_index: group,
                value: val,
                max_valid: 243,
            });
        }
        let base = group * 5;
        for offset in 0..5 {
            let digit = (val % 3) as i8;
            trits[base + offset] = digit - 1;
            val /= 3;
        }
    }

    let mut tail = block[25];
    if tail >= 27 {
        return Err(TernaryError::CorruptBase3Byte {
            byte_index: 25,
            value: tail,
            max_valid: 27,
        });
    }
    for offset in 0..3 {
        let digit = (tail % 3) as i8;
        trits[125 + offset] = digit - 1;
        tail /= 3;
    }

    let scale_bits = u16::from_le_bytes([block[26], block[27]]);
    let scale = f16_to_f32(scale_bits);
    if !scale.is_finite() {
        return Err(TernaryError::NonFiniteValue("unpack_trits_128 scale"));
    }
    Ok((trits, scale))
}

/// Orthogonal normalized Fast Walsh-Hadamard Transform of length 128 (`H_128^2 = I_128`).
pub fn fwht_128_in_place(buf: &mut [f32; BLOCK_SIZE]) {
    let mut h = 1_usize;
    while h < BLOCK_SIZE {
        let step = h * 2;
        for i in (0..BLOCK_SIZE).step_by(step) {
            for j in i..(i + h) {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
        }
        h = step;
    }
    let norm = (BLOCK_SIZE as f32).sqrt().recip();
    for v in buf.iter_mut() {
        *v *= norm;
    }
}

/// Pure functional wrapper around [`fwht_128_in_place`].
pub fn fwht_128(input: &[f32; BLOCK_SIZE]) -> [f32; BLOCK_SIZE] {
    let mut out = *input;
    fwht_128_in_place(&mut out);
    out
}

/// Quantize a 128-weight block to 1.75 bpp ternary using CAT-Q absmean + optional analytical
/// least-squares scale calibration (`alpha* = sum(w_i q_i) / sum(q_i^2)`).
pub fn quantize_block_128(
    weights: &[f32; BLOCK_SIZE],
    calibrate_scale: bool,
) -> Result<[u8; BLOCK_128_BYTES], TernaryError> {
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(TernaryError::NonFiniteValue("quantize_block_128 weights"));
    }
    let gamma = weights.iter().map(|w| w.abs()).sum::<f32>() / (BLOCK_SIZE as f32);
    if gamma <= 1e-12 {
        return pack_trits_128(&[0_i8; BLOCK_SIZE], 0.0);
    }

    let mut trits = [0_i8; BLOCK_SIZE];
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &w) in weights.iter().enumerate() {
        let q = (w / gamma).round().clamp(-1.0, 1.0) as i8;
        trits[i] = q;
        num += f64::from(w) * f64::from(q);
        den += f64::from(q) * f64::from(q);
    }
    let scale = if calibrate_scale && den > 0.0 {
        (num / den) as f32
    } else {
        gamma
    };
    pack_trits_128(&trits, scale)
}

/// Dequantize a 28-byte 1.75 bpp block back into 128 FP32 weights.
pub fn dequantize_block_128(block: &[u8; BLOCK_128_BYTES]) -> Result<[f32; BLOCK_SIZE], TernaryError> {
    let (trits, scale) = unpack_trits_128(block)?;
    let mut out = [0.0_f32; BLOCK_SIZE];
    for (dst, &q) in out.iter_mut().zip(trits.iter()) {
        *dst = f32::from(q) * scale;
    }
    Ok(out)
}

/// Precision tiers in Zen 7's sensitivity-aware mixed-precision table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecisionTier {
    /// 1.75 bpp base-3 packed ternary (26 B trits + 2 B FP16 scale per 128 weights).
    Ternary175Bpp,
    /// 4-bit NVIDIA FP4 (NVFP4) routed MoE expert weights.
    Nvfp4,
    /// 8-bit floating point (FP8) for shared dense experts.
    Fp8,
    /// Full BF16 for GDN, QSA, MoE router, Hyper-Connections, norms, embeddings, pass_bias.
    Bf16,
    /// Canonical shared Q8_0 PLE n-gram lookup table (`/data/models/ple/ple-c7311d67….gguf`).
    Q8_0,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorRole {
    RoutedMoeExpert,
    SharedExpert,
    GdnLinearAttn,
    QsaFullAttn,
    MoeRouter,
    HyperConnection,
    CanonicalPleNgram,
    EmbeddingOrLmHead,
    NormOrAdapter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantizationProfile {
    /// Zen 7 Flagship: NVFP4 routed experts, FP8 shared experts, BF16 GDN/router/HC, Q8_0 PLE.
    FlagshipNvfp4,
    /// Zen 7 Mini: 1.75 bpp ternary routed experts, BF16 shared/GDN/router/HC, Q8_0 PLE.
    MiniTernary175,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyAssignment {
    pub tensor_name: String,
    pub role: TensorRole,
    pub precision: PrecisionTier,
    pub rationale: &'static str,
}

/// Classify any Qwen4-35B-A3B / Zen 7 tensor into its sensitivity role.
pub fn classify_tensor_role(name: &str) -> TensorRole {
    let lower = name.trim().to_ascii_lowercase();
    if lower.contains("ngram_embedding") || has_segment(&lower, "ple") {
        return TensorRole::CanonicalPleNgram;
    }
    if lower.contains("shared_expert") {
        return TensorRole::SharedExpert;
    }
    if has_segment(&lower, "embed_tokens") || has_segment(&lower, "lm_head") {
        return TensorRole::EmbeddingOrLmHead;
    }
    if lower.contains("hyper_connection")
        || lower.contains(".hc_")
        || lower.starts_with("hc_")
        || lower.contains("workspace_entry")
        || lower.contains("cross_pass_mixer")
    {
        return TensorRole::HyperConnection;
    }
    if has_segment(&lower, "router")
        || lower.ends_with(".mlp.gate")
        || lower.ends_with(".mlp.gate.weight")
        || lower == "mlp.gate"
        || lower == "mlp.gate.weight"
    {
        return TensorRole::MoeRouter;
    }
    if has_segment(&lower, "gdn") || has_segment(&lower, "linear_attn") {
        return TensorRole::GdnLinearAttn;
    }
    if has_segment(&lower, "qsa")
        || has_segment(&lower, "self_attn")
        || has_segment(&lower, "indexer")
    {
        return TensorRole::QsaFullAttn;
    }
    if lower.contains("norm")
        || lower.contains("pass_bias")
        || lower.ends_with(".scales")
        || lower.ends_with(".biases")
        || lower.ends_with(".bias")
    {
        return TensorRole::NormOrAdapter;
    }
    let is_routed = (lower.contains("mlp.experts.") || lower.contains("switch_mlp."))
        && (lower.contains("gate_proj") || lower.contains("up_proj") || lower.contains("down_proj"));
    if is_routed {
        return TensorRole::RoutedMoeExpert;
    }
    TensorRole::NormOrAdapter
}

fn has_segment(path: &str, seg: &str) -> bool {
    path.split('.').any(|part| part == seg)
}

/// Assign a sensitivity-aware precision tier for a tensor under the selected Zen 7 profile.
pub fn assign_mixed_precision(name: &str, profile: QuantizationProfile) -> PolicyAssignment {
    let role = classify_tensor_role(name);
    let (precision, rationale) = match (role, profile) {
        (TensorRole::RoutedMoeExpert, QuantizationProfile::FlagshipNvfp4) => (
            PrecisionTier::Nvfp4,
            "routed MoE experts use NVFP4 in flagship serving profile",
        ),
        (TensorRole::RoutedMoeExpert, QuantizationProfile::MiniTernary175) => (
            PrecisionTier::Ternary175Bpp,
            "routed MoE experts use 1.75 bpp base-3 ternary in Zen 7 Mini",
        ),
        (TensorRole::SharedExpert, QuantizationProfile::FlagshipNvfp4) => (
            PrecisionTier::Fp8,
            "dense shared expert retained at FP8 in flagship profile",
        ),
        (TensorRole::SharedExpert, QuantizationProfile::MiniTernary175) => (
            PrecisionTier::Bf16,
            "dense shared expert protected at BF16 under ternary routed experts",
        ),
        (TensorRole::CanonicalPleNgram, _) => (
            PrecisionTier::Q8_0,
            "canonical shared PLE 20B n-gram table stored once as Q8_0",
        ),
        (TensorRole::GdnLinearAttn, _) => (
            PrecisionTier::Bf16,
            "GDN linear attention recurrence requires BF16 numerical stability",
        ),
        (TensorRole::QsaFullAttn, _) => (
            PrecisionTier::Bf16,
            "QSA attention & indexer retained at BF16",
        ),
        (TensorRole::MoeRouter, _) => (
            PrecisionTier::Bf16,
            "MoE router gates protected at BF16 to prevent routing collapse",
        ),
        (TensorRole::HyperConnection, _) => (
            PrecisionTier::Bf16,
            "4-stream Hyper-Connection highway & mixers protected at BF16",
        ),
        (TensorRole::EmbeddingOrLmHead, _) => (
            PrecisionTier::Bf16,
            "untied embeddings and lm_head retained at BF16",
        ),
        (TensorRole::NormOrAdapter, _) => (
            PrecisionTier::Bf16,
            "norms, biases, and loop adapters protected at BF16",
        ),
    };
    PolicyAssignment {
        tensor_name: name.to_string(),
        role,
        precision,
        rationale,
    }
}

/// Sparse outlier entry in `S` of `W_eff = Q(W) + U V^T + S + DeltaW_domain`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SparseEntry {
    pub row: usize,
    pub col: usize,
    pub value: f32,
}

/// Optional domain overlay delta `DeltaW_domain` (stored cleanly as reversible sparse or low-rank).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainDelta {
    pub namespace: String,
    pub entries: Vec<SparseEntry>,
}

/// Effective weight decomposition:
/// `W_eff = Q(W) + U V^T + S + DeltaW_domain`
/// where `Q(W)` is stored in 1.75 bpp base-3 block-128 format (optionally FWHT-128 rotated),
/// `U` has shape `(rows, rank)`, `V` has shape `(cols, rank)`, `S` holds exact sparse outliers,
/// and `domain_delta` holds an optional mountable/unmountable domain delta.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectiveWeightDecomposition {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub hadamard_rotated: bool,
    pub quantized_blocks: Vec<[u8; BLOCK_128_BYTES]>,
    pub low_rank_u: Vec<f32>,
    pub low_rank_v: Vec<f32>,
    pub sparse_outliers: Vec<SparseEntry>,
    pub domain_delta: Option<DomainDelta>,
}

impl EffectiveWeightDecomposition {
    /// Fit `W_eff = Q(W) + U V^T + S` for a row-major `(rows, cols)` matrix (`cols % 128 == 0`).
    pub fn fit(
        weights: &[f32],
        rows: usize,
        cols: usize,
        rank: usize,
        sparse_top_k: usize,
        use_hadamard: bool,
    ) -> Result<Self, TernaryError> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(BLOCK_SIZE) {
            return Err(TernaryError::InvalidShape(
                "rows must be > 0 and cols must be a positive multiple of 128",
            ));
        }
        if weights.len() != rows * cols {
            return Err(TernaryError::DimensionMismatch {
                expected: rows * cols,
                actual: weights.len(),
            });
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(TernaryError::NonFiniteValue("fit weights"));
        }

        // 1. Extract top-k magnitude outliers into S.
        let mut working = weights.to_vec();
        let mut sparse_outliers = Vec::new();
        if sparse_top_k > 0 {
            let mut indexed: Vec<(usize, f32)> = working
                .iter()
                .enumerate()
                .map(|(idx, &v)| (idx, v.abs()))
                .collect();
            indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(idx, _) in indexed.iter().take(sparse_top_k.min(working.len())) {
                let row = idx / cols;
                let col = idx % cols;
                let value = working[idx];
                if value != 0.0 {
                    sparse_outliers.push(SparseEntry { row, col, value });
                    working[idx] = 0.0;
                }
            }
        }

        // 2. Block-128 (optionally FWHT-128 rotated) 1.75 bpp ternary quantization -> Q(W).
        let blocks_per_row = cols / BLOCK_SIZE;
        let mut quantized_blocks = Vec::with_capacity(rows * blocks_per_row);
        let mut q_reconstructed = vec![0.0_f32; rows * cols];

        for r in 0..rows {
            for b in 0..blocks_per_row {
                let start = r * cols + b * BLOCK_SIZE;
                let mut block = [0.0_f32; BLOCK_SIZE];
                block.copy_from_slice(&working[start..start + BLOCK_SIZE]);
                if use_hadamard {
                    fwht_128_in_place(&mut block);
                }
                let packed = quantize_block_128(&block, true)?;
                let mut deq = dequantize_block_128(&packed)?;
                if use_hadamard {
                    // H_128 is self-inverse!
                    fwht_128_in_place(&mut deq);
                }
                q_reconstructed[start..start + BLOCK_SIZE].copy_from_slice(&deq);
                quantized_blocks.push(packed);
            }
        }

        // 3. Residual R = working - Q(W), approximated by rank-r SVD via deflated power iteration.
        let mut residual: Vec<f32> = working
            .iter()
            .zip(q_reconstructed.iter())
            .map(|(&w, &q)| w - q)
            .collect();

        let eff_rank = rank.min(rows).min(cols);
        let mut low_rank_u = vec![0.0_f32; rows * eff_rank];
        let mut low_rank_v = vec![0.0_f32; cols * eff_rank];

        for k in 0..eff_rank {
            // Deterministic initialization
            let mut v: Vec<f32> = (0..cols)
                .map(|c| (((c + 1) * (k + 3)) as f32).sin())
                .collect();
            normalize_in_place(&mut v);
            let mut u = vec![0.0_f32; rows];
            let mut sigma = 0.0_f32;

            for _ in 0..24 {
                // u = R * v
                for r in 0..rows {
                    let row_slice = &residual[r * cols..(r + 1) * cols];
                    u[r] = row_slice
                        .iter()
                        .zip(v.iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                }
                sigma = l2_norm(&u);
                if sigma <= 1e-10 {
                    break;
                }
                for val in &mut u {
                    *val /= sigma;
                }
                // v = R^T * u
                v.fill(0.0);
                for r in 0..rows {
                    let ur = u[r];
                    let row_slice = &residual[r * cols..(r + 1) * cols];
                    for (vj, &rij) in v.iter_mut().zip(row_slice.iter()) {
                        *vj += ur * rij;
                    }
                }
                let v_norm = l2_norm(&v);
                if v_norm <= 1e-10 {
                    sigma = 0.0;
                    break;
                }
                for val in &mut v {
                    *val /= v_norm;
                }
                sigma = v_norm;
            }

            if sigma > 1e-10 {
                // Absorb sigma into U so U * V^T approximates R.
                for r in 0..rows {
                    low_rank_u[r * eff_rank + k] = u[r] * sigma;
                }
                for c in 0..cols {
                    low_rank_v[c * eff_rank + k] = v[c];
                }
                // Deflate R <- R - sigma * u * v^T
                for r in 0..rows {
                    let us = u[r] * sigma;
                    let row_slice = &mut residual[r * cols..(r + 1) * cols];
                    for (rij, &vc) in row_slice.iter_mut().zip(v.iter()) {
                        *rij -= us * vc;
                    }
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            rank: eff_rank,
            hadamard_rotated: use_hadamard,
            quantized_blocks,
            low_rank_u,
            low_rank_v,
            sparse_outliers,
            domain_delta: None,
        })
    }

    /// Reconstruct `Q(W)` alone without low-rank, sparse, or domain terms.
    pub fn materialize_quantized_only(&self) -> Result<Vec<f32>, TernaryError> {
        let blocks_per_row = self.cols / BLOCK_SIZE;
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..blocks_per_row {
                let blk_idx = r * blocks_per_row + b;
                let mut deq = dequantize_block_128(&self.quantized_blocks[blk_idx])?;
                if self.hadamard_rotated {
                    fwht_128_in_place(&mut deq);
                }
                let start = r * self.cols + b * BLOCK_SIZE;
                out[start..start + BLOCK_SIZE].copy_from_slice(&deq);
            }
        }
        Ok(out)
    }

    /// Materialize full `W_eff = Q(W) + U V^T + S + DeltaW_domain`.
    pub fn materialize(&self) -> Result<Vec<f32>, TernaryError> {
        let mut out = self.materialize_quantized_only()?;

        if self.rank > 0 {
            for r in 0..self.rows {
                for c in 0..self.cols {
                    let mut sum = 0.0_f32;
                    for k in 0..self.rank {
                        sum += self.low_rank_u[r * self.rank + k]
                            * self.low_rank_v[c * self.rank + k];
                    }
                    out[r * self.cols + c] += sum;
                }
            }
        }

        for entry in &self.sparse_outliers {
            if entry.row < self.rows && entry.col < self.cols {
                out[entry.row * self.cols + entry.col] += entry.value;
            }
        }

        if let Some(delta) = &self.domain_delta {
            for entry in &delta.entries {
                if entry.row < self.rows && entry.col < self.cols {
                    out[entry.row * self.cols + entry.col] += entry.value;
                }
            }
        }

        Ok(out)
    }

    /// Compute `y = W_eff * x`.
    pub fn matvec(&self, x: &[f32]) -> Result<Vec<f32>, TernaryError> {
        if x.len() != self.cols {
            return Err(TernaryError::DimensionMismatch {
                expected: self.cols,
                actual: x.len(),
            });
        }
        let w = self.materialize()?;
        let mut y = vec![0.0_f32; self.rows];
        for (r, yr) in y.iter_mut().enumerate() {
            let row = &w[r * self.cols..(r + 1) * self.cols];
            *yr = row.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
        }
        Ok(y)
    }

    pub fn mount_domain_delta(&mut self, delta: DomainDelta) {
        self.domain_delta = Some(delta);
    }

    pub fn unmount_domain_delta(&mut self) -> Option<DomainDelta> {
        self.domain_delta.take()
    }
}

pub fn mean_squared_error(a: &[f32], b: &[f32]) -> Result<f64, TernaryError> {
    if a.len() != b.len() {
        return Err(TernaryError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    if a.is_empty() {
        return Ok(0.0);
    }
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    Ok(sum / (a.len() as f64))
}

/// Exact architectural parameter breakdown for Qwen4-35B-A3B + Zen 7.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4FootprintEstimate {
    pub routed_experts_params: u64,
    pub sensitive_core_params: u64,
    pub ple_params: u64,
    pub bf16_core_gb: f64,
    pub ternary_175bpp_routed_gb: f64,
    pub ternary_175bpp_core_bf16_sensitive_gb: f64,
    pub canonical_ple_q8_0_gb: f64,
}

pub fn estimate_qwen4_35b_footprint() -> Qwen4FootprintEstimate {
    let routed: u64 = 32_212_254_720; // 40 * 3 * 256 * 2048 * 512
    let ple: u64 = 19_341_401_948;
    let sensitive_core: u64 =
        1_017_118_720 + 1_011_553_920 + 343_023_616 + 285_744_640 + 125_911_040 + 20_971_520 + 4_464_640;

    let routed_blocks = routed.div_ceil(BLOCK_SIZE as u64);
    let routed_ternary_bytes = routed_blocks * (BLOCK_128_BYTES as u64);
    let sensitive_bf16_bytes = sensitive_core * 2;
    let ple_q8_bytes = ((ple as f64) * (8.5 / 8.0)).round() as u64; // Q8_0 (34B / 32 weights = 8.5 bpp)

    let to_gb = |bytes: u64| (bytes as f64) / 1_000_000_000.0;
    Qwen4FootprintEstimate {
        routed_experts_params: routed,
        sensitive_core_params: sensitive_core,
        ple_params: ple,
        bf16_core_gb: to_gb((routed + sensitive_core) * 2),
        ternary_175bpp_routed_gb: to_gb(routed_ternary_bytes),
        ternary_175bpp_core_bf16_sensitive_gb: to_gb(routed_ternary_bytes + sensitive_bf16_bytes),
        canonical_ple_q8_0_gb: to_gb(ple_q8_bytes),
    }
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt() as f32
}

fn normalize_in_place(v: &mut [f32]) {
    let n = l2_norm(v);
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_unpack_trits_128_exact_roundtrip_and_175_bpp() {
        assert_eq!(BLOCK_128_BYTES, 28);
        assert!((EFFECTIVE_BPP_128 - 1.75).abs() < 1e-12);

        let mut trits = [0_i8; BLOCK_SIZE];
        for (i, slot) in trits.iter_mut().enumerate() {
            *slot = match i % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        let scale = 0.375_f32; // Exact in binary16
        let packed = pack_trits_128(&trits, scale).unwrap();
        assert_eq!(packed.len(), 28);

        let (unpacked, out_scale) = unpack_trits_128(&packed).unwrap();
        assert_eq!(unpacked, trits);
        assert_eq!(out_scale, scale);

        // Corrupt base-3 byte must be rejected
        let mut corrupt = packed;
        corrupt[0] = 243;
        assert!(matches!(
            unpack_trits_128(&corrupt),
            Err(TernaryError::CorruptBase3Byte { byte_index: 0, .. })
        ));
        let mut corrupt_tail = packed;
        corrupt_tail[25] = 27;
        assert!(matches!(
            unpack_trits_128(&corrupt_tail),
            Err(TernaryError::CorruptBase3Byte { byte_index: 25, .. })
        ));
    }

    #[test]
    fn test_fwht_128_orthogonal_involution_and_outlier_suppression() {
        let mut x = [0.0_f32; BLOCK_SIZE];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin() * 0.1;
        }
        // Inject a heavy outlier spike
        x[7] = 12.0;

        let y = fwht_128(&x);
        let x_rt = fwht_128(&y);

        let max_err = x
            .iter()
            .zip(x_rt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "FWHT-128 must be self-inverse, err={max_err}");

        // Norm preservation ||H x||_2 == ||x||_2
        let nx = l2_norm(&x);
        let ny = l2_norm(&y);
        assert!((nx - ny).abs() < 1e-4, "norm mismatch: {nx} vs {ny}");

        // Quantizing in Hadamard domain achieves strictly lower MSE on spiky vector
        let direct_q = dequantize_block_128(&quantize_block_128(&x, true).unwrap()).unwrap();
        let direct_mse = mean_squared_error(&x, &direct_q).unwrap();

        let rot_q_domain = dequantize_block_128(&quantize_block_128(&y, true).unwrap()).unwrap();
        let rot_q = fwht_128(&rot_q_domain);
        let rot_mse = mean_squared_error(&x, &rot_q).unwrap();

        assert!(
            rot_mse < direct_mse * 0.5,
            "FWHT-128 should dramatically lower spiky quantization MSE: rot={rot_mse} vs direct={direct_mse}"
        );
    }

    #[test]
    fn test_mixed_precision_policy_table() {
        let routed_flagship = assign_mixed_precision(
            "model.layers.12.mlp.experts.42.gate_proj.weight",
            QuantizationProfile::FlagshipNvfp4,
        );
        assert_eq!(routed_flagship.precision, PrecisionTier::Nvfp4);

        let routed_mini = assign_mixed_precision(
            "model.layers.12.mlp.experts.42.down_proj.weight",
            QuantizationProfile::MiniTernary175,
        );
        assert_eq!(routed_mini.precision, PrecisionTier::Ternary175Bpp);

        let shared_flagship = assign_mixed_precision(
            "model.layers.12.mlp.shared_expert.up_proj.weight",
            QuantizationProfile::FlagshipNvfp4,
        );
        assert_eq!(shared_flagship.precision, PrecisionTier::Fp8);

        let shared_mini = assign_mixed_precision(
            "model.layers.12.mlp.shared_expert.up_proj.weight",
            QuantizationProfile::MiniTernary175,
        );
        assert_eq!(shared_mini.precision, PrecisionTier::Bf16);

        for sensitive in [
            "model.layers.3.linear_attn.q_proj.weight",
            "model.layers.3.mlp.gate.weight",
            "model.layers.3.hyper_connection.mixer.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ] {
            let p = assign_mixed_precision(sensitive, QuantizationProfile::MiniTernary175);
            assert_eq!(p.precision, PrecisionTier::Bf16, "tensor={sensitive}");
        }

        let ple = assign_mixed_precision(
            "model.ngram_embedding.table.weight",
            QuantizationProfile::MiniTernary175,
        );
        assert_eq!(ple.precision, PrecisionTier::Q8_0);
    }

    #[test]
    fn test_effective_weight_decomposition_mse_and_domain_delta() {
        let rows = 8;
        let cols = 128;
        let mut w = vec![0.0_f32; rows * cols];
        // Build structured matrix with low-rank component + outliers + background
        for r in 0..rows {
            for c in 0..cols {
                let u1 = ((r + 1) as f32 * 0.4).sin();
                let v1 = ((c + 1) as f32 * 0.11).cos();
                let u2 = ((r + 2) as f32 * 0.7).cos();
                let v2 = ((c + 3) as f32 * 0.07).sin();
                let bg = (((r * 131 + c * 17) % 29) as f32 - 14.0) * 0.015;
                w[r * cols + c] = 0.6 * u1 * v1 + 0.35 * u2 * v2 + bg;
            }
        }
        w[3 * cols + 19] = 9.5;
        w[6 * cols + 91] = -8.2;

        let mut decomp = EffectiveWeightDecomposition::fit(&w, rows, cols, 2, 4, true).unwrap();
        let q_only = decomp.materialize_quantized_only().unwrap();
        let w_eff = decomp.materialize().unwrap();

        let mse_q = mean_squared_error(&w, &q_only).unwrap();
        let mse_eff = mean_squared_error(&w, &w_eff).unwrap();
        assert!(
            mse_eff < mse_q * 0.1,
            "Q(W)+UV^T+S must beat Q(W) alone: mse_eff={mse_eff} vs mse_q={mse_q}"
        );
        assert!(mse_eff < 0.02, "expected tight roundtrip MSE, got {mse_eff}");

        // Mount & unmount domain delta is exact bit-for-bit reversible
        let before_bits: Vec<u32> = w_eff.iter().map(|v| v.to_bits()).collect();
        decomp.mount_domain_delta(DomainDelta {
            namespace: "hanzo_oss".to_string(),
            entries: vec![SparseEntry {
                row: 0,
                col: 5,
                value: 1.25,
            }],
        });
        let with_delta = decomp.materialize().unwrap();
        assert_ne!(with_delta[5].to_bits(), before_bits[5]);

        let removed = decomp.unmount_domain_delta();
        assert!(removed.is_some());
        let after = decomp.materialize().unwrap();
        let after_bits: Vec<u32> = after.iter().map(|v| v.to_bits()).collect();
        assert_eq!(after_bits, before_bits);

        let fp = estimate_qwen4_35b_footprint();
        assert!(fp.ternary_175bpp_routed_gb < 7.2);
        assert!(fp.bf16_core_gb > 69.0);
    }
}
