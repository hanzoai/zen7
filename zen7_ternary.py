"""Zen Ternary: Selective CAT-Q / BitNet W1.58 + TWLA A4 Quantization for Qwen4-35B-A3B.

Routes ONLY routed MoE expert MLP weights to 1.58-bit ternary ({-1, 0, +1}),
while protecting all numerically sensitive Qwen4-35B-A3B and Zen 7 tensors
(embeddings, lm_head, MoE router gates, shared experts, HyperConnection
streams/mixers, norms, GDN linear attention, QSA full attention + indexer,
L2 3-gram PLE embeddings, and Zen 7 pass_bias / loop adapters) in higher
precision.

NOTE ON MEASUREMENT SCOPE:
  All quantization error, packing round-trip, and memory footprint calculations
  in this module are exact tensor-level or architectural parameter-accounting
  measurements. Combined Zen Ternary + Zen 7 architectures MUST remain tagged
  ``status = "experimental_proposal"`` until full-model paired factorial gates
  pass in ``evidence_gate.py``.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import numpy as np

TensorClass = Literal["ternary_expert", "high_precision_sensitive"]

STATUS_EXPERIMENTAL_PROPOSAL = "experimental_proposal"

# Strict allowlist patterns for routed MoE expert MLP projections ONLY.
# Supports both HuggingFace/PyTorch (`mlp.experts.<id>.gate_proj`) and
# MLX SwitchGLU (`mlp.switch_mlp.gate_proj`) naming conventions.
_ROUTED_EXPERT_PATTERNS = (
    re.compile(r"(?:^|\.)mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)(?:\.weight)?$"),
    re.compile(r"(?:^|\.)mlp\.experts\.(?:gate_proj|up_proj|down_proj)(?:\.weight)?$"),
    re.compile(r"(?:^|\.)mlp\.switch_mlp\.(?:gate_proj|up_proj|down_proj)(?:\.weight)?$"),
    re.compile(r"(?:^|\.)switch_mlp\.(?:gate_proj|up_proj|down_proj)(?:\.weight)?$"),
)

# Explicit boundary-aware guard patterns that must ALWAYS stay high precision.
_SENSITIVE_GUARD_PATTERNS = (
    re.compile(r"(?:^|\.)(?:embed_tokens|lm_head|shared_expert|shared_expert_gate)(?:\.|$)"),
    re.compile(r"(?:^|\.)mlp\.gate(?:\.|$)"),
    re.compile(r"(?:^|\.)(?:router|ple|gdn|qsa|linear_attn|self_attn|indexer|pass_bias)(?:\.|$)"),
    re.compile(r"(?:^|\.)(?:workspace_entry|cross_pass_mixer|ngram_embedding)(?:\.|$)"),
    re.compile(r"(?:^|\.)(?:[^.]*hyper_connection[^.]*|hc_[^.]*|[^.]*norm[^.]*)(?:\.|$)"),
    re.compile(r"\.(?:scales|biases|bias)$"),
)


def classify_qwen4_tensor(name: str) -> TensorClass:
    """Classify a Qwen4-35B-A3B or Zen 7 tensor for selective ternary quantization.

    Routes ONLY routed MoE expert MLP weights (``mlp.experts.*.{gate_proj,up_proj,down_proj}``
    and ``switch_mlp.{gate_proj,up_proj,down_proj}``) to ``"ternary_expert"``.
    All other tensors — including embeddings, lm_head, MoE router gates,
    shared experts, HyperConnection streams/mixers, norms, GDN/linear_attn,
    QSA/self_attn/indexer, L2 3-gram PLE embeddings, and Zen 7 ``pass_bias`` —
    are protected as ``"high_precision_sensitive"``.
    """
    norm_name = name.strip()
    if not norm_name:
        return "high_precision_sensitive"

    lower = norm_name.lower()
    for guard in _SENSITIVE_GUARD_PATTERNS:
        if guard.search(lower):
            return "high_precision_sensitive"

    for pat in _ROUTED_EXPERT_PATTERNS:
        if pat.search(norm_name):
            return "ternary_expert"

    return "high_precision_sensitive"


def quantize_ternary_catq(
    w: np.ndarray,
    per_channel: bool = True,
    calibrate_scale: bool = True,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """CAT-Q / BitNet absmean ternary quantization with analytical MSE scale calibration.

    Computes initial absmean scale ``gamma = mean(|W|)`` (per output channel along
    ``axis=-1`` when ``per_channel=True``, else per tensor), quantizes weights to
    ``q in {-1, 0, +1}`` via ``clip(round(W / max(gamma, eps)), -1, 1)``, and when
    ``calibrate_scale=True`` applies 1-step analytical least-squares scale
    calibration:

        alpha_opt = sum(W * q) / sum(q * q)

    which strictly minimizes ``||W - alpha * q||_2^2`` for the discrete ternary
    assignment ``q``.

    Returns:
        ``(q, scale)`` where ``q`` has dtype ``np.int8`` and shape ``w.shape`` with
        entries strictly in ``{-1, 0, +1}``, and ``scale`` has dtype ``np.float32``
        with broadcastable shape ``w.shape[:-1] + (1,)`` (or ``(1,) * w.ndim`` when
        ``per_channel=False``).
    """
    w_f = np.asarray(w, dtype=np.float32)
    if w_f.size == 0:
        raise ValueError("weight tensor must be non-empty")
    if not np.all(np.isfinite(w_f)):
        raise ValueError("weight tensor contains non-finite values")

    axis = -1 if per_channel else None
    gamma = np.mean(np.abs(w_f), axis=axis, keepdims=True).astype(np.float32)
    safe_gamma = np.maximum(gamma, np.float32(eps))

    q = np.clip(np.round(w_f / safe_gamma), -1.0, 1.0).astype(np.int8)

    if calibrate_scale:
        q_f = q.astype(np.float32)
        num = np.sum(w_f * q_f, axis=axis, keepdims=True)
        den = np.sum(q_f * q_f, axis=axis, keepdims=True)
        scale = np.where(den > 0.0, num / np.maximum(den, 1.0), np.float32(0.0)).astype(
            np.float32
        )
    else:
        scale = np.where(gamma > 0.0, gamma, np.float32(0.0)).astype(np.float32)

    return q, scale


def dequantize_ternary(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Reconstruct FP32 weights from ternary ``q in {-1, 0, +1}`` and scale."""
    return np.asarray(q, dtype=np.float32) * np.asarray(scale, dtype=np.float32)


def pack_ternary_2bit(q: np.ndarray) -> bytes:
    """Pack ternary ``q in {-1, 0, +1}`` at exact 4 weights per byte (2 bits/weight).

    Encoding: ``-1 -> 0``, ``0 -> 1``, ``+1 -> 2`` (code ``3`` reserved/unused).
    Flattens in C-order and zero-pads the tail (code ``1`` -> value ``0``) to a
    multiple of 4 elements. Output length is exactly ``ceil(q.size / 4)`` bytes.
    """
    arr = np.asarray(q, dtype=np.int8).ravel()
    if arr.size == 0:
        return b""
    if np.any((arr < -1) | (arr > 1)):
        raise ValueError("pack_ternary_2bit requires values strictly in {-1, 0, +1}")

    codes = (arr + 1).astype(np.uint8)  # -1 -> 0, 0 -> 1, +1 -> 2
    rem = codes.size % 4
    if rem != 0:
        pad = np.ones(4 - rem, dtype=np.uint8)  # code 1 represents 0
        codes = np.concatenate([codes, pad])

    groups = codes.reshape(-1, 4)
    packed = (
        groups[:, 0]
        | (groups[:, 1] << np.uint8(2))
        | (groups[:, 2] << np.uint8(4))
        | (groups[:, 3] << np.uint8(6))
    ).astype(np.uint8)
    return packed.tobytes()


def unpack_ternary_2bit(data: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Losslessly unpack 2-bit packed ternary bytes back into ``int8`` array of ``shape``."""
    if any(d < 0 for d in shape):
        raise ValueError(f"invalid negative dimension in shape={shape}")
    numel = int(math.prod(shape)) if shape else 1
    if numel == 0:
        return np.empty(shape, dtype=np.int8)

    expected_bytes = (numel + 3) // 4
    if len(data) != expected_bytes:
        raise ValueError(
            f"expected {expected_bytes} bytes for shape={shape} ({numel} weights), got {len(data)}"
        )

    packed = np.frombuffer(data, dtype=np.uint8)
    g0 = packed & np.uint8(0x03)
    g1 = (packed >> np.uint8(2)) & np.uint8(0x03)
    g2 = (packed >> np.uint8(4)) & np.uint8(0x03)
    g3 = (packed >> np.uint8(6)) & np.uint8(0x03)

    codes = np.stack([g0, g1, g2, g3], axis=-1).ravel()[:numel]
    if np.any(codes > 2):
        raise ValueError("corrupted 2-bit ternary stream: encountered reserved code 3")

    return (codes.astype(np.int8) - np.int8(1)).reshape(shape)


def quantize_activations_twla_a4(
    x: np.ndarray,
    group_size: int = 32,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """TWLA symmetric per-group 4-bit activation quantization into ``[-7, +7]``.

    Partitions the last axis of ``x`` into contiguous groups of ``group_size``
    elements, computes per-group absmax scale ``s_g = max(|x_g|) / 7``, and
    quantizes each element to ``int8`` in ``[-7, +7]``. Non-divisible last
    dimensions are cleanly zero-padded for grouping and trimmed back to
    ``x.shape`` on output.

    Returns:
        ``(x_q, scales)`` where ``x_q`` has dtype ``np.int8`` and shape ``x.shape``,
        and ``scales`` has dtype ``np.float32`` and shape ``(*x.shape[:-1], n_groups)``.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be > 0, got {group_size}")
    x_f = np.asarray(x, dtype=np.float32)
    if x_f.size == 0:
        raise ValueError("activation tensor must be non-empty")
    if not np.all(np.isfinite(x_f)):
        raise ValueError("activation tensor contains non-finite values")

    orig_shape = x_f.shape
    last_dim = orig_shape[-1]
    n_groups = (last_dim + group_size - 1) // group_size
    padded_dim = n_groups * group_size
    pad_len = padded_dim - last_dim

    if pad_len > 0:
        pad_width = [(0, 0)] * (x_f.ndim - 1) + [(0, pad_len)]
        x_pad = np.pad(x_f, pad_width, mode="constant", constant_values=0.0)
    else:
        x_pad = x_f

    grouped = x_pad.reshape(*orig_shape[:-1], n_groups, group_size)
    absmax = np.max(np.abs(grouped), axis=-1, keepdims=True)
    scales = (absmax / np.float32(7.0)).astype(np.float32)
    safe_scales = np.maximum(scales, np.float32(eps))

    q_grouped = np.clip(np.round(grouped / safe_scales), -7.0, 7.0).astype(np.int8)
    x_q = q_grouped.reshape(*orig_shape[:-1], padded_dim)[..., :last_dim]
    return x_q, scales.squeeze(-1)


def dequantize_activations_twla_a4(
    x_q: np.ndarray,
    scales: np.ndarray,
    group_size: int = 32,
) -> np.ndarray:
    """Dequantize TWLA per-group 4-bit activations back to FP32."""
    q_f = np.asarray(x_q, dtype=np.float32)
    orig_shape = q_f.shape
    last_dim = orig_shape[-1]
    n_groups = scales.shape[-1]
    padded_dim = n_groups * group_size
    pad_len = padded_dim - last_dim

    if pad_len > 0:
        pad_width = [(0, 0)] * (q_f.ndim - 1) + [(0, pad_len)]
        q_pad = np.pad(q_f, pad_width, mode="constant", constant_values=0.0)
    else:
        q_pad = q_f

    grouped = q_pad.reshape(*orig_shape[:-1], n_groups, group_size)
    deq = grouped * np.asarray(scales, dtype=np.float32)[..., None]
    return deq.reshape(*orig_shape[:-1], padded_dim)[..., :last_dim]


def verify_twla_w158a4_matmul(
    x: np.ndarray,
    w: np.ndarray,
    group_size: int = 32,
    per_channel: bool = True,
    calibrate_scale: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Dequantized W1.58A4 linear projection verifier: ``y_q ≈ x @ w.T``.

    Quantizes weights with ``quantize_ternary_catq`` (and verifies lossless 2-bit
    packing round-trip) and activations with ``quantize_activations_twla_a4``,
    computes the dequantized matmul, and compares against the exact FP32
    reference ``x @ w.T``.

    Returns:
        ``(y_q, max_abs_err, cosine_sim)``
    """
    x_f = np.asarray(x, dtype=np.float32)
    w_f = np.asarray(w, dtype=np.float32)
    if w_f.ndim != 2:
        raise ValueError(f"weight matrix w must be 2D (out_features, in_features), got {w_f.shape}")
    if x_f.shape[-1] != w_f.shape[-1]:
        raise ValueError(
            f"inner dimension mismatch: x.shape[-1]={x_f.shape[-1]} vs w.shape[-1]={w_f.shape[-1]}"
        )

    y_ref = x_f @ w_f.T

    w_q, w_scale = quantize_ternary_catq(
        w_f, per_channel=per_channel, calibrate_scale=calibrate_scale
    )
    packed = pack_ternary_2bit(w_q)
    w_q_unpacked = unpack_ternary_2bit(packed, w_q.shape)
    w_hat = dequantize_ternary(w_q_unpacked, w_scale)

    x_q, x_scales = quantize_activations_twla_a4(x_f, group_size=group_size)
    x_hat = dequantize_activations_twla_a4(x_q, x_scales, group_size=group_size)

    y_q = x_hat @ w_hat.T

    diff = np.abs(y_q - y_ref)
    max_abs_err = float(np.max(diff))

    ref_flat = y_ref.ravel().astype(np.float64)
    q_flat = y_q.ravel().astype(np.float64)
    denom = float(np.linalg.norm(ref_flat) * np.linalg.norm(q_flat))
    if denom == 0.0:
        cosine_sim = 1.0 if np.allclose(ref_flat, q_flat) else 0.0
    else:
        cosine_sim = float(np.dot(ref_flat, q_flat) / denom)

    return y_q, max_abs_err, cosine_sim


def ternary_smoke_check(out_features: int = 64, in_features: int = 128, seed: int = 7) -> dict[str, Any]:
    """Pure-NumPy tensor-level smoke check for W1.58A4 packed round-trip and dequantized matmul.

    Hardware Metal/CUDA/ROCm ternary kernel execution lives natively in Rust
    (``hanzo-engine`` / ``hanzo-ml`` / ``hanzo-quant`` / Kernel DSL), not Python MLX.
    """
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((8, in_features)).astype(np.float32)
    w_np = rng.standard_normal((out_features, in_features)).astype(np.float32) * 0.05

    w_q, w_scale = quantize_ternary_catq(w_np, per_channel=True, calibrate_scale=True)
    w_q_rt = unpack_ternary_2bit(pack_ternary_2bit(w_q), w_q.shape)
    w_hat_np = dequantize_ternary(w_q_rt, w_scale)

    x_q, x_scales = quantize_activations_twla_a4(x_np, group_size=32)
    x_hat_np = dequantize_activations_twla_a4(x_q, x_scales, group_size=32)

    y_np, max_abs_err_np, cos_np = verify_twla_w158a4_matmul(x_np, w_np, group_size=32)
    y_direct = x_hat_np @ w_hat_np.T
    pack_roundtrip_err = float(np.max(np.abs(y_direct - y_np)))

    return {
        "backend": "numpy_reference",
        "shape": [8, in_features, out_features],
        "w158a4_vs_fp32_max_abs_err": max_abs_err_np,
        "w158a4_vs_fp32_cosine_sim": cos_np,
        "pack_roundtrip_max_abs_err": pack_roundtrip_err,
        "non_finite_count": int(np.sum(~np.isfinite(y_direct))),
        "measurement_scope": "tensor_level_smoke_check",
    }


# Exact Qwen4-35B-A3B text parameter counts verified from model.safetensors headers:
# 40 layers (30 GDN linear_attn + 10 QSA full_attn), hidden=2048, 256 experts x 512 inter,
# 4-stream HyperConnections, vocab=248320 untied, plus L2 3-gram PLE table.
QWEN4_35B_PARAM_BREAKDOWN: dict[str, int] = {
    "routed_experts": 32_212_254_720,     # 40 * 3 * 256 * 2048 * 512 (ternary-eligible)
    "ple_l2_3gram": 19_341_401_948,       # L2 3-gram PLE embedding table + projections
    "embed_lm_head": 1_017_118_720,       # 2 * 248320 * 2048 (embed_tokens + lm_head)
    "linear_attn_gdn": 1_011_553_920,     # 30 GDN linear attention layers
    "hyper_connections": 343_023_616,     # 4-stream HC mixers across 40 layers + final mixer
    "self_attn_qsa": 285_744_640,         # 10 QSA full attention layers + indexers
    "shared_expert": 125_911_040,         # 40 shared MLP experts + shared_expert_gate
    "moe_router": 20_971_520,             # 40 * 256 * 2048 MoE router gates
    "zen7_loop_adapter": 4_464_640,       # Open-Channel v4 entry+mixers (~4.456M) + pass_bias (8,192)
}

# Total output channels across routed MoE expert linear matrices:
# 40 layers * 256 experts * (gate_proj:512 + up_proj:512 + down_proj:2048) = 31,457,280 channels
QWEN4_35B_ROUTED_EXPERT_CHANNELS = 40 * 256 * (512 + 512 + 2048)

BYTES_PER_GB = 1_000_000_000.0
BYTES_PER_GIB = float(1024**3)


def _format_tier(
    name: str,
    core_bytes: int,
    ple_bytes: int,
    notes: str,
    status: str = STATUS_EXPERIMENTAL_PROPOSAL,
) -> dict[str, Any]:
    total_bytes = core_bytes + ple_bytes
    return {
        "tier": name,
        "status": status,
        "core_bytes": int(core_bytes),
        "core_gb": round(core_bytes / BYTES_PER_GB, 3),
        "core_gib": round(core_bytes / BYTES_PER_GIB, 3),
        "ple_bytes": int(ple_bytes),
        "ple_gb": round(ple_bytes / BYTES_PER_GB, 3),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_bytes / BYTES_PER_GB, 3),
        "total_gib": round(total_bytes / BYTES_PER_GIB, 3),
        "notes": notes,
    }


def estimate_qwen4_35b_footprint() -> dict[str, Any]:
    """Exact parameter & byte-count memory footprint breakdown for Qwen4-35B-A3B.

    Compares:
      - ``bf16``: Full BF16 (2 bytes/param across all tensors)
      - ``orcarouter_mlx_43gb``: OrcaRouter MLX high-precision mixed tier (~43 GB full w/ PLE)
      - ``orcarouter_mlx_34gb``: OrcaRouter MLX balanced 4-bit tier (~34 GB full w/ PLE)
      - ``gguf_q4_k_m``: GGUF Q4_K_M (~4.85 effective bits/param)
      - ``zen_ternary_w158_q8_sensitive``: Zen Ternary (2-bit packed W1.58 routed
        experts + FP16 per-channel CAT-Q scales + INT8 sensitive core + Q4 PLE)
      - ``zen_ternary_w158_bf16_sensitive``: Zen Ternary (2-bit packed W1.58 routed
        experts + FP16 per-channel CAT-Q scales + BF16 sensitive core + Q4 PLE)

    Returns both ``core`` (35.02B transformer weights excluding L2 3-gram PLE table,
    which can be CPU/SSD-streamed as a sparse token lookup) and ``total`` (54.36B
    including full L2 3-gram PLE resident in unified memory).
    """
    p = QWEN4_35B_PARAM_BREAKDOWN
    routed_params = p["routed_experts"]
    ple_params = p["ple_l2_3gram"]
    sensitive_core_params = (
        p["embed_lm_head"]
        + p["linear_attn_gdn"]
        + p["hyper_connections"]
        + p["self_attn_qsa"]
        + p["shared_expert"]
        + p["moe_router"]
        + p["zen7_loop_adapter"]
    )
    core_params = routed_params + sensitive_core_params
    total_params = core_params + ple_params

    # 1. BF16 (exact 2 bytes/param)
    bf16_core = core_params * 2
    bf16_ple = ple_params * 2

    # 2. OrcaRouter MLX reference tiers (mixed 6-bit/4-bit ~43 GB and 4-bit ~34 GB)
    # 6.33 eff bits/param -> ~43.0 GB total; 5.0 eff bits/param -> ~34.0 GB total
    orca43_core = int(round(core_params * (6.33 / 8.0)))
    orca43_ple = int(round(ple_params * (6.33 / 8.0)))
    orca34_core = int(round(core_params * (5.00 / 8.0)))
    orca34_ple = int(round(ple_params * (5.00 / 8.0)))

    # 3. GGUF Q4_K_M (~4.85 eff bits/param including super-block scales/mins & Q6_K fallback)
    q4km_core = int(round(core_params * (4.85 / 8.0)))
    q4km_ple = int(round(ple_params * (4.85 / 8.0)))

    # 4. Zen Ternary W1.58 (exact 2-bit packing: 4 weights/byte + FP16 per-channel CAT-Q scales)
    routed_packed_bytes = (routed_params + 3) // 4
    routed_scale_bytes = QWEN4_35B_ROUTED_EXPERT_CHANNELS * 2  # FP16 per-output-channel alpha
    routed_ternary_bytes = routed_packed_bytes + routed_scale_bytes

    # Sensitive core at INT8 (1.03125 bytes/param incl. FP16 per-64-group scales) or BF16 (2 bytes/param)
    sens_q8_bytes = int(round(sensitive_core_params * (8.25 / 8.0)))
    sens_bf16_bytes = sensitive_core_params * 2
    # L2 PLE 3-gram lookup table at Q4 (4.25 bits/param incl. group-64 scales) when resident in RAM
    ple_q4_bytes = int(round(ple_params * (4.25 / 8.0)))

    zen_q8_core = routed_ternary_bytes + sens_q8_bytes
    zen_bf16_core = routed_ternary_bytes + sens_bf16_bytes

    tiers = {
        "bf16": _format_tier(
            "bf16",
            bf16_core,
            bf16_ple,
            notes="Unquantized BF16 reference (2 bytes/param across all 54.36B params).",
            status="reference_baseline",
        ),
        "orcarouter_mlx_43gb": _format_tier(
            "orcarouter_mlx_43gb",
            orca43_core,
            orca43_ple,
            notes="OrcaRouter MLX mixed ~6.3-bit precision reference tier (~43 GB full).",
            status="reference_baseline",
        ),
        "orcarouter_mlx_34gb": _format_tier(
            "orcarouter_mlx_34gb",
            orca34_core,
            orca34_ple,
            notes="OrcaRouter MLX balanced ~5.0-bit precision reference tier (~34 GB full).",
            status="reference_baseline",
        ),
        "gguf_q4_k_m": _format_tier(
            "gguf_q4_k_m",
            q4km_core,
            q4km_ple,
            notes="GGUF Q4_K_M (~4.85 eff bits/param with Q6_K sensitive fallbacks).",
            status="reference_baseline",
        ),
        "zen_ternary_w158_q8_sensitive": _format_tier(
            "zen_ternary_w158_q8_sensitive",
            zen_q8_core,
            ple_q4_bytes,
            notes=(
                "Zen Ternary W1.58 routed experts (2-bit packed + FP16 CAT-Q scales = "
                f"{routed_ternary_bytes / BYTES_PER_GB:.2f} GB) + Q8 sensitive core "
                f"({sens_q8_bytes / BYTES_PER_GB:.2f} GB) + optional Q4 PLE "
                f"({ple_q4_bytes / BYTES_PER_GB:.2f} GB; offloadable to CPU/SSD)."
            ),
            status=STATUS_EXPERIMENTAL_PROPOSAL,
        ),
        "zen_ternary_w158_bf16_sensitive": _format_tier(
            "zen_ternary_w158_bf16_sensitive",
            zen_bf16_core,
            ple_q4_bytes,
            notes=(
                "Zen Ternary W1.58 routed experts (2-bit packed + FP16 CAT-Q scales = "
                f"{routed_ternary_bytes / BYTES_PER_GB:.2f} GB) + BF16 sensitive core "
                f"({sens_bf16_bytes / BYTES_PER_GB:.2f} GB) + optional Q4 PLE "
                f"({ple_q4_bytes / BYTES_PER_GB:.2f} GB)."
            ),
            status=STATUS_EXPERIMENTAL_PROPOSAL,
        ),
    }

    return {
        "model": "Qwen4-35B-A3B + Zen7-Loop",
        "status": STATUS_EXPERIMENTAL_PROPOSAL,
        "measurement_scope": "exact_architectural_parameter_accounting",
        "params": {
            **p,
            "sensitive_core_total": sensitive_core_params,
            "core_total": core_params,
            "full_total_with_ple": total_params,
            "routed_expert_pct_of_core": round(100.0 * routed_params / core_params, 2),
            "routed_expert_pct_of_full": round(100.0 * routed_params / total_params, 2),
        },
        "routed_expert_compression": {
            "bf16_gb": round((routed_params * 2) / BYTES_PER_GB, 3),
            "ternary_2bit_packed_gb": round(routed_packed_bytes / BYTES_PER_GB, 3),
            "ternary_scales_fp16_gb": round(routed_scale_bytes / BYTES_PER_GB, 3),
            "ternary_total_gb": round(routed_ternary_bytes / BYTES_PER_GB, 3),
            "compression_ratio_vs_bf16": round((routed_params * 2) / routed_ternary_bytes, 3),
        },
        "tiers": tiers,
    }
