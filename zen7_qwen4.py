"""Zen 7: Recurrent Reasoning + Pass-Specific Expert Routing on Qwen4-35B-A3B (MLX Metal).

Implements:
  1. Open-Channel v4 Pure-Recurrence Adapter matching `Looped-Qwen4-35B-A3B`
     `loop_adapter_mlx.safetensors` tensor-for-tensor (54 tensors for T=3, 35 for T=2):
     - `HCWorkspaceEntry` at Core entry L12 (`s_hat_mode="rms_match"`, `delta_rms_match=True`,
       per-stream grouped RMSNorm `(1 + w)`, `[ns, na]` concat, pre-folded rank-128 projections,
       `gs_tanh` & `gm_tanh` gates).
     - 4 QSA-boundary `HCCrossPassMixer` modules before layers `[15, 19, 23, 27]`
       (`mixer_source="core_exit"`, `delta_rms_match=True`, grouped RMSNorm `(1 + w)`,
       pre-folded rank-128 projections, `one_plus_dkappa_tanh` & `gamma_tanh` gates).
  2. Zen 7 Pass-Specific Expert Routing Bias (`pass_bias`, shape `(T_max - 1, 16, 256)` = 8,192 params):
     - Adds `pass_bias[pass_id - 1, layer_idx - 12]` to MoE router logits before top-8 selection
       on Core layers `L12..27` during recurrent passes `p = 1..T-1`.
  3. Independent per-pass KV, QSA indexer, and GDN caches for Core layers `L12..27` across
     passes `0..T-1`, so autoregressive generation is free of cross-pass cache corruption.
  4. Optional LoopCD contrastive decoding (`loop_cd_mode="logits"` or `"hidden"`).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, SparseMoeBlock, _inject
from mlx_lm.models.qwen4_exp.model import Model as Qwen4ExpForCausalLM

RMS_EPS = 1e-6


def grouped_rms_norm_zero_centered(
    x4: mx.array, weight: mx.array, eps: float = RMS_EPS
) -> mx.array:
    """Per-stream FP32 RMSNorm with `(1.0 + weight)` parameterization matching Open-Channel v4."""
    xf = x4.astype(mx.float32)
    inv_rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf * inv_rms * (1.0 + weight.astype(mx.float32))


def rms_match(src: mx.array, ref: mx.array, eps: float = RMS_EPS) -> mx.array:
    """Match per-stream RMS of `src` to `ref` along the last axis in FP32."""
    src_f = src.astype(mx.float32)
    ref_f = ref.astype(mx.float32)
    src_rms = mx.sqrt(mx.mean(src_f * src_f, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref_f * ref_f, axis=-1, keepdims=True) + eps)
    return src_f * (ref_rms / src_rms)


@dataclass
class Zen7LoopConfig:
    num_passes: int = 3
    max_trained_passes: int = 3
    core_start: int = 12
    core_end: int = 28
    hc_count: int = 4
    hidden_size: int = 2048
    num_experts: int = 256
    top_k: int = 8
    entry_rank: int = 128
    mixer_rank: int = 128
    mixer_layers: tuple[int, ...] = (15, 19, 23, 27)
    mixer_source: str = "core_exit"
    s_hat_mode: str = "rms_match"
    delta_rms_match: bool = True
    loop_cd_omega: float = 0.0
    loop_cd_mode: str = "logits"  # "logits" (Pass T vs Pass 1 logits) | "hidden" (pre-Coda stream)
    loop_cd_ref: str = "first"  # "first" (s_0) | "prev" (s_{T-2})
    loop_cd_rms_mode: str = "per_stream"
    loop_cd_rms_match: bool = True

    def __post_init__(self) -> None:
        self.mixer_layers = tuple(int(x) for x in self.mixer_layers)
        if self.core_start < 0 or self.core_start >= self.core_end:
            raise ValueError(f"Invalid core range: {self.core_start}..{self.core_end}")
        if self.num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {self.num_passes}")

    @property
    def num_core_layers(self) -> int:
        return self.core_end - self.core_start

    @property
    def stream_dim(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def num_extra_passes(self) -> int:
        return max(1, self.max_trained_passes - 1)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mixer_layers"] = list(self.mixer_layers)
        return d

    @classmethod
    def from_adapter_json(cls, meta: dict[str, Any], **overrides: Any) -> "Zen7LoopConfig":
        kw: dict[str, Any] = {
            "num_passes": int(meta.get("num_passes", 3)),
            "max_trained_passes": int(meta.get("max_trained_passes", meta.get("num_passes", 3))),
            "core_start": int(meta.get("core_start", 12)),
            "core_end": int(meta.get("core_end", 28)),
            "hc_count": int(meta.get("hc_count", 4)),
            "hidden_size": int(meta.get("hidden_size", 2048)),
            "mixer_layers": tuple(meta.get("mixer_layers", (15, 19, 23, 27))),
            "mixer_source": str(meta.get("mixer_source", "core_exit")),
            "s_hat_mode": str(meta.get("s_hat_mode", "rms_match")),
            "delta_rms_match": bool(meta.get("delta_rms_match", True)),
            "loop_cd_omega": float(meta.get("loop_cd_omega", 0.0)),
            "loop_cd_ref": str(meta.get("loop_cd_ref", "first")),
            "loop_cd_rms_mode": str(meta.get("loop_cd_rms_mode", "per_stream")),
            "loop_cd_rms_match": bool(meta.get("loop_cd_rms_match", True)),
        }
        if "num_experts" in meta:
            kw["num_experts"] = int(meta["num_experts"])
        if "top_k" in meta:
            kw["top_k"] = int(meta["top_k"])
        if "loop_cd_mode" in meta:
            kw["loop_cd_mode"] = str(meta["loop_cd_mode"])
        kw.update(overrides)
        return cls(**kw)


class HCWorkspaceEntry:
    """Open-Channel v4 4-stream HyperConnection Workspace Entry at Core L12.

    Matches `loop_adapter_mlx.safetensors` keys:
      - `workspace_entry.norm_a.weight` `[4, 2048]` fp32
      - `workspace_entry.norm_s.weight` `[4, 2048]` fp32
      - `workspace_entry.entry_a_t` `[16384, 128]` bf16
      - `workspace_entry.entry_b_t` `[128, 8192]` bf16
      - `pass.{p}.workspace_entry.gs_tanh` `[4, 2048]` fp32
      - `pass.{p}.workspace_entry.gm` `[4, 2048]` fp32
      - `pass.{p}.workspace_entry.gm_tanh` `[4, 2048]` fp32
    """

    def __init__(self, cfg: Zen7LoopConfig):
        self.cfg = cfg
        self.hc = cfg.hc_count
        self.d = cfg.hidden_size
        self.stream_dim = cfg.stream_dim
        self.s_hat_mode = cfg.s_hat_mode
        self.delta_rms_match = cfg.delta_rms_match

        self.norm_a_weight = mx.zeros((self.hc, self.d), dtype=mx.float32)
        self.norm_s_weight = mx.zeros((self.hc, self.d), dtype=mx.float32)
        self.entry_a_t = mx.zeros((2 * self.stream_dim, cfg.entry_rank), dtype=mx.bfloat16)
        self.entry_b_t = mx.zeros((cfg.entry_rank, self.stream_dim), dtype=mx.bfloat16)

        # Indexed by 1-based pass_id (p in 1..T-1)
        self.gs_tanh: dict[int, mx.array] = {}
        self.gm: dict[int, mx.array] = {}
        self.gm_tanh: dict[int, mx.array] = {}
        self.active: bool = False

    def set_zero(self, num_passes: int) -> None:
        self.gs_tanh.clear()
        self.gm.clear()
        self.gm_tanh.clear()
        for p in range(1, num_passes):
            self.gs_tanh[p] = mx.zeros((self.hc, self.d), dtype=mx.float32)
            self.gm[p] = mx.zeros((self.hc, self.d), dtype=mx.float32)
            self.gm_tanh[p] = mx.zeros((self.hc, self.d), dtype=mx.float32)
        self.active = False

    def __call__(self, anchor: mx.array, s_prev: mx.array, pass_id: int) -> mx.array:
        if not self.active:
            return anchor
        # Clamp pass_id to available trained passes for safe extrapolation if T > T_trained
        max_p = max(self.gs_tanh.keys())
        p_key = min(max(1, pass_id), max_p)
        gs = self.gs_tanh[p_key]
        gm = self.gm_tanh[p_key] if self.delta_rms_match else self.gm[p_key]

        orig_dtype = anchor.dtype
        prefix = anchor.shape[:-1]
        af = anchor.reshape(*prefix, self.hc, self.d).astype(mx.float32)
        sf = s_prev.reshape(*prefix, self.hc, self.d).astype(mx.float32)

        na = grouped_rms_norm_zero_centered(af, self.norm_a_weight)
        ns = grouped_rms_norm_zero_centered(sf, self.norm_s_weight)

        if self.s_hat_mode == "mul_ref_rms":
            ref_rms = mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + RMS_EPS)
            s_hat = ns * ref_rms
        else:
            s_hat = rms_match(ns, af)

        # Exact reference concatenation order: [ns, na]
        cat_flat = mx.concatenate(
            [ns.reshape(*prefix, self.stream_dim), na.reshape(*prefix, self.stream_dim)],
            axis=-1,
        )
        proj_dtype = self.entry_a_t.dtype
        delta = ((cat_flat.astype(proj_dtype) @ self.entry_a_t) @ self.entry_b_t).astype(
            mx.float32
        )
        delta = delta.reshape(*prefix, self.hc, self.d)
        if self.delta_rms_match:
            delta = rms_match(delta, af)

        out = af + gs * (s_hat - af) + gm * delta
        return out.reshape(*prefix, self.stream_dim).astype(orig_dtype)


class HCCrossPassMixer:
    """Open-Channel v4 QSA-boundary 4-stream cross-pass mixer at layers `[15, 19, 23, 27]`.

    Matches `loop_adapter_mlx.safetensors` keys for each layer `lid`:
      - `mixer.{lid}.norm.weight` `[4, 2048]` fp32
      - `mixer.{lid}.mix_a_t` `[8192, 128]` bf16
      - `mixer.{lid}.mix_b_t` `[128, 8192]` bf16
      - `pass.{p}.mixer.{lid}.gamma` `[4, 2048]` fp32
      - `pass.{p}.mixer.{lid}.gamma_tanh` `[4, 2048]` fp32
      - `pass.{p}.mixer.{lid}.one_plus_dkappa` `[4, 2048]` fp32
      - `pass.{p}.mixer.{lid}.one_plus_dkappa_tanh` `[4, 2048]` fp32
    """

    def __init__(self, cfg: Zen7LoopConfig, layer_idx: int):
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.hc = cfg.hc_count
        self.d = cfg.hidden_size
        self.stream_dim = cfg.stream_dim
        self.delta_rms_match = cfg.delta_rms_match

        self.norm_weight = mx.zeros((self.hc, self.d), dtype=mx.float32)
        self.mix_a_t = mx.zeros((self.stream_dim, cfg.mixer_rank), dtype=mx.bfloat16)
        self.mix_b_t = mx.zeros((cfg.mixer_rank, self.stream_dim), dtype=mx.bfloat16)

        self.gamma: dict[int, mx.array] = {}
        self.gamma_tanh: dict[int, mx.array] = {}
        self.one_plus_dkappa: dict[int, mx.array] = {}
        self.one_plus_dkappa_tanh: dict[int, mx.array] = {}
        self.active: bool = False

    def set_zero(self, num_passes: int) -> None:
        self.gamma.clear()
        self.gamma_tanh.clear()
        self.one_plus_dkappa.clear()
        self.one_plus_dkappa_tanh.clear()
        for p in range(1, num_passes):
            self.gamma[p] = mx.zeros((self.hc, self.d), dtype=mx.float32)
            self.gamma_tanh[p] = mx.zeros((self.hc, self.d), dtype=mx.float32)
            self.one_plus_dkappa[p] = mx.ones((self.hc, self.d), dtype=mx.float32)
            self.one_plus_dkappa_tanh[p] = mx.ones((self.hc, self.d), dtype=mx.float32)
        self.active = False

    def __call__(self, x: mx.array, m_prev: mx.array, pass_id: int) -> mx.array:
        if not self.active:
            return x
        max_p = max(self.gamma_tanh.keys())
        p_key = min(max(1, pass_id), max_p)
        g = self.gamma_tanh[p_key] if self.delta_rms_match else self.gamma[p_key]
        scale = (
            self.one_plus_dkappa_tanh[p_key]
            if self.delta_rms_match
            else self.one_plus_dkappa[p_key]
        )

        orig_dtype = x.dtype
        prefix = x.shape[:-1]
        m4 = m_prev.reshape(*prefix, self.hc, self.d).astype(mx.float32)
        u_flat = grouped_rms_norm_zero_centered(m4, self.norm_weight).reshape(
            *prefix, self.stream_dim
        )
        proj_dtype = self.mix_a_t.dtype
        delta4 = ((u_flat.astype(proj_dtype) @ self.mix_a_t) @ self.mix_b_t).astype(
            mx.float32
        )
        delta4 = delta4.reshape(*prefix, self.hc, self.d)
        x4 = x.reshape(*prefix, self.hc, self.d).astype(mx.float32)
        if self.delta_rms_match:
            delta4 = rms_match(delta4, x4)

        out4 = scale * x4 + g * delta4
        return out4.reshape(*prefix, self.stream_dim).astype(orig_dtype)


class Zen7PassRouterBias(nn.Module):
    """Zen 7 learnable pass-specific MoE expert routing bias.

    Shape: `(num_extra_passes, num_core_layers, num_experts)` = `(2, 16, 256)` = 8,192 params
    for `T_max = 3`, Core `L12..27`, 256 experts.
    """

    def __init__(
        self,
        num_extra_passes: int = 2,
        num_core_layers: int = 16,
        num_experts: int = 256,
    ):
        super().__init__()
        self.num_extra_passes = int(num_extra_passes)
        self.num_core_layers = int(num_core_layers)
        self.num_experts = int(num_experts)
        self.pass_bias = mx.zeros(
            (self.num_extra_passes, self.num_core_layers, self.num_experts),
            dtype=mx.float32,
        )

    def get_bias(self, pass_id: int, core_layer_offset: int) -> mx.array:
        p_idx = min(max(0, pass_id - 1), self.num_extra_passes - 1)
        return self.pass_bias[p_idx, core_layer_offset]


@dataclass
class Zen7LoopCache:
    """Independent per-pass KV, QSA indexer, and GDN caches for Zen 7 looped generation."""

    prelude: list[Any]
    core: list[list[Any]]  # [T][core_end - core_start]
    coda: list[Any]
    ref_coda: list[Any] | None = None  # Optional separate Coda cache for logit-space LoopCD

    @property
    def offset(self) -> int:
        for c in self.prelude:
            if isinstance(c, CacheList):
                return c[0].offset
        return 0


def _make_layer_cache(layer: DecoderLayer) -> Any:
    if layer.layer_type == "full_attention":
        return CacheList(KVCache(), KVCache())
    return ArraysCache(2 if layer.ple is None else 4)


def _run_sparse_moe(
    mlp: SparseMoeBlock,
    x: mx.array,
    bias: mx.array | None = None,
    return_topk: bool = False,
) -> tuple[mx.array, mx.array | None]:
    """Run Qwen4 `SparseMoeBlock` with optional pass-specific router bias.

    When `bias is None`, this executes the exact same operations as `SparseMoeBlock.__call__`
    for bit-exact parity with Stock Qwen4-35B-A3B.
    """
    logits = mlp.gate(x.astype(mx.float32))
    if bias is not None:
        logits = logits + bias
    idx = mx.argpartition(-logits, mlp.top_k - 1, axis=-1)[..., : mlp.top_k]
    idx = mx.stop_gradient(idx)
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    out = (mlp.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
    out = out + mx.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    return out, (idx if return_topk else None)


def _run_decoder_layer(
    layer: DecoderLayer,
    h: mx.array,
    *,
    mask: mx.array | str | None,
    conv_mask: mx.array | None,
    cache: Any | None,
    ids: mx.array,
    router_bias: mx.array | None = None,
    return_topk: bool = False,
) -> tuple[mx.array, mx.array | None]:
    if layer.ple is not None:
        h = h + layer.ple(h, ids, cache, mask=conv_mask)

    x, inject = layer.attn_hyper_connection(h)
    if layer.layer_type == "linear_attention":
        x = layer.linear_attn(x, conv_mask, cache)
    else:
        x = layer.self_attn(x, mask, cache)
    h = _inject(h, x, inject)

    x, inject = layer.mlp_hyper_connection(h)
    if router_bias is None and not return_topk:
        mlp_out = layer.mlp(x)
        topk = None
    else:
        mlp_out, topk = _run_sparse_moe(
            layer.mlp, x, bias=router_bias, return_topk=return_topk
        )
    return _inject(h, mlp_out, inject), topk


def apply_loop_cd_hidden(
    final_stream: mx.array,
    ref_stream: mx.array,
    omega: float,
    *,
    hc_count: int = 4,
    rms_match_streams: bool = True,
    rms_mode: str = "per_stream",
) -> mx.array:
    """LoopCD-Hidden extrapolation right before Coda `L28`."""
    if float(omega) == 0.0:
        return final_stream
    orig_dtype = final_stream.dtype
    if rms_mode == "global":
        mf = final_stream.astype(mx.float32)
        rf = ref_stream.astype(mx.float32)
        extrap = mf + float(omega) * (mf - rf)
        if rms_match_streams:
            extrap = rms_match(extrap, mf)
        return extrap.astype(orig_dtype)
    hidden = final_stream.shape[-1] // hc_count
    prefix = final_stream.shape[:-1]
    mf = final_stream.reshape(*prefix, hc_count, hidden).astype(mx.float32)
    rf = ref_stream.reshape(*prefix, hc_count, hidden).astype(mx.float32)
    extrap = mf + float(omega) * (mf - rf)
    if rms_match_streams:
        extrap = rms_match(extrap, mf)
    return extrap.reshape(*prefix, hc_count * hidden).astype(orig_dtype)


def compute_topk_jaccard_divergence(
    topk_a: mx.array, topk_b: mx.array, top_k: int = 8
) -> tuple[float, float]:
    """Compute mean top-k Jaccard similarity and % experts changed between two passes.

    `topk_a`, `topk_b`: integer arrays of shape `(..., top_k)`.
    Returns `(mean_jaccard, pct_experts_changed)` where:
      - `overlap = |A ∩ B|` per token (in `0..top_k`)
      - `jaccard = overlap / (2 * top_k - overlap)`
      - `pct_changed = 100.0 * (1.0 - overlap / top_k)` (exact % of top-8 slots replaced!)
    """
    a = topk_a.reshape(-1, top_k)
    b = topk_b.reshape(-1, top_k)
    # Pairwise equality [N, K, K] -> any match along last axis -> overlap per token [N]
    matches = mx.any(a[:, :, None] == b[:, None, :], axis=-1)
    overlap = mx.sum(matches.astype(mx.float32), axis=-1)
    jaccard = mx.mean(overlap / (2.0 * float(top_k) - overlap)).item()
    pct_changed = mx.mean(1.0 - overlap / float(top_k)).item() * 100.0
    return float(jaccard), float(pct_changed)


class Zen7Qwen4Model:
    """Wrapper adding Zen 7 Open-Channel v4 Recurrence + Pass-Specific Expert Routing
    to a frozen `mlx_lm.models.qwen4_exp.Model`.
    """

    def __init__(
        self,
        base_model: Qwen4ExpForCausalLM,
        cfg: Zen7LoopConfig | None = None,
    ):
        self.base = base_model
        self.cfg = cfg or Zen7LoopConfig(
            hc_count=int(base_model.args.text.hc_count),
            hidden_size=int(base_model.args.text.hidden_size),
            num_experts=int(base_model.args.text.num_experts),
            top_k=int(base_model.args.text.num_experts_per_tok),
        )
        self.layers: list[DecoderLayer] = base_model.layers
        self.num_layers = len(self.layers)

        self.workspace_entry = HCWorkspaceEntry(self.cfg)
        self.mixers: dict[int, HCCrossPassMixer] = {
            lid: HCCrossPassMixer(self.cfg, lid) for lid in self.cfg.mixer_layers
        }
        self.router_bias = Zen7PassRouterBias(
            num_extra_passes=self.cfg.num_extra_passes,
            num_core_layers=self.cfg.num_core_layers,
            num_experts=self.cfg.num_experts,
        )
        self.use_pass_bias: bool = False

        # Locate first attention & first linear layer indices within each segment for mask creation
        self._pre_first_attn = next(
            i for i in range(0, self.cfg.core_start) if self.layers[i].layer_type == "full_attention"
        )
        self._pre_first_lin = next(
            i for i in range(0, self.cfg.core_start) if self.layers[i].layer_type == "linear_attention"
        )
        self._core_first_attn = next(
            i - self.cfg.core_start
            for i in range(self.cfg.core_start, self.cfg.core_end)
            if self.layers[i].layer_type == "full_attention"
        )
        self._core_first_lin = next(
            i - self.cfg.core_start
            for i in range(self.cfg.core_start, self.cfg.core_end)
            if self.layers[i].layer_type == "linear_attention"
        )
        self._coda_first_attn = next(
            i - self.cfg.core_end
            for i in range(self.cfg.core_end, self.num_layers)
            if self.layers[i].layer_type == "full_attention"
        )
        self._coda_first_lin = next(
            i - self.cfg.core_end
            for i in range(self.cfg.core_end, self.num_layers)
            if self.layers[i].layer_type == "linear_attention"
        )

    def clear_open_channel_adapter(self) -> None:
        self.workspace_entry.set_zero(self.cfg.max_trained_passes)
        for m in self.mixers.values():
            m.set_zero(self.cfg.max_trained_passes)

    def load_open_channel_adapter(
        self, adapter_dir: str | Path, strict: bool = True
    ) -> dict[str, Any]:
        """Load `loop_adapter_mlx.safetensors` (+ `.json`) with strict key/shape verification."""
        adapter_path = Path(adapter_dir)
        json_path = adapter_path / "loop_adapter_mlx.json"
        weights_path = adapter_path / "loop_adapter_mlx.safetensors"
        if not json_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"Expected loop_adapter_mlx.json and .safetensors in {adapter_path}"
            )

        meta = json.loads(json_path.read_text())
        self.cfg = Zen7LoopConfig.from_adapter_json(
            meta,
            num_experts=int(self.base.args.text.num_experts),
            top_k=int(self.base.args.text.num_experts_per_tok),
            loop_cd_mode=self.cfg.loop_cd_mode,
        )
        self.workspace_entry = HCWorkspaceEntry(self.cfg)
        self.mixers = {
            lid: HCCrossPassMixer(self.cfg, lid) for lid in self.cfg.mixer_layers
        }
        # Resize router_bias if max_trained_passes changed while preserving zeros
        if self.router_bias.num_extra_passes != self.cfg.num_extra_passes:
            self.router_bias = Zen7PassRouterBias(
                num_extra_passes=self.cfg.num_extra_passes,
                num_core_layers=self.cfg.num_core_layers,
                num_experts=self.cfg.num_experts,
            )

        weights: dict[str, mx.array] = mx.load(str(weights_path))
        consumed: set[str] = set()
        missing: list[str] = []

        def _take(key: str, expected_shape: tuple[int, ...] | None = None) -> mx.array | None:
            if key not in weights:
                missing.append(key)
                return None
            t = weights[key]
            if expected_shape is not None and tuple(t.shape) != expected_shape:
                raise ValueError(
                    f"Tensor {key}: expected shape {expected_shape}, got {tuple(t.shape)}"
                )
            consumed.add(key)
            return t

        hc, d, sdim = self.cfg.hc_count, self.cfg.hidden_size, self.cfg.stream_dim
        num_passes = int(meta["num_passes"])

        # Workspace entry shared weights
        t = _take("workspace_entry.norm_a.weight", (hc, d))
        if t is not None:
            self.workspace_entry.norm_a_weight = t
        t = _take("workspace_entry.norm_s.weight", (hc, d))
        if t is not None:
            self.workspace_entry.norm_s_weight = t
        t = _take("workspace_entry.entry_a_t")
        if t is not None:
            assert t.shape[0] == 2 * sdim, f"Unexpected entry_a_t shape {t.shape}"
            self.workspace_entry.entry_a_t = t
            rank = int(t.shape[1])
            self.cfg.entry_rank = rank
        else:
            rank = self.cfg.entry_rank
        t = _take("workspace_entry.entry_b_t", (rank, sdim))
        if t is not None:
            self.workspace_entry.entry_b_t = t

        for p in range(1, num_passes):
            gs_t = _take(f"pass.{p}.workspace_entry.gs_tanh", (hc, d))
            gm_r = _take(f"pass.{p}.workspace_entry.gm", (hc, d))
            gm_t = _take(f"pass.{p}.workspace_entry.gm_tanh", (hc, d))
            if gs_t is not None:
                self.workspace_entry.gs_tanh[p] = gs_t
            if gm_r is not None:
                self.workspace_entry.gm[p] = gm_r
            if gm_t is not None:
                self.workspace_entry.gm_tanh[p] = gm_t
        self.workspace_entry.active = True

        # Cross-pass mixers at QSA boundary layers
        for lid in self.cfg.mixer_layers:
            m = self.mixers[lid]
            t = _take(f"mixer.{lid}.norm.weight", (hc, d))
            if t is not None:
                m.norm_weight = t
            t = _take(f"mixer.{lid}.mix_a_t")
            if t is not None:
                assert t.shape[0] == sdim, f"Unexpected mix_a_t shape {t.shape}"
                m.mix_a_t = t
                mrank = int(t.shape[1])
                self.cfg.mixer_rank = mrank
            else:
                mrank = self.cfg.mixer_rank
            t = _take(f"mixer.{lid}.mix_b_t", (mrank, sdim))
            if t is not None:
                m.mix_b_t = t
            for p in range(1, num_passes):
                g_r = _take(f"pass.{p}.mixer.{lid}.gamma", (hc, d))
                g_t = _take(f"pass.{p}.mixer.{lid}.gamma_tanh", (hc, d))
                k_r = _take(f"pass.{p}.mixer.{lid}.one_plus_dkappa", (hc, d))
                k_t = _take(f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh", (hc, d))
                if g_r is not None:
                    m.gamma[p] = g_r
                if g_t is not None:
                    m.gamma_tanh[p] = g_t
                if k_r is not None:
                    m.one_plus_dkappa[p] = k_r
                if k_t is not None:
                    m.one_plus_dkappa_tanh[p] = k_t
            m.active = True

        unused = sorted(set(weights.keys()) - consumed)
        if strict and (missing or unused):
            raise ValueError(
                f"Strict adapter load failed: missing={missing}, unused={unused}"
            )
        return {
            "loaded_tensors": len(consumed),
            "total_tensors": len(weights),
            "missing": missing,
            "unused": unused,
            "meta": meta,
        }

    def load_pass_bias(self, path: str | Path) -> mx.array:
        w = mx.load(str(path))
        if "pass_bias" not in w:
            raise KeyError(f"Expected tensor 'pass_bias' in {path}, got {list(w.keys())}")
        pb = w["pass_bias"].astype(mx.float32)
        expected = (
            self.cfg.num_extra_passes,
            self.cfg.num_core_layers,
            self.cfg.num_experts,
        )
        if tuple(pb.shape) != expected:
            raise ValueError(f"pass_bias shape mismatch: expected {expected}, got {tuple(pb.shape)}")
        self.router_bias.pass_bias = pb
        self.use_pass_bias = True
        return pb

    def save_pass_bias(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(
            str(out_path),
            {"pass_bias": self.router_bias.pass_bias.astype(mx.float32)},
        )

    def set_pass_bias_enabled(self, enabled: bool) -> None:
        self.use_pass_bias = bool(enabled)

    def set_recurrent_trainable_mode(self, differentiable: bool) -> None:
        """Toggle `train()` on Core/Coda layers so GDN uses differentiable pure-MLX
        updates during `nn.value_and_grad`, and fast Metal kernels during inference."""
        for lid in range(self.cfg.core_start, self.num_layers):
            self.layers[lid].train(differentiable)

    def make_cache(
        self,
        num_passes: int | None = None,
        need_ref_coda: bool = False,
    ) -> Zen7LoopCache:
        T = int(num_passes if num_passes is not None else self.cfg.num_passes)
        prelude = [_make_layer_cache(self.layers[i]) for i in range(0, self.cfg.core_start)]
        core = [
            [_make_layer_cache(self.layers[i]) for i in range(self.cfg.core_start, self.cfg.core_end)]
            for _ in range(T)
        ]
        coda = [_make_layer_cache(self.layers[i]) for i in range(self.cfg.core_end, self.num_layers)]
        ref_coda = (
            [_make_layer_cache(self.layers[i]) for i in range(self.cfg.core_end, self.num_layers)]
            if need_ref_coda
            else None
        )
        return Zen7LoopCache(prelude=prelude, core=core, coda=coda, ref_coda=ref_coda)

    def _segment_masks(
        self,
        h_ref: mx.array,
        seg_caches: list[Any] | None,
        first_attn_rel: int,
        first_lin_rel: int,
    ) -> tuple[mx.array | str | None, mx.array | None]:
        if seg_caches is None:
            attn_c = None
            lin_c = None
        else:
            attn_c = seg_caches[first_attn_rel][0]
            lin_c = seg_caches[first_lin_rel]
        mask = create_attention_mask(h_ref, cache=attn_c)
        conv_mask = create_ssm_mask(h_ref, cache=lin_c)
        return mask, conv_mask

    def _project_logits(self, h_coda_out: mx.array) -> mx.array:
        out = self.base.model.hyper_connection_mixer(h_coda_out)
        if self.base.args.text.tie_word_embeddings:
            return self.base.model.embed_tokens.as_linear(out)
        return self.base.lm_head(out)

    def run_prelude(
        self,
        ids: mx.array,
        prelude_cache: list[Any] | None = None,
    ) -> mx.array:
        h_emb = self.base.model.embed_tokens(ids)
        mask, conv_mask = self._segment_masks(
            h_emb, prelude_cache, self._pre_first_attn, self._pre_first_lin
        )
        h = mx.tile(h_emb, (1, 1, self.cfg.hc_count))
        for i in range(0, self.cfg.core_start):
            c = prelude_cache[i] if prelude_cache is not None else None
            h, _ = _run_decoder_layer(
                self.layers[i], h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids
            )
        return h

    def run_core_pass(
        self,
        h_in: mx.array,
        ids: mx.array,
        *,
        pass_id: int,
        s_prev: mx.array | None = None,
        core_cache: list[Any] | None = None,
        pass_bias: mx.array | None = None,
        track_experts: bool = False,
        checkpoint_layers: bool = False,
    ) -> tuple[mx.array, list[mx.array] | None]:
        mask, conv_mask = self._segment_masks(
            h_in, core_cache, self._core_first_attn, self._core_first_lin
        )
        h = h_in
        topk_list: list[mx.array] | None = [] if track_experts else None
        for rel_i, lid in enumerate(range(self.cfg.core_start, self.cfg.core_end)):
            if pass_id >= 1 and lid in self.mixers and s_prev is not None:
                h = self.mixers[lid](h, s_prev, pass_id)
            bias_vec = None
            if pass_id >= 1 and pass_bias is not None:
                p_idx = min(max(0, pass_id - 1), pass_bias.shape[0] - 1)
                bias_vec = pass_bias[p_idx, rel_i]
            c = core_cache[rel_i] if core_cache is not None else None
            if checkpoint_layers and bias_vec is not None and core_cache is None and not track_experts:
                layer = self.layers[lid]
                def _step(h_arg: mx.array, b_arg: mx.array, _layer=layer):
                    out_h, _ = _run_decoder_layer(
                        _layer,
                        h_arg,
                        mask=mask,
                        conv_mask=conv_mask,
                        cache=None,
                        ids=ids,
                        router_bias=b_arg,
                        return_topk=False,
                    )
                    return out_h
                h = mx.checkpoint(_step)(h, bias_vec)
            else:
                h, topk = _run_decoder_layer(
                    self.layers[lid],
                    h,
                    mask=mask,
                    conv_mask=conv_mask,
                    cache=c,
                    ids=ids,
                    router_bias=bias_vec,
                    return_topk=track_experts,
                )
                if topk_list is not None and topk is not None:
                    topk_list.append(topk)
        return h, topk_list

    def run_coda(
        self,
        h_in: mx.array,
        ids: mx.array,
        coda_cache: list[Any] | None = None,
        checkpoint_layers: bool = False,
    ) -> mx.array:
        mask, conv_mask = self._segment_masks(
            h_in, coda_cache, self._coda_first_attn, self._coda_first_lin
        )
        h = h_in
        for rel_i, lid in enumerate(range(self.cfg.core_end, self.num_layers)):
            c = coda_cache[rel_i] if coda_cache is not None else None
            if checkpoint_layers and coda_cache is None:
                layer = self.layers[lid]
                def _step(h_arg: mx.array, _layer=layer):
                    out_h, _ = _run_decoder_layer(
                        _layer,
                        h_arg,
                        mask=mask,
                        conv_mask=conv_mask,
                        cache=None,
                        ids=ids,
                    )
                    return out_h
                h = mx.checkpoint(_step)(h)
            else:
                h, _ = _run_decoder_layer(
                    self.layers[lid],
                    h,
                    mask=mask,
                    conv_mask=conv_mask,
                    cache=c,
                    ids=ids,
                )
        return h

    def forward_extra_passes_from_anchor(
        self,
        anchor: mx.array,
        s_0: mx.array,
        ids: mx.array,
        pass_bias: mx.array | None,
        *,
        num_passes: int = 3,
        checkpoint_layers: bool = True,
        return_all_pass_states: bool = False,
    ) -> mx.array | list[mx.array]:
        """Differentiable Core passes `1..T-1` + Coda from frozen precomputed `(anchor, s_0)`.

        Used for fast Metal GPU training of `pass_bias` without recomputing Prelude or Pass 0.
        """
        s_prev = s_0
        states: list[mx.array] = [s_0]
        for p in range(1, num_passes):
            x_p = self.workspace_entry(anchor, s_prev, pass_id=p)
            s_p, _ = self.run_core_pass(
                x_p,
                ids,
                pass_id=p,
                s_prev=s_prev,
                core_cache=None,
                pass_bias=pass_bias,
                track_experts=False,
                checkpoint_layers=checkpoint_layers,
            )
            states.append(s_p)
            s_prev = s_p
        if return_all_pass_states:
            return states
        h_coda = self.run_coda(s_prev, ids, coda_cache=None, checkpoint_layers=checkpoint_layers)
        return self.base.model.hyper_connection_mixer(h_coda)

    def __call__(
        self,
        ids: mx.array,
        cache: Zen7LoopCache | None = None,
        *,
        num_passes: int | None = None,
        loop_cd_omega: float | None = None,
        loop_cd_mode: str | None = None,
        use_pass_bias: bool | None = None,
        track_experts: bool = False,
        return_details: bool = False,
    ) -> mx.array | tuple[mx.array, dict[str, Any]]:
        T = int(num_passes if num_passes is not None else self.cfg.num_passes)
        omega = float(self.cfg.loop_cd_omega if loop_cd_omega is None else loop_cd_omega)
        cd_mode = str(self.cfg.loop_cd_mode if loop_cd_mode is None else loop_cd_mode)
        pb_on = self.use_pass_bias if use_pass_bias is None else bool(use_pass_bias)
        pb = self.router_bias.pass_bias if pb_on else None

        pre_cache = cache.prelude if cache is not None else None
        anchor = self.run_prelude(ids, prelude_cache=pre_cache)

        # Pass 0 (frozen stock pass, zero bias, zero recurrence)
        c0 = cache.core[0] if cache is not None else None
        s_0, topk_0 = self.run_core_pass(
            anchor,
            ids,
            pass_id=0,
            s_prev=None,
            core_cache=c0,
            pass_bias=None,
            track_experts=track_experts,
        )

        pass_states = [s_0]
        pass_topks: list[list[mx.array]] = [topk_0] if (track_experts and topk_0 is not None) else []

        s_prev = s_0
        for p in range(1, T):
            x_p = self.workspace_entry(anchor, s_prev, pass_id=p)
            cp = cache.core[p] if cache is not None else None
            s_p, topk_p = self.run_core_pass(
                x_p,
                ids,
                pass_id=p,
                s_prev=s_prev,
                core_cache=cp,
                pass_bias=pb,
                track_experts=track_experts,
            )
            pass_states.append(s_p)
            if track_experts and topk_p is not None:
                pass_topks.append(topk_p)
            s_prev = s_p

        s_final = s_prev
        coda_cache = cache.coda if cache is not None else None

        if T > 1 and omega != 0.0 and cd_mode == "hidden":
            s_ref = s_0 if self.cfg.loop_cd_ref == "first" else pass_states[-2]
            s_final = apply_loop_cd_hidden(
                s_final,
                s_ref,
                omega,
                hc_count=self.cfg.hc_count,
                rms_match_streams=self.cfg.loop_cd_rms_match,
                rms_mode=self.cfg.loop_cd_rms_mode,
            )
            h_coda = self.run_coda(s_final, ids, coda_cache=coda_cache)
            logits = self._project_logits(h_coda)
        elif T > 1 and omega != 0.0 and cd_mode == "logits":
            h_coda_T = self.run_coda(s_final, ids, coda_cache=coda_cache)
            logits_T = self._project_logits(h_coda_T).astype(mx.float32)
            s_ref = s_0 if self.cfg.loop_cd_ref == "first" else pass_states[-2]
            ref_coda_cache = cache.ref_coda if cache is not None else None
            h_coda_ref = self.run_coda(s_ref, ids, coda_cache=ref_coda_cache)
            logits_ref = self._project_logits(h_coda_ref).astype(mx.float32)
            logits = (logits_T + omega * (logits_T - logits_ref)).astype(h_coda_T.dtype)
        else:
            h_coda = self.run_coda(s_final, ids, coda_cache=coda_cache)
            logits = self._project_logits(h_coda)

        if not return_details:
            return logits
        details: dict[str, Any] = {
            "anchor": anchor,
            "pass_states": pass_states,
            "pass_topks": pass_topks,
        }
        return logits, details

    def generate_greedy(
        self,
        prompt_ids: list[int],
        *,
        eos_token_ids: set[int],
        max_new_tokens: int = 1024,
        num_passes: int | None = None,
        loop_cd_omega: float = 0.0,
        loop_cd_mode: str = "logits",
        use_pass_bias: bool | None = None,
    ) -> dict[str, Any]:
        """Deterministic (`temperature=0.0`) autoregressive generation with per-pass KV/GDN cache."""
        T = int(num_passes if num_passes is not None else self.cfg.num_passes)
        need_ref_coda = T > 1 and float(loop_cd_omega) != 0.0 and loop_cd_mode == "logits"
        cache = self.make_cache(num_passes=T, need_ref_coda=need_ref_coda)

        t_start = time.perf_counter()
        prompt_arr = mx.array([prompt_ids], dtype=mx.int32)
        logits = self(
            prompt_arr,
            cache=cache,
            num_passes=T,
            loop_cd_omega=loop_cd_omega,
            loop_cd_mode=loop_cd_mode,
            use_pass_bias=use_pass_bias,
        )
        next_tok = mx.argmax(logits[0, -1], axis=-1)
        mx.eval(next_tok)
        t_prefill = time.perf_counter()

        generated: list[int] = [int(next_tok.item())]
        stop_reason = "length"
        if generated[-1] in eos_token_ids:
            stop_reason = "eos"
            generated.pop()
        else:
            for _ in range(max_new_tokens - 1):
                step_arr = mx.array([[generated[-1]]], dtype=mx.int32)
                logits = self(
                    step_arr,
                    cache=cache,
                    num_passes=T,
                    loop_cd_omega=loop_cd_omega,
                    loop_cd_mode=loop_cd_mode,
                    use_pass_bias=use_pass_bias,
                )
                next_tok = mx.argmax(logits[0, -1], axis=-1)
                mx.eval(next_tok)
                tok_id = int(next_tok.item())
                if tok_id in eos_token_ids:
                    stop_reason = "eos"
                    break
                generated.append(tok_id)

        t_end = time.perf_counter()
        decode_sec = max(t_end - t_prefill, 1e-9)
        prefill_sec = max(t_prefill - t_start, 1e-9)
        decode_tokens = max(0, len(generated) - 1)
        decode_tps = (decode_tokens / decode_sec) if decode_tokens > 0 else 0.0
        total_tps = len(generated) / max(t_end - t_start, 1e-9)

        return {
            "token_ids": generated,
            "num_tokens": len(generated),
            "stop_reason": stop_reason,
            "prefill_sec": prefill_sec,
            "decode_sec": decode_sec,
            "prefill_tps": len(prompt_ids) / prefill_sec,
            "decode_tps": decode_tps,
            "total_tps": total_tps,
        }
