"""Zen Loop Adaptive Early Exit + Per-Pass Delta KV-Cache Compression.

Implements two complementary efficiency mechanisms for Zen 7 recurrent
reasoning on Qwen4-35B-A3B (Prelude L0..11, Core L12..27 looped T in {1, 2, 3},
Coda L28..39):

  1. ``AdaptiveHaltingHead`` & ``AdaptiveRecurrenceController``:
     Lightweight learned halting gate
       p_exit(h^(p)) = sigmoid(w^T RMSNorm(h^(p)) + b)
     over the 4-stream HyperConnection state (or pooled hidden vector), with
     optional logit entropy/margin confidence fallback. Enables per-token or
     per-query variable depth T(x) in {1, 2, 3} with exact mean-depth, compute
     reduction, and TTCA tracking.

  2. ``PerPassKvCacheCompressor``:
     Retains Pass 1 KV cache at full precision (BF16/FP16) and compresses
     recurrent Pass 2..T residual KV deltas (k_p - k_1, v_p - v_1) using
     per-channel INT8 or packed Q4 quantization, reporting exact reconstruction
     cosine similarity, max abs error, and memory compression ratio vs storing
     T full BF16 KV caches.

NOTE ON MEASUREMENT SCOPE:
  All metrics emitted here are exact module-level / tensor-level measurements.
  Combined adaptive-exit + recurrent models remain tagged
  ``status = "experimental_proposal"`` until full-model paired factorial gates
  pass in ``evidence_gate.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import numpy as np

RMS_EPS = 1e-6
STATUS_EXPERIMENTAL_PROPOSAL = "experimental_proposal"


def rms_norm_np(x: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    """FP32 RMSNorm along the last axis."""
    xf = np.asarray(x, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
    return xf * inv_rms


def _sigmoid(z: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float32)
    # Numerically stable sigmoid without overflow warnings
    pos = arr >= 0.0
    out = np.empty_like(arr, dtype=np.float32)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_neg = np.exp(arr[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def logit_confidence_metrics(logits: np.ndarray) -> dict[str, float]:
    """Compute softmax entropy (nats) and top-1 vs top-2 probability margin."""
    lf = np.asarray(logits, dtype=np.float64).ravel()
    if lf.size < 2:
        return {"entropy": 0.0, "top1_prob": 1.0, "margin": 1.0}
    shifted = lf - np.max(lf)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l)
    entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    top2 = np.partition(probs, -2)[-2:]
    top1_prob = float(top2[-1])
    margin = float(top2[-1] - top2[-2])
    return {"entropy": entropy, "top1_prob": top1_prob, "margin": margin}


class AdaptiveHaltingHead:
    """Lightweight learned halting gate: ``p_exit(h^(p)) = sigmoid(w^T RMSNorm(h^(p)) + b)``.

    Accepts either:
      - 4-stream HyperConnection state ``(..., hc_count, hidden_size)`` (flattened
        across streams to ``hc_count * hidden_size`` or pooled when ``pool_streams=True``), or
      - Pooled hidden vector ``(..., hidden_size)``.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        hc_count: int = 4,
        pool_streams: bool = True,
        weight: np.ndarray | None = None,
        bias: float = 0.0,
        tau_exit: float = 0.75,
        confidence_min_margin: float = 0.55,
        confidence_max_entropy: float = 0.50,
        decision_mode: Literal[
            "gate_only", "gate_or_confidence", "gate_and_confidence"
        ] = "gate_or_confidence",
        seed: int = 42,
    ) -> None:
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be > 0, got {hidden_size}")
        if hc_count <= 0:
            raise ValueError(f"hc_count must be > 0, got {hc_count}")
        if not (0.0 < tau_exit <= 1.0):
            raise ValueError(f"tau_exit must be in (0, 1], got {tau_exit}")

        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.pool_streams = bool(pool_streams)
        self.input_dim = self.hidden_size if self.pool_streams else self.hc_count * self.hidden_size
        self.tau_exit = float(tau_exit)
        self.confidence_min_margin = float(confidence_min_margin)
        self.confidence_max_entropy = float(confidence_max_entropy)
        self.decision_mode = decision_mode

        if weight is not None:
            w = np.asarray(weight, dtype=np.float32).ravel()
            if w.shape != (self.input_dim,):
                raise ValueError(f"weight shape {w.shape} != expected ({self.input_dim},)")
            self.weight = w.copy()
        else:
            rng = np.random.default_rng(seed)
            self.weight = (
                rng.standard_normal(self.input_dim).astype(np.float32)
                / math.sqrt(float(self.input_dim))
            )
        self.bias = np.float32(bias)

    def _prepare_state(self, h: np.ndarray) -> np.ndarray:
        arr = np.asarray(h, dtype=np.float32)
        if arr.ndim >= 2 and arr.shape[-2:] == (self.hc_count, self.hidden_size):
            if self.pool_streams:
                return np.mean(arr, axis=-2)
            return arr.reshape(*arr.shape[:-2], self.hc_count * self.hidden_size)
        if arr.shape[-1] == self.input_dim:
            return arr
        if (
            not self.pool_streams
            and arr.shape[-1] == self.hidden_size
            and self.hc_count == 1
        ):
            return arr
        raise ValueError(
            f"unexpected hidden state shape {arr.shape} for input_dim={self.input_dim} "
            f"(hc_count={self.hc_count}, hidden_size={self.hidden_size}, pool_streams={self.pool_streams})"
        )

    def exit_probability(self, h: np.ndarray) -> np.ndarray:
        """Compute ``p_exit = sigmoid(w^T RMSNorm(h) + b)``."""
        feat = self._prepare_state(h)
        normed = rms_norm_np(feat)
        logit = np.tensordot(normed, self.weight, axes=([-1], [0])) + self.bias
        return _sigmoid(logit)

    def should_exit(
        self,
        h: np.ndarray,
        pass_id: int,
        max_passes: int = 3,
        logits: np.ndarray | None = None,
        tau_exit: float | None = None,
    ) -> dict[str, Any]:
        """Decide whether to halt after ``pass_id`` (1-based: 1, 2, ..., max_passes)."""
        if pass_id < 1:
            raise ValueError(f"pass_id must be >= 1, got {pass_id}")

        thresh = self.tau_exit if tau_exit is None else float(tau_exit)
        p_exit = float(np.mean(self.exit_probability(h)))
        gate_fired = p_exit >= thresh

        conf_metrics: dict[str, float] | None = None
        conf_fired = False
        if logits is not None:
            conf_metrics = logit_confidence_metrics(logits)
            conf_fired = (
                conf_metrics["margin"] >= self.confidence_min_margin
                and conf_metrics["entropy"] <= self.confidence_max_entropy
            )

        if pass_id >= max_passes:
            halt = True
            reason = "max_passes_reached"
        elif self.decision_mode == "gate_only" or logits is None:
            halt = gate_fired
            reason = "halting_gate" if halt else "continue"
        elif self.decision_mode == "gate_and_confidence":
            halt = gate_fired and conf_fired
            reason = "gate_and_confidence" if halt else "continue"
        else:  # gate_or_confidence
            halt = gate_fired or conf_fired
            if gate_fired:
                reason = "halting_gate"
            elif conf_fired:
                reason = "confidence_fallback"
            else:
                reason = "continue"

        return {
            "pass_id": int(pass_id),
            "halt": bool(halt),
            "p_exit": p_exit,
            "tau_exit": thresh,
            "gate_fired": bool(gate_fired),
            "confidence_fired": bool(conf_fired),
            "confidence": conf_metrics,
            "reason": reason,
        }


@dataclass
class AdaptiveRunTrace:
    """Per-token / per-query execution trace from ``AdaptiveRecurrenceController``."""

    exit_pass: int
    max_passes: int
    final_state: np.ndarray
    final_logits: np.ndarray | None
    pass_decisions: list[dict[str, Any]] = field(default_factory=list)


class AdaptiveRecurrenceController:
    """Runs variable recurrent depth ``T(x) in {1, 2, 3}`` and tracks compute & TTCA savings.

    For Qwen4-35B-A3B Zen 7 (12 Prelude + 16 Core + 12 Coda = 40 layers):
      - Fixed ``T=3`` executes ``12 + 3*16 + 12 = 72`` layer-passes.
      - Depth ``T(x)`` executes ``12 + T(x)*16 + 12 = 24 + 16*T(x)`` layer-passes.
    """

    def __init__(
        self,
        halting_head: AdaptiveHaltingHead,
        max_passes: int = 3,
        prelude_layers: int = 12,
        core_layers: int = 16,
        coda_layers: int = 12,
    ) -> None:
        if max_passes < 1:
            raise ValueError(f"max_passes must be >= 1, got {max_passes}")
        self.halting_head = halting_head
        self.max_passes = int(max_passes)
        self.prelude_layers = int(prelude_layers)
        self.core_layers = int(core_layers)
        self.coda_layers = int(coda_layers)
        self._depths: list[int] = []
        self._reasons: list[str] = []

    def reset_stats(self) -> None:
        self._depths.clear()
        self._reasons.clear()

    def run_item(
        self,
        initial_state: np.ndarray,
        core_pass_fn: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray | None]],
        tau_exit: float | None = None,
    ) -> AdaptiveRunTrace:
        """Execute up to ``max_passes`` recurrent core passes for one token/query."""
        state = np.asarray(initial_state, dtype=np.float32)
        final_logits: np.ndarray | None = None
        decisions: list[dict[str, Any]] = []
        exit_pass = self.max_passes

        for p in range(1, self.max_passes + 1):
            state, logits = core_pass_fn(state, p)
            final_logits = logits
            dec = self.halting_head.should_exit(
                state,
                pass_id=p,
                max_passes=self.max_passes,
                logits=logits,
                tau_exit=tau_exit,
            )
            decisions.append(dec)
            if dec["halt"]:
                exit_pass = p
                self._depths.append(exit_pass)
                self._reasons.append(dec["reason"])
                break

        return AdaptiveRunTrace(
            exit_pass=exit_pass,
            max_passes=self.max_passes,
            final_state=state,
            final_logits=final_logits,
            pass_decisions=decisions,
        )

    def run_batch(
        self,
        initial_states: Sequence[np.ndarray],
        core_pass_fn: Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray | None]],
        tau_exit: float | None = None,
    ) -> list[AdaptiveRunTrace]:
        """Run adaptive recurrence across a sequence of tokens/queries."""
        return [
            self.run_item(st, core_pass_fn=core_pass_fn, tau_exit=tau_exit)
            for st in initial_states
        ]

    def summary(
        self,
        base_pass1_latency_s: float = 1.0,
        per_extra_pass_latency_s: float = 0.40,
        accuracy: float | None = None,
    ) -> dict[str, Any]:
        """Return exact mean depth, compute reduction vs fixed T=max_passes, and TTCA estimate."""
        if not self._depths:
            raise ValueError("no items recorded yet; run run_item or run_batch first")

        n = len(self._depths)
        mean_depth = float(sum(self._depths) / n)
        hist = {p: self._depths.count(p) for p in range(1, self.max_passes + 1)}

        core_compute_reduction = 1.0 - (mean_depth / float(self.max_passes))

        fixed_total_layers = self.prelude_layers + self.max_passes * self.core_layers + self.coda_layers
        adaptive_mean_layers = self.prelude_layers + mean_depth * self.core_layers + self.coda_layers
        total_layer_compute_reduction = 1.0 - (adaptive_mean_layers / float(fixed_total_layers))

        mean_latency_s = base_pass1_latency_s + max(0.0, mean_depth - 1.0) * per_extra_pass_latency_s
        fixed_latency_s = base_pass1_latency_s + (self.max_passes - 1) * per_extra_pass_latency_s
        ttca_s = (
            mean_latency_s / max(float(accuracy), 1e-6) if accuracy is not None else None
        )
        fixed_ttca_s = (
            fixed_latency_s / max(float(accuracy), 1e-6) if accuracy is not None else None
        )

        return {
            "status": STATUS_EXPERIMENTAL_PROPOSAL,
            "measurement_scope": "controller_execution_trace",
            "num_items": n,
            "max_passes": self.max_passes,
            "mean_depth": round(mean_depth, 4),
            "depth_histogram": hist,
            "core_compute_reduction_frac": round(core_compute_reduction, 4),
            "total_layer_compute_reduction_frac": round(total_layer_compute_reduction, 4),
            "mean_latency_s": round(mean_latency_s, 4),
            "fixed_max_pass_latency_s": round(fixed_latency_s, 4),
            "estimated_ttca_s": round(ttca_s, 4) if ttca_s is not None else None,
            "fixed_max_pass_ttca_s": round(fixed_ttca_s, 4) if fixed_ttca_s is not None else None,
        }


def _pack_signed_int4(q: np.ndarray) -> bytes:
    """Pack int8 values in [-7, +7] at 2 values per byte (offset-binary +8 -> 1..15)."""
    flat = np.asarray(q, dtype=np.int8).ravel()
    if flat.size == 0:
        return b""
    if np.any((flat < -7) | (flat > 7)):
        raise ValueError("Q4 delta values must be in [-7, +7]")
    nibbles = (flat + np.int8(8)).astype(np.uint8)
    if nibbles.size % 2 != 0:
        nibbles = np.concatenate([nibbles, np.array([8], dtype=np.uint8)])
    pairs = nibbles.reshape(-1, 2)
    packed = (pairs[:, 0] | (pairs[:, 1] << np.uint8(4))).astype(np.uint8)
    return packed.tobytes()


def _unpack_signed_int4(data: bytes, shape: tuple[int, ...]) -> np.ndarray:
    numel = int(math.prod(shape)) if shape else 1
    if numel == 0:
        return np.empty(shape, dtype=np.int8)
    expected = (numel + 1) // 2
    if len(data) != expected:
        raise ValueError(f"expected {expected} packed Q4 bytes for shape={shape}, got {len(data)}")
    packed = np.frombuffer(data, dtype=np.uint8)
    lo = packed & np.uint8(0x0F)
    hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
    nibbles = np.stack([lo, hi], axis=-1).ravel()[:numel]
    return (nibbles.astype(np.int8) - np.int8(8)).reshape(shape)


class PerPassKvCacheCompressor:
    """Keep Pass 1 KV at full BF16/FP16 precision; compress Pass 2..T residual KV deltas.

    For recurrent core layers (Qwen4-35B-A3B QSA layers L15, L19, L23, L27),
    Pass 2 and Pass 3 key/value tensors stay strongly correlated with Pass 1.
    Compressing ``dk_p = k_p - k_1`` and ``dv_p = v_p - v_1`` with per-channel
    INT8 (``[-127, +127]``) or packed Q4 (``[-7, +7]``) preserves high
    reconstruction cosine similarity while dramatically shrinking multi-pass
    KV memory.
    """

    def __init__(
        self,
        delta_bits: Literal["int8", "q4"] = "int8",
        eps: float = 1e-8,
    ) -> None:
        if delta_bits not in ("int8", "q4"):
            raise ValueError(f"delta_bits must be 'int8' or 'q4', got {delta_bits!r}")
        self.delta_bits = delta_bits
        self.eps = float(eps)

    def _quantize_delta_per_channel(self, delta: np.ndarray) -> dict[str, Any]:
        """Symmetric per-channel quantization along the last dimension (head_dim)."""
        df = np.asarray(delta, dtype=np.float32)
        if df.ndim < 2:
            raise ValueError(f"KV tensor must have ndim >= 2 (..., seq, head_dim), got {df.shape}")
        qmax = 127.0 if self.delta_bits == "int8" else 7.0
        # Per-channel scale over token/batch axes, retaining last axis (channel/head_dim)
        # and head axis if present: reduce over sequence axis (-2) so every head & channel
        # gets its own FP16 scale!
        reduce_axis = -2
        absmax = np.max(np.abs(df), axis=reduce_axis, keepdims=True)
        scale_f16 = (absmax / np.float32(qmax)).astype(np.float16)
        safe_scale = np.maximum(scale_f16.astype(np.float32), np.float32(self.eps))

        q = np.clip(np.round(df / safe_scale), -qmax, qmax).astype(np.int8)
        if self.delta_bits == "int8":
            payload: bytes | np.ndarray = q.tobytes()
            payload_bytes = q.nbytes
        else:
            payload = _pack_signed_int4(q)
            payload_bytes = len(payload)

        return {
            "bits": self.delta_bits,
            "shape": tuple(df.shape),
            "scale_f16": scale_f16,
            "payload": payload,
            "total_bytes": int(payload_bytes + scale_f16.nbytes),
        }

    def _dequantize_delta_per_channel(self, record: dict[str, Any]) -> np.ndarray:
        shape = tuple(record["shape"])
        scale = np.asarray(record["scale_f16"], dtype=np.float32)
        if record["bits"] == "int8":
            q = np.frombuffer(record["payload"], dtype=np.int8).reshape(shape)
        else:
            q = _unpack_signed_int4(record["payload"], shape)
        return q.astype(np.float32) * scale

    def compress_passes(
        self,
        k_passes: Sequence[np.ndarray],
        v_passes: Sequence[np.ndarray],
    ) -> dict[str, Any]:
        """Store Pass 1 K/V at FP16 (2 bytes/el) and compress Pass 2..T deltas."""
        if len(k_passes) != len(v_passes) or len(k_passes) == 0:
            raise ValueError("k_passes and v_passes must be non-empty sequences of equal length")

        k1_f16 = np.asarray(k_passes[0], dtype=np.float16)
        v1_f16 = np.asarray(v_passes[0], dtype=np.float16)
        k1_f32 = k1_f16.astype(np.float32)
        v1_f32 = v1_f16.astype(np.float32)

        delta_records: list[dict[str, Any]] = []
        compressed_bytes = int(k1_f16.nbytes + v1_f16.nbytes)

        for p in range(1, len(k_passes)):
            kp = np.asarray(k_passes[p], dtype=np.float32)
            vp = np.asarray(v_passes[p], dtype=np.float32)
            if kp.shape != k1_f32.shape or vp.shape != v1_f32.shape:
                raise ValueError(
                    f"pass {p + 1} KV shape mismatch: got ({kp.shape}, {vp.shape}) "
                    f"vs pass 1 ({k1_f32.shape}, {v1_f32.shape})"
                )
            dk_rec = self._quantize_delta_per_channel(kp - k1_f32)
            dv_rec = self._quantize_delta_per_channel(vp - v1_f32)
            compressed_bytes += dk_rec["total_bytes"] + dv_rec["total_bytes"]
            delta_records.append({"pass_id": p + 1, "dk": dk_rec, "dv": dv_rec})

        raw_bf16_bytes = int(len(k_passes) * (k1_f16.nbytes + v1_f16.nbytes))
        return {
            "num_passes": len(k_passes),
            "delta_bits": self.delta_bits,
            "k1_f16": k1_f16,
            "v1_f16": v1_f16,
            "deltas": delta_records,
            "raw_bf16_bytes": raw_bf16_bytes,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": raw_bf16_bytes / max(1, compressed_bytes),
        }

    def decompress_passes(
        self,
        compressed: dict[str, Any],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Reconstruct FP32 K/V tensors for all passes ``1..T``."""
        k1 = np.asarray(compressed["k1_f16"], dtype=np.float32)
        v1 = np.asarray(compressed["v1_f16"], dtype=np.float32)
        k_out = [k1]
        v_out = [v1]
        for rec in compressed["deltas"]:
            dk = self._dequantize_delta_per_channel(rec["dk"])
            dv = self._dequantize_delta_per_channel(rec["dv"])
            k_out.append(k1 + dk)
            v_out.append(v1 + dv)
        return k_out, v_out

    def compress_and_verify(
        self,
        k_passes: Sequence[np.ndarray],
        v_passes: Sequence[np.ndarray],
    ) -> dict[str, Any]:
        """Compress multi-pass KV cache and report exact reconstruction fidelity & savings."""
        compressed = self.compress_passes(k_passes, v_passes)
        k_hat, v_hat = self.decompress_passes(compressed)

        def _cos(a: np.ndarray, b: np.ndarray) -> float:
            af = a.ravel().astype(np.float64)
            bf = b.ravel().astype(np.float64)
            denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
            if denom == 0.0:
                return 1.0 if np.allclose(af, bf) else 0.0
            return float(np.dot(af, bf) / denom)

        per_pass_metrics: list[dict[str, Any]] = []
        all_ref: list[np.ndarray] = []
        all_hat: list[np.ndarray] = []

        for idx, (kr, vr, kh, vh) in enumerate(zip(k_passes, v_passes, k_hat, v_hat), start=1):
            kr_f = np.asarray(kr, dtype=np.float32)
            vr_f = np.asarray(vr, dtype=np.float32)
            k_err = float(np.max(np.abs(kh - kr_f)))
            v_err = float(np.max(np.abs(vh - vr_f)))
            k_cos = _cos(kr_f, kh)
            v_cos = _cos(vr_f, vh)
            per_pass_metrics.append(
                {
                    "pass_id": idx,
                    "k_max_abs_err": k_err,
                    "v_max_abs_err": v_err,
                    "k_cosine_sim": k_cos,
                    "v_cosine_sim": v_cos,
                }
            )
            all_ref.extend([kr_f.ravel(), vr_f.ravel()])
            all_hat.extend([kh.ravel(), vh.ravel()])

        ref_cat = np.concatenate(all_ref)
        hat_cat = np.concatenate(all_hat)

        return {
            "status": STATUS_EXPERIMENTAL_PROPOSAL,
            "measurement_scope": "tensor_level_kv_compression",
            "num_passes": compressed["num_passes"],
            "delta_bits": self.delta_bits,
            "raw_bf16_bytes": compressed["raw_bf16_bytes"],
            "compressed_bytes": compressed["compressed_bytes"],
            "compression_ratio": round(float(compressed["compression_ratio"]), 4),
            "memory_savings_pct": round(
                100.0 * (1.0 - compressed["compressed_bytes"] / max(1, compressed["raw_bf16_bytes"])),
                2,
            ),
            "cosine_sim": _cos(ref_cat, hat_cat),
            "max_abs_err": float(np.max(np.abs(hat_cat - ref_cat))),
            "per_pass": per_pass_metrics,
        }
