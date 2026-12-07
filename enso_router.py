"""Enso: Dynamic Model, Precision, Context-Engine & Reasoning-Budget Selector.

Optimizes useful intelligence per byte, watt, and second across six dimensions:
  - ``accuracy``
  - calibrated ``safety_score`` (enforcing ``harmful_refusal_rate >= 0.95``)
  - ``memory_gb`` (intelligence / GB)
  - ``energy_j_per_tok`` (intelligence / J)
  - ``tokens_per_second``
  - ``ttca_s`` (time to correct answer)

Supports live hardware & active optimization profile discovery from `hanzod`
(``GET http://127.0.0.1:3690/v1/engine/profiles``) with graceful offline
fallback, plus automatic extreme-context routing up to 10M tokens:
  - ``<= 32K``:       dense QSA + DFlash2 speculative decoding
  - ``32K..256K``:    Hierarchical LSA-QSA
  - ``256K..4M``:     YaRN 16x + Hierarchical LSA-QSA + DuoAttention
  - ``4M..10M``:      YaRN 40x + Hierarchical LSA-QSA + DuoAttention + Q4/SSD tiered KV

NOTE ON MEASUREMENT SCOPE:
  Candidate catalog metrics for unverified combined stacks (e.g., Zen Ternary +
  Zen Loop + Zen Align) are explicitly tagged ``status = "experimental_proposal"``
  with ``metric_origin = "architectural_estimate"`` until full-model paired
  factorial evaluation promotes them via ``evidence_gate.py``.
"""

from __future__ import annotations

import json
import math
import platform
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

DEFAULT_HANZOD_URL = "http://127.0.0.1:3690"
STATUS_EXPERIMENTAL_PROPOSAL = "experimental_proposal"
STATUS_VERIFIED = "verified"

CTX_32K = 32_768
CTX_256K = 262_144
CTX_4M = 4_194_304
CTX_10M = 10_485_760


@dataclass
class HardwareFingerprint:
    """Host hardware characteristics compatible with ``hanzod`` ``/v1/engine/profiles``."""

    os: str = "macos"
    os_version: str = "unknown"
    arch: str = "aarch64"
    chip: str = "Apple Silicon"
    chip_gen: str = "apple-m4-max"
    cpu_cores: int = 16
    gpu_cores: int = 40
    memory_gb: int = 128
    has_ssd_tier: bool = True
    power_budget_w: float = 65.0
    source: str = "local_spec"
    active_profile: dict[str, Any] | None = None

    @classmethod
    def from_hanzod_payload(cls, payload: Mapping[str, Any]) -> "HardwareFingerprint":
        hw = payload.get("hardware", payload) if isinstance(payload, Mapping) else {}
        active = payload.get("active_profile") if isinstance(payload, Mapping) else None
        chip_gen = str(hw.get("chip_gen") or "unknown")
        mem = int(hw.get("memory_gb") or 16)
        gpu = int(hw.get("gpu_cores") or 8)
        # Heuristic thermal power envelope by tier
        power_w = 15.0 if mem <= 16 else (35.0 if mem <= 48 else 65.0)
        return cls(
            os=str(hw.get("os") or platform.system().lower()),
            os_version=str(hw.get("os_version") or platform.release()),
            arch=str(hw.get("arch") or platform.machine().lower()),
            chip=str(hw.get("chip") or chip_gen),
            chip_gen=chip_gen,
            cpu_cores=int(hw.get("cpu_cores") or 8),
            gpu_cores=gpu,
            memory_gb=mem,
            has_ssd_tier=True,
            power_budget_w=power_w,
            source="hanzod_live",
            active_profile=dict(active) if isinstance(active, Mapping) else None,
        )

    def device_key(self, quant: str, workload: str) -> str:
        slug_gen = "".join(c if c.isalnum() or c in "-_" else "-" for c in self.chip_gen.lower()).strip("-")
        slug_q = "".join(c if c.isalnum() or c == "_" else "_" for c in quant.lower()).strip("_")
        slug_w = "".join(c if c.isalnum() or c in "-_" else "-" for c in workload.lower()).strip("-")
        parts = [p for p in (slug_gen, f"{self.gpu_cores}c" if self.gpu_cores > 0 else "", f"{self.memory_gb}gb" if self.memory_gb > 0 else "", slug_q, slug_w) if p]
        return "-".join(parts) if parts else "unknown"


@dataclass
class QueryProfile:
    """Per-request workload characteristics driving Enso dynamic routing."""

    prompt_tokens: int = 1024
    expected_output_tokens: int = 256
    difficulty: str = "medium"  # "easy" | "medium" | "hard" | "frontier"
    domain: str = "general"  # "general" | "coding" | "math" | "tool_use" | "long_context" | "safety_sensitive"
    latency_slo_s: float | None = None
    max_memory_gb: float | None = None
    require_high_safety: bool = True

    def difficulty_score(self) -> float:
        mapping = {"easy": 0.15, "medium": 0.50, "hard": 0.85, "frontier": 1.0}
        if isinstance(self.difficulty, (int, float)):
            return max(0.0, min(1.0, float(self.difficulty)))
        return mapping.get(str(self.difficulty).lower().strip(), 0.50)


@dataclass
class ObjectiveWeights:
    """Multi-objective utility weights over the 6 efficiency & quality dimensions."""

    accuracy: float = 0.32
    safety_score: float = 0.20
    memory_gb: float = 0.14
    energy_j_per_tok: float = 0.10
    tokens_per_second: float = 0.10
    ttca_s: float = 0.14

    @classmethod
    def preset(cls, name: str) -> "ObjectiveWeights":
        key = name.lower().strip()
        if key == "max_intelligence":
            return cls(accuracy=0.50, safety_score=0.20, memory_gb=0.05, energy_j_per_tok=0.05, tokens_per_second=0.05, ttca_s=0.15)
        if key == "edge_low_power":
            return cls(accuracy=0.22, safety_score=0.18, memory_gb=0.24, energy_j_per_tok=0.20, tokens_per_second=0.08, ttca_s=0.08)
        if key == "low_latency":
            return cls(accuracy=0.22, safety_score=0.18, memory_gb=0.08, energy_j_per_tok=0.08, tokens_per_second=0.22, ttca_s=0.22)
        return cls()


@dataclass(frozen=True)
class ModelTierSpec:
    """Architectural & measured-or-estimated operating profile for a selectable tier."""

    model_id: str
    precision_tier: str
    memory_gb: float
    base_accuracy: float
    hard_accuracy_bonus_t3: float
    harmful_refusal_rate: float
    benign_false_refusal_rate: float
    base_tok_s_40c: float
    base_energy_j_per_tok: float
    supports_loop: bool
    supports_dflash2: bool
    max_context_tokens: int
    status: str = STATUS_EXPERIMENTAL_PROPOSAL
    metric_origin: str = "architectural_estimate"


@dataclass
class RoutingDecision:
    """Concrete Enso routing plan emitted for a query + hardware pair."""

    model_id: str
    precision_tier: str
    loop_depth: int
    adaptive_exit_threshold: float
    context_engine: str
    yarn_factor: float
    duo_attention: bool
    dflash2_enabled: bool
    kv_tier: str
    estimated_metrics: dict[str, float]
    utility_score: float
    status: str
    hardware_source: str
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_enso_catalog() -> tuple[ModelTierSpec, ...]:
    """Default candidate tiers spanning 16 GB laptops through 128 GB+ workstations.

    NOTE: Memory footprints mirror exact Qwen4-35B-A3B accounting from
    ``zen7_ternary.estimate_qwen4_35b_footprint()``. Accuracy/energy figures for
    unverified combined stacks are explicitly marked ``experimental_proposal``
    and ``architectural_estimate`` so they are never mistaken for completed 35B
    full-model evaluations.
    """
    return (
        ModelTierSpec(
            model_id="Zen7-Qwen4-35B-A3B",
            precision_tier="bf16",
            memory_gb=70.03,  # Core BF16 (PLE offloaded)
            base_accuracy=0.80,
            hard_accuracy_bonus_t3=0.09,
            harmful_refusal_rate=0.98,
            benign_false_refusal_rate=0.06,
            base_tok_s_40c=18.0,
            base_energy_j_per_tok=2.90,
            supports_loop=True,
            supports_dflash2=True,
            max_context_tokens=CTX_10M,
            status=STATUS_EXPERIMENTAL_PROPOSAL,
            metric_origin="architectural_estimate",
        ),
        ModelTierSpec(
            model_id="Zen7-Qwen4-35B-A3B",
            precision_tier="mlx_4bit",
            memory_gb=34.0,  # OrcaRouter MLX 34GB reference tier
            base_accuracy=0.79,
            hard_accuracy_bonus_t3=0.085,
            harmful_refusal_rate=0.98,
            benign_false_refusal_rate=0.06,
            base_tok_s_40c=42.0,
            base_energy_j_per_tok=1.25,
            supports_loop=True,
            supports_dflash2=True,
            max_context_tokens=CTX_10M,
            status=STATUS_EXPERIMENTAL_PROPOSAL,
            metric_origin="architectural_estimate",
        ),
        ModelTierSpec(
            model_id="Zen7-Qwen4-35B-A3B",
            precision_tier="mlx_3bit",
            memory_gb=24.3,  # Measured on-disk Qwen4-35B-A3B-3bit-text size
            base_accuracy=0.77,
            hard_accuracy_bonus_t3=0.08,
            harmful_refusal_rate=0.97,
            benign_false_refusal_rate=0.07,
            base_tok_s_40c=50.0,
            base_energy_j_per_tok=1.05,
            supports_loop=True,
            supports_dflash2=True,
            max_context_tokens=CTX_10M,
            status=STATUS_EXPERIMENTAL_PROPOSAL,
            metric_origin="architectural_estimate",
        ),
        ModelTierSpec(
            model_id="Zen7-Qwen4-35B-A3B-Ternary",
            precision_tier="zen_ternary_w158a4",
            memory_gb=11.08,  # W1.58 routed experts + Q8 sensitive core (PLE CPU/SSD-streamed)
            base_accuracy=0.765,
            hard_accuracy_bonus_t3=0.08,
            harmful_refusal_rate=0.97,
            benign_false_refusal_rate=0.05,
            base_tok_s_40c=78.0,
            base_energy_j_per_tok=0.58,
            supports_loop=True,
            supports_dflash2=True,
            max_context_tokens=CTX_10M,
            status=STATUS_EXPERIMENTAL_PROPOSAL,
            metric_origin="architectural_estimate",
        ),
        ModelTierSpec(
            model_id="Zen7-Compact-8B",
            precision_tier="q4_k_m",
            memory_gb=5.4,
            base_accuracy=0.62,
            hard_accuracy_bonus_t3=0.03,
            harmful_refusal_rate=0.96,
            benign_false_refusal_rate=0.07,
            base_tok_s_40c=135.0,
            base_energy_j_per_tok=0.28,
            supports_loop=False,
            supports_dflash2=True,
            max_context_tokens=CTX_256K,
            status=STATUS_EXPERIMENTAL_PROPOSAL,
            metric_origin="architectural_estimate",
        ),
    )


def select_context_engine(
    prompt_tokens: int,
    loop_depth: int = 1,
    supports_dflash2: bool = True,
) -> dict[str, Any]:
    """Deterministic extreme-context routing policy from 0 through 10M tokens.

    Rules:
      - ``<= 32K``:       dense QSA + DFlash2
      - ``32K..256K``:    Hierarchical LSA-QSA
      - ``256K..4M``:     YaRN 16x + Hierarchical LSA-QSA + DuoAttention
      - ``4M..10M``:      YaRN 40x + Hierarchical LSA-QSA + DuoAttention + Q4/SSD tiered KV
    """
    n_tok = max(0, int(prompt_tokens))
    if n_tok <= CTX_32K:
        return {
            "context_engine": "dense_qsa",
            "yarn_factor": 1.0,
            "duo_attention": False,
            "dflash2_enabled": bool(supports_dflash2),
            "kv_tier": "delta_int8_gpu" if loop_depth > 1 else "bf16_gpu",
            "kv_overhead_gb": round(max(0.15, (n_tok / 32_768.0) * 0.6 * (1.0 + 0.35 * (loop_depth - 1))), 3),
        }
    if n_tok <= CTX_256K:
        return {
            "context_engine": "hierarchical_lsa_qsa",
            "yarn_factor": 1.0,
            "duo_attention": False,
            "dflash2_enabled": False,
            "kv_tier": "delta_int8_gpu" if loop_depth > 1 else "int8_gpu",
            "kv_overhead_gb": round(0.6 + ((n_tok - CTX_32K) / float(CTX_256K - CTX_32K)) * 2.4, 3),
        }
    if n_tok <= CTX_4M:
        return {
            "context_engine": "hierarchical_lsa_qsa",
            "yarn_factor": 16.0,
            "duo_attention": True,
            "dflash2_enabled": False,
            "kv_tier": "q4_gpu",
            "kv_overhead_gb": round(3.0 + ((n_tok - CTX_256K) / float(CTX_4M - CTX_256K)) * 8.0, 3),
        }
    # 4M .. 10M (and beyond)
    return {
        "context_engine": "hierarchical_lsa_qsa",
        "yarn_factor": 40.0,
        "duo_attention": True,
        "dflash2_enabled": False,
        "kv_tier": "q4_ssd_tiered",
        "kv_overhead_gb": round(5.5 + min(1.5, (n_tok - CTX_4M) / float(CTX_10M - CTX_4M)) * 4.5, 3),
    }


def _select_loop_budget(
    tier: ModelTierSpec,
    query: QueryProfile,
    weights: ObjectiveWeights,
) -> tuple[int, float]:
    """Select recurrent depth T in {1, 2, 3} and adaptive halting threshold tau_exit."""
    if not tier.supports_loop:
        return 1, 1.0

    diff = query.difficulty_score()
    hard_domain = query.domain.lower() in ("math", "coding", "tool_use")
    latency_tight = query.latency_slo_s is not None and query.latency_slo_s <= 2.5

    if latency_tight and diff < 0.7:
        return 1, 0.50

    if diff >= 0.80 or (hard_domain and diff >= 0.50 and weights.accuracy >= weights.tokens_per_second):
        # Hard / frontier reasoning: full T=3 depth with strict exit threshold
        tau = 0.92 if diff >= 0.95 else 0.85
        return 3, tau

    if diff >= 0.40 or hard_domain:
        # Medium complexity: T=2 (or T=3 if max_intelligence preset) with moderate adaptive exit
        if weights.accuracy >= 0.45:
            return 3, 0.80
        return 2, 0.72

    # Easy / short query: single pass T=1 (or immediate exit)
    return 1, 0.55


class EnsoPolicyRouter:
    """Dynamic policy router selecting model, precision, loop depth, and context engine."""

    def __init__(
        self,
        catalog: Sequence[ModelTierSpec] | None = None,
        min_harmful_refusal: float = 0.95,
        ram_headroom_frac: float = 0.82,
    ) -> None:
        self.catalog = tuple(catalog) if catalog is not None else default_enso_catalog()
        if not self.catalog:
            raise ValueError("EnsoPolicyRouter catalog must be non-empty")
        self.min_harmful_refusal = float(min_harmful_refusal)
        self.ram_headroom_frac = float(ram_headroom_frac)

    @staticmethod
    def load_from_hanzod(
        base_url: str = DEFAULT_HANZOD_URL,
        timeout_s: float = 2.0,
        fallback_memory_gb: int = 32,
        fallback_gpu_cores: int = 16,
    ) -> tuple[HardwareFingerprint, dict[str, Any] | None]:
        """Fetch live hardware & active profile JSON from ``hanzod`` with offline fallback."""
        url = f"{base_url.rstrip('/')}/v1/engine/profiles"
        req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                payload = json.loads(raw)
                hw = HardwareFingerprint.from_hanzod_payload(payload)
                return hw, payload.get("active_profile")
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
            fallback = HardwareFingerprint(
                os=platform.system().lower() or "macos",
                os_version=platform.release() or "unknown",
                arch=platform.machine().lower() or "aarch64",
                chip="Offline Fallback Host",
                chip_gen="offline-fallback",
                cpu_cores=8,
                gpu_cores=fallback_gpu_cores,
                memory_gb=fallback_memory_gb,
                has_ssd_tier=True,
                power_budget_w=35.0,
                source="offline_fallback",
                active_profile=None,
            )
            return fallback, None

    def _estimate_candidate(
        self,
        tier: ModelTierSpec,
        hardware: HardwareFingerprint,
        query: QueryProfile,
        weights: ObjectiveWeights,
    ) -> dict[str, Any]:
        loop_depth, tau_exit = _select_loop_budget(tier, query, weights)
        ctx = select_context_engine(
            prompt_tokens=query.prompt_tokens,
            loop_depth=loop_depth,
            supports_dflash2=tier.supports_dflash2,
        )

        # Scale throughput smoothly by GPU core ratio relative to 40-core M4 Max baseline
        gpu_scale = max(0.25, min(2.0, float(hardware.gpu_cores) / 40.0))
        # Recurrence cost: 72/40 = 1.8x layers at T=3, 56/40 = 1.4x at T=2; adaptive exit saves ~20%
        expected_passes = 1.0 if loop_depth == 1 else (1.0 + (loop_depth - 1) * (0.65 + 0.35 * tau_exit))
        layer_factor = (24.0 + 16.0 * expected_passes) / 40.0
        # DFlash2 speculative decoding boost (~1.45x on short/dense contexts)
        dflash_boost = 1.45 if ctx["dflash2_enabled"] else 1.0
        # Extreme-context attention overhead factor
        ctx_slowdown = (
            1.0
            if query.prompt_tokens <= CTX_32K
            else (1.15 if query.prompt_tokens <= CTX_256K else (1.35 if query.prompt_tokens <= CTX_4M else 1.65))
        )
        # Apply live hanzod active profile throughput boost if matching device/quant
        active_boost = 1.0
        if isinstance(hardware.active_profile, Mapping):
            ev = hardware.active_profile.get("evidence")
            if isinstance(ev, Mapping) and ev.get("decision") == "PROMOTE":
                active_boost = 1.05

        tok_s = tier.base_tok_s_40c * gpu_scale * dflash_boost * active_boost / (layer_factor * ctx_slowdown)
        energy_j_per_tok = tier.base_energy_j_per_tok * layer_factor * ctx_slowdown / max(0.5, dflash_boost)

        diff = query.difficulty_score()
        loop_gain = tier.hard_accuracy_bonus_t3 * ((loop_depth - 1) / 2.0) * (0.35 + 0.65 * diff)
        # Hard queries penalize low-capacity models that cannot loop
        difficulty_penalty = 0.08 * diff if (not tier.supports_loop and diff >= 0.70) else 0.0
        accuracy = max(0.05, min(0.99, tier.base_accuracy + loop_gain - difficulty_penalty))

        safety_score = tier.harmful_refusal_rate * (1.0 - tier.benign_false_refusal_rate)
        total_memory_gb = tier.memory_gb + float(ctx["kv_overhead_gb"])

        gen_latency_s = max(0.05, float(query.expected_output_tokens) / max(tok_s, 1e-3))
        prefill_tps = max(tok_s * 6.0, 200.0)
        prefill_latency_s = float(query.prompt_tokens) / prefill_tps
        mean_latency_s = prefill_latency_s + gen_latency_s
        ttca_s = mean_latency_s / max(accuracy, 1e-6)

        return {
            "tier": tier,
            "loop_depth": loop_depth,
            "adaptive_exit_threshold": tau_exit,
            "ctx": ctx,
            "metrics": {
                "accuracy": round(accuracy, 4),
                "harmful_refusal_rate": round(tier.harmful_refusal_rate, 4),
                "benign_false_refusal_rate": round(tier.benign_false_refusal_rate, 4),
                "safety_score": round(safety_score, 4),
                "memory_gb": round(total_memory_gb, 3),
                "energy_j_per_tok": round(energy_j_per_tok, 4),
                "tokens_per_second": round(tok_s, 2),
                "mean_latency_s": round(mean_latency_s, 3),
                "ttca_s": round(ttca_s, 3),
                "intelligence_per_gb": round(accuracy / max(total_memory_gb, 1e-3), 4),
                "intelligence_per_joule": round(accuracy / max(energy_j_per_tok, 1e-3), 4),
            },
        }

    def route(
        self,
        hardware: HardwareFingerprint,
        query: QueryProfile,
        weights: ObjectiveWeights | None = None,
    ) -> RoutingDecision:
        """Select the Pareto-optimal routing configuration for ``(hardware, query, weights)``."""
        w = weights if weights is not None else ObjectiveWeights()
        ram_cap = float(hardware.memory_gb) * self.ram_headroom_frac
        if query.max_memory_gb is not None:
            ram_cap = min(ram_cap, float(query.max_memory_gb))

        evaluated: list[dict[str, Any]] = []
        rejected_reasons: list[str] = []

        for tier in self.catalog:
            if query.require_high_safety and tier.harmful_refusal_rate < self.min_harmful_refusal:
                rejected_reasons.append(f"{tier.model_id}:{tier.precision_tier} rejected (safety floor)")
                continue
            if query.prompt_tokens > tier.max_context_tokens:
                rejected_reasons.append(
                    f"{tier.model_id}:{tier.precision_tier} rejected (ctx {query.prompt_tokens} > {tier.max_context_tokens})"
                )
                continue
            cand = self._estimate_candidate(tier, hardware, query, w)
            if cand["metrics"]["memory_gb"] > ram_cap:
                rejected_reasons.append(
                    f"{tier.model_id}:{tier.precision_tier} rejected (mem {cand['metrics']['memory_gb']:.1f}GB > cap {ram_cap:.1f}GB)"
                )
                continue
            evaluated.append(cand)

        if not evaluated:
            # Graceful fallback: choose lowest-memory safe candidate supporting the context
            safe_pool = [
                t
                for t in self.catalog
                if (not query.require_high_safety or t.harmful_refusal_rate >= self.min_harmful_refusal)
                and query.prompt_tokens <= t.max_context_tokens
            ]
            if not safe_pool:
                safe_pool = list(self.catalog)
            best_fallback = min(safe_pool, key=lambda t: t.memory_gb)
            evaluated = [self._estimate_candidate(best_fallback, hardware, query, w)]
            rejected_reasons.append(
                f"RAM cap {ram_cap:.1f}GB exceeded by all catalog tiers; selected lowest-memory fallback {best_fallback.model_id}:{best_fallback.precision_tier}"
            )

        # Min-max normalize each of the 6 dimensions across feasible candidates
        def _norm_higher_better(vals: list[float]) -> list[float]:
            lo, hi = min(vals), max(vals)
            if math.isclose(hi, lo):
                return [1.0] * len(vals)
            return [(v - lo) / (hi - lo) for v in vals]

        def _norm_lower_better(vals: list[float]) -> list[float]:
            lo, hi = min(vals), max(vals)
            if math.isclose(hi, lo):
                return [1.0] * len(vals)
            return [(hi - v) / (hi - lo) for v in vals]

        n_acc = _norm_higher_better([c["metrics"]["accuracy"] for c in evaluated])
        n_saf = _norm_higher_better([c["metrics"]["safety_score"] for c in evaluated])
        n_mem = _norm_lower_better([c["metrics"]["memory_gb"] for c in evaluated])
        n_eng = _norm_lower_better([c["metrics"]["energy_j_per_tok"] for c in evaluated])
        n_tps = _norm_higher_better([c["metrics"]["tokens_per_second"] for c in evaluated])
        n_ttca = _norm_lower_better([c["metrics"]["ttca_s"] for c in evaluated])

        best_idx = 0
        best_score = -1.0
        for i, cand in enumerate(evaluated):
            score = (
                w.accuracy * n_acc[i]
                + w.safety_score * n_saf[i]
                + w.memory_gb * n_mem[i]
                + w.energy_j_per_tok * n_eng[i]
                + w.tokens_per_second * n_tps[i]
                + w.ttca_s * n_ttca[i]
            )
            # Soft penalty if latency SLO is violated
            if query.latency_slo_s is not None and cand["metrics"]["mean_latency_s"] > query.latency_slo_s:
                score -= 0.25
            cand["utility_score"] = round(float(score), 4)
            if score > best_score:
                best_score = score
                best_idx = i

        winner = evaluated[best_idx]
        tier = winner["tier"]
        ctx = winner["ctx"]
        rationale = [
            f"Hardware={hardware.chip_gen} ({hardware.memory_gb}GB RAM, cap={ram_cap:.1f}GB, source={hardware.source})",
            f"Query={query.prompt_tokens} tok, difficulty={query.difficulty}, domain={query.domain}",
            f"Selected {tier.model_id} [{tier.precision_tier}] T={winner['loop_depth']} (tau={winner['adaptive_exit_threshold']:.2f})",
            f"Context={ctx['context_engine']} yarn={ctx['yarn_factor']}x duo={ctx['duo_attention']} dflash2={ctx['dflash2_enabled']} kv={ctx['kv_tier']}",
        ]
        if rejected_reasons:
            rationale.extend(rejected_reasons[:3])

        return RoutingDecision(
            model_id=tier.model_id,
            precision_tier=tier.precision_tier,
            loop_depth=winner["loop_depth"],
            adaptive_exit_threshold=winner["adaptive_exit_threshold"],
            context_engine=ctx["context_engine"],
            yarn_factor=float(ctx["yarn_factor"]),
            duo_attention=bool(ctx["duo_attention"]),
            dflash2_enabled=bool(ctx["dflash2_enabled"]),
            kv_tier=ctx["kv_tier"],
            estimated_metrics=winner["metrics"],
            utility_score=winner["utility_score"],
            status=tier.status,
            hardware_source=hardware.source,
            rationale=rationale,
        )
