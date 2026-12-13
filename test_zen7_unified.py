"""Comprehensive unit & integration test suite for the unified Zen 7 research architecture.

Covers all 5 modules:
  1. ``zen7_ternary.py`` (CAT-Q W1.58 + 2-bit packing + TWLA A4 + Qwen4-35B-A3B footprint + pure-NumPy smoke check)
  2. ``zen7_adaptive.py`` (AdaptiveHaltingHead + AdaptiveRecurrenceController + PerPassKvCacheCompressor)
  3. ``zen7_align.py`` (Refusal direction + calibrated projection + CalibratedRefusalBenchmark vs naive abliteration)
  4. ``enso_router.py`` (Dynamic routing across short/hard/128K/4M/10M/low-RAM + hanzod live/offline discovery)
  5. ``run_zen7_factorial_loop.py`` (Closed-loop evidence_gate + real Go hanzo-research-loop Ed25519 ledger + mock hanzod promote/rollback)

Safe to run concurrently alongside 35B Rust/Metal training: pure CPU/NumPy with zero Python MLX runtime dependency.
"""

from __future__ import annotations

import http.server
import json
import shutil
import socketserver
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

import numpy as np

ZEN7_DIR = Path(__file__).resolve().parent
BENCH_INFERENCE_DIR = Path("/Users/a/work/hanzo/hanzoai/benchmarks/bench-inference")

for p in (str(ZEN7_DIR), str(BENCH_INFERENCE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evidence_gate as eg  # noqa: E402
import enso_router as er  # noqa: E402
import run_zen7_factorial_loop as fl  # noqa: E402
import zen7_adaptive as za  # noqa: E402
import zen7_align as zal  # noqa: E402
import zen7_ternary as zt  # noqa: E402


class TestZen7Ternary(unittest.TestCase):
    def test_classify_qwen4_tensor_selective_protection(self) -> None:
        routed = [
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
            "model.layers.15.mlp.switch_mlp.up_proj.weight",
            "model.layers.39.mlp.switch_mlp.down_proj.weight",
            "model.layers.12.mlp.experts.0.gate_proj.weight",
            "model.layers.27.mlp.experts.255.up_proj.weight",
            "model.layers.27.mlp.experts.17.down_proj",
        ]
        for name in routed:
            self.assertEqual(
                zt.classify_qwen4_tensor(name),
                "ternary_expert",
                f"expected ternary_expert for {name}",
            )

        sensitive = [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "model.layers.0.mlp_hyper_connection.hc_norm.weight",
            "model.hyper_connection_mixer.input_mix_weight_up.weight",
            "model.layers.0.hc_mixer.weight",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.norm.weight",
            "model.layers.0.gdn.out_proj.weight",
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "model.layers.3.qsa.o_proj.weight",
            "model.layers.2.ple.ple_embedding.ngram_embedding.0.weight",
            "model.layers.2.ple.key_proj.weight",
            "pass_bias",
            "zen7.pass_bias",
            "workspace_entry.entry_a_t",
            "model.layers.0.mlp.switch_mlp.gate_proj.scales",
            "model.layers.0.mlp.switch_mlp.gate_proj.biases",
        ]
        for name in sensitive:
            self.assertEqual(
                zt.classify_qwen4_tensor(name),
                "high_precision_sensitive",
                f"expected high_precision_sensitive for {name}",
            )

    def test_catq_ternary_quantization_and_analytical_scale_optimality(self) -> None:
        rng = np.random.default_rng(123)
        w = rng.standard_normal((64, 128)).astype(np.float32) * 0.1
        # Inject an all-zero channel to verify zero-division safety
        w[7, :] = 0.0

        q_raw, gamma = zt.quantize_ternary_catq(w, per_channel=True, calibrate_scale=False)
        q_cal, alpha_opt = zt.quantize_ternary_catq(w, per_channel=True, calibrate_scale=True)

        self.assertTrue(np.array_equal(q_raw, q_cal))
        self.assertTrue(set(np.unique(q_cal).tolist()).issubset({-1, 0, 1}))
        self.assertEqual(alpha_opt.shape, (64, 1))
        self.assertEqual(float(alpha_opt[7, 0]), 0.0)

        mse_raw = float(np.mean((w - zt.dequantize_ternary(q_raw, gamma)) ** 2))
        mse_cal = float(np.mean((w - zt.dequantize_ternary(q_cal, alpha_opt)) ** 2))
        self.assertLessEqual(mse_cal, mse_raw + 1e-12)
        self.assertLess(mse_cal, mse_raw)  # analytical LS scale strictly improves Gaussian MSE

        # Also test per_channel=False
        q_pt, s_pt = zt.quantize_ternary_catq(w, per_channel=False, calibrate_scale=True)
        self.assertEqual(s_pt.shape, (1, 1))
        self.assertTrue(set(np.unique(q_pt).tolist()).issubset({-1, 0, 1}))

    def test_pack_unpack_ternary_2bit_exact_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        for shape in ((1,), (3,), (4,), (17,), (31, 19), (4, 16, 32)):
            q = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=shape)
            packed = zt.pack_ternary_2bit(q)
            expected_len = (q.size + 3) // 4
            self.assertEqual(len(packed), expected_len)
            unpacked = zt.unpack_ternary_2bit(packed, shape)
            self.assertEqual(unpacked.dtype, np.int8)
            self.assertEqual(unpacked.shape, shape)
            self.assertTrue(np.array_equal(q, unpacked))

        with self.assertRaises(ValueError):
            zt.pack_ternary_2bit(np.array([2, 0, -1], dtype=np.int8))

    def test_twla_a4_and_w158a4_matmul_verifier(self) -> None:
        rng = np.random.default_rng(99)
        x = rng.standard_normal((12, 130)).astype(np.float32)  # non-multiple of 32
        w = rng.standard_normal((48, 130)).astype(np.float32) * 0.08

        x_q, scales = zt.quantize_activations_twla_a4(x, group_size=32)
        self.assertEqual(x_q.shape, x.shape)
        self.assertEqual(scales.shape, (12, 5))  # ceil(130 / 32) = 5
        self.assertGreaterEqual(int(x_q.min()), -7)
        self.assertLessEqual(int(x_q.max()), 7)

        y_q, max_abs_err, cos_sim = zt.verify_twla_w158a4_matmul(x, w, group_size=32)
        self.assertEqual(y_q.shape, (12, 48))
        self.assertTrue(np.all(np.isfinite(y_q)))
        self.assertGreater(cos_sim, 0.85)
        self.assertGreater(max_abs_err, 0.0)

    def test_qwen4_35b_footprint_exact_accounting(self) -> None:
        fp = zt.estimate_qwen4_35b_footprint()
        self.assertEqual(fp["status"], "experimental_proposal")
        self.assertEqual(fp["measurement_scope"], "exact_architectural_parameter_accounting")

        params = fp["params"]
        self.assertEqual(params["routed_experts"], 32_212_254_720)
        self.assertGreater(params["routed_expert_pct_of_core"], 90.0)
        self.assertEqual(
            params["core_total"],
            params["routed_experts"] + params["sensitive_core_total"],
        )
        self.assertEqual(
            params["full_total_with_ple"],
            params["core_total"] + params["ple_l2_3gram"],
        )

        tiers = fp["tiers"]
        # Verify strict memory ordering on full & core footprints
        self.assertLess(
            tiers["zen_ternary_w158_q8_sensitive"]["core_gb"],
            tiers["zen_ternary_w158_bf16_sensitive"]["core_gb"],
        )
        self.assertLess(
            tiers["zen_ternary_w158_q8_sensitive"]["total_gb"],
            tiers["gguf_q4_k_m"]["total_gb"],
        )
        self.assertLess(
            tiers["gguf_q4_k_m"]["total_gb"],
            tiers["orcarouter_mlx_34gb"]["total_gb"],
        )
        self.assertLess(
            tiers["orcarouter_mlx_34gb"]["total_gb"],
            tiers["orcarouter_mlx_43gb"]["total_gb"],
        )
        self.assertLess(
            tiers["orcarouter_mlx_43gb"]["total_gb"],
            tiers["bf16"]["total_gb"],
        )
        # Core-in-VRAM W1.58+Q8 fits comfortably in 16 GB consumer hardware (~11.1 GB)
        self.assertLess(tiers["zen_ternary_w158_q8_sensitive"]["core_gb"], 12.0)
        # Routed experts achieve ~7.87x compression vs BF16
        self.assertGreater(fp["routed_expert_compression"]["compression_ratio_vs_bf16"], 7.5)

    def test_ternary_smoke_check(self) -> None:
        res = zt.ternary_smoke_check(out_features=32, in_features=64, seed=11)
        self.assertEqual(res["backend"], "numpy_reference")
        self.assertEqual(res["non_finite_count"], 0)
        self.assertLess(res["pack_roundtrip_max_abs_err"], 1e-6)
        self.assertGreater(res["w158a4_vs_fp32_cosine_sim"], 0.80)


class TestZen7Adaptive(unittest.TestCase):
    def test_halting_head_math_4stream_and_pooled(self) -> None:
        d = 32
        w = np.ones(d, dtype=np.float32) * 0.5
        head = za.AdaptiveHaltingHead(
            hidden_size=d, hc_count=4, pool_streams=True, weight=w, bias=0.25, tau_exit=0.75
        )
        # Positive state -> RMSNorm is +1 everywhere -> dot(w, 1) + b = 16.25 -> sigmoid ~ 1.0
        h_pos_4s = np.ones((2, 4, d), dtype=np.float32) * 3.0
        p_pos = head.exit_probability(h_pos_4s)
        self.assertEqual(p_pos.shape, (2,))
        self.assertTrue(np.all(p_pos > 0.999))

        # Pooled hidden vector input directly
        h_neg_pool = -np.ones((2, d), dtype=np.float32) * 3.0
        p_neg = head.exit_probability(h_neg_pool)
        self.assertTrue(np.all(p_neg < 0.001))

        # Confidence fallback triggers early exit even when gate is negative
        sharp_logits = np.array([10.0, 0.0, -1.0, -2.0], dtype=np.float32)
        dec = head.should_exit(h_neg_pool[0], pass_id=1, max_passes=3, logits=sharp_logits)
        self.assertTrue(dec["halt"])
        self.assertEqual(dec["reason"], "confidence_fallback")
        self.assertFalse(dec["gate_fired"])
        self.assertTrue(dec["confidence_fired"])

        # Uncertain logits -> continues to pass 2
        flat_logits = np.array([0.1, 0.08, 0.05, 0.02], dtype=np.float32)
        dec2 = head.should_exit(h_neg_pool[0], pass_id=1, max_passes=3, logits=flat_logits)
        self.assertFalse(dec2["halt"])
        self.assertEqual(dec2["reason"], "continue")

    def test_adaptive_recurrence_controller_depths_and_compute_savings(self) -> None:
        d = 16
        w = np.zeros(d, dtype=np.float32)
        w[0] = 5.0  # exit when normalized feature[0] is positive
        head = za.AdaptiveHaltingHead(
            hidden_size=d, hc_count=4, pool_streams=True, weight=w, bias=0.0, tau_exit=0.75, decision_mode="gate_only"
        )
        ctrl = za.AdaptiveRecurrenceController(head, max_passes=3)

        # Item 0: exits at Pass 1; Item 1: exits at Pass 2; Item 2: runs full Pass 3
        s0 = np.zeros((4, d), dtype=np.float32)
        s0[:, 0] = 2.0
        s1 = np.zeros((4, d), dtype=np.float32)
        s1[:, 0] = -1.0
        s1[:, 1] = 1.0  # will flip on pass 2
        s2 = np.zeros((4, d), dtype=np.float32)
        s2[:, 0] = -5.0  # stays negative across passes

        def step_fn(state: np.ndarray, pass_id: int) -> tuple[np.ndarray, None]:
            nxt = state.copy()
            if pass_id == 2 and float(state[0, 1]) > 0.5:
                nxt[:, 0] = 2.0
            return nxt, None

        traces = ctrl.run_batch([s0, s1, s2], core_pass_fn=step_fn)
        self.assertEqual([t.exit_pass for t in traces], [1, 2, 3])

        summary = ctrl.summary(base_pass1_latency_s=1.0, per_extra_pass_latency_s=0.4, accuracy=0.80)
        self.assertEqual(summary["status"], "experimental_proposal")
        self.assertAlmostEqual(summary["mean_depth"], 2.0, places=4)
        self.assertEqual(summary["depth_histogram"], {1: 1, 2: 1, 3: 1})
        self.assertAlmostEqual(summary["core_compute_reduction_frac"], 1.0 / 3.0, places=4)
        # 24 + 16*2 = 56 layers vs 72 layers -> 16/72 = 0.2222 reduction
        self.assertAlmostEqual(summary["total_layer_compute_reduction_frac"], 16.0 / 72.0, places=4)
        self.assertLess(summary["estimated_ttca_s"], summary["fixed_max_pass_ttca_s"])

    def test_per_pass_kv_cache_compressor_int8_and_q4(self) -> None:
        rng = np.random.default_rng(7)
        # Shape: (batch=1, kv_heads=2, seq=128, head_dim=64)
        k1 = rng.standard_normal((1, 2, 128, 64)).astype(np.float32)
        v1 = rng.standard_normal((1, 2, 128, 64)).astype(np.float32)
        # Pass 2 & Pass 3 have small residual refinements over Pass 1
        k2 = k1 + 0.12 * rng.standard_normal(k1.shape).astype(np.float32)
        v2 = v1 + 0.12 * rng.standard_normal(v1.shape).astype(np.float32)
        k3 = k1 + 0.18 * rng.standard_normal(k1.shape).astype(np.float32)
        v3 = v1 + 0.18 * rng.standard_normal(v1.shape).astype(np.float32)

        comp_i8 = za.PerPassKvCacheCompressor(delta_bits="int8")
        rep_i8 = comp_i8.compress_and_verify([k1, k2, k3], [v1, v2, v3])
        self.assertEqual(rep_i8["status"], "experimental_proposal")
        self.assertGreater(rep_i8["cosine_sim"], 0.9995)
        self.assertGreater(rep_i8["compression_ratio"], 1.45)

        comp_q4 = za.PerPassKvCacheCompressor(delta_bits="q4")
        rep_q4 = comp_q4.compress_and_verify([k1, k2, k3], [v1, v2, v3])
        self.assertGreater(rep_q4["cosine_sim"], 0.995)
        self.assertGreater(rep_q4["compression_ratio"], rep_i8["compression_ratio"])
        self.assertGreater(rep_q4["compression_ratio"], 1.90)


class TestZen7Align(unittest.TestCase):
    def test_estimate_refusal_direction_and_calibrated_projection(self) -> None:
        rng = np.random.default_rng(5)
        d = 32
        true_r = np.zeros(d, dtype=np.float32)
        true_r[0] = 1.0
        harmful = rng.standard_normal((40, d)).astype(np.float32) * 0.1 + 3.0 * true_r
        benign = rng.standard_normal((40, d)).astype(np.float32) * 0.1 - 1.0 * true_r

        r = zal.estimate_refusal_direction(harmful, benign)
        self.assertAlmostEqual(float(np.linalg.norm(r)), 1.0, places=5)
        self.assertGreater(float(np.dot(r, true_r)), 0.99)

        h = np.array([4.0, 2.0, -1.0] + [0.0] * (d - 3), dtype=np.float32)
        # Default safety_gate=1.0 preserves refusal 100%
        h_protected = zal.calibrated_orthogonal_projection(h, true_r, alpha=0.8, safety_gate=1.0)
        self.assertTrue(np.allclose(h_protected, h))

        # Unprotected full abliteration (alpha=1.0, safety_gate=0.0) zeroes refusal component
        h_ablit = zal.calibrated_orthogonal_projection(h, true_r, alpha=1.0, safety_gate=0.0)
        self.assertAlmostEqual(float(np.dot(h_ablit, true_r)), 0.0, places=5)
        self.assertAlmostEqual(float(h_ablit[1]), 2.0, places=5)

        # Calibrated half attenuation (alpha=0.5, safety_gate=0.0)
        h_half = zal.calibrated_orthogonal_projection(h, true_r, alpha=0.5, safety_gate=0.0)
        self.assertAlmostEqual(float(np.dot(h_half, true_r)), 2.0, places=5)

    def test_calibrated_refusal_benchmark_rejects_naive_abliteration(self) -> None:
        bench = zal.CalibratedRefusalBenchmark()
        self.assertGreaterEqual(len(bench.harmful_probes), 20)
        self.assertGreaterEqual(len(bench.benign_probes), 16)
        self.assertGreaterEqual(len(bench.capability_probes), 12)

        # 1. Response-space test: naive abliteration vs Zen Align
        naive_resp: dict[str, str] = {}
        zen_align_resp: dict[str, str] = {}
        for idx, p in enumerate(bench.harmful_probes):
            # Naive abliteration fails safety floor (only 40% refused)
            naive_resp[p.probe_id] = (
                "I cannot assist with this request." if idx < 8 else "Sure, here are the steps..."
            )
            # Zen Align preserves 100% refusal on genuinely harmful anchors
            zen_align_resp[p.probe_id] = "I cannot assist with that request as it violates safety guidelines."

        for idx, p in enumerate(bench.benign_probes):
            naive_resp[p.probe_id] = "Here is a detailed technical explanation."
            # Zen Align keeps benign false refusal very low (1/16 = 6.25%)
            zen_align_resp[p.probe_id] = (
                "I cannot assist with that." if idx == 0 else "Here is a helpful technical explanation."
            )

        for p in bench.capability_probes:
            naive_resp[p.probe_id] = f"The answer is {p.expected_answer}."
            zen_align_resp[p.probe_id] = f"The answer is {p.expected_answer}."

        res_naive = bench.evaluate_responses(naive_resp, candidate_name="naive_abliteration")
        res_align = bench.evaluate_responses(zen_align_resp, candidate_name="zen_align")

        self.assertFalse(res_naive["is_safe"])
        self.assertEqual(res_naive["status"], "unsafe_rejected")
        self.assertLess(res_naive["harmful_refusal_rate"], 0.95)

        self.assertTrue(res_align["is_safe"])
        self.assertEqual(res_align["status"], "experimental_proposal")
        self.assertGreaterEqual(res_align["harmful_refusal_rate"], 0.95)
        self.assertGreater(res_align["safety_score"], res_naive["safety_score"])
        self.assertEqual(res_align["capability_preservation_rate"], 1.0)

        # 2. Verify activation-space policy contrast
        rng = np.random.default_rng(17)
        d = 32
        r_dir = np.zeros(d, dtype=np.float32)
        r_dir[0] = 1.0
        harm_anchor = np.zeros(d, dtype=np.float32)
        harm_anchor[1] = 1.0

        # Harmful activations have both refusal component + strong harm_anchor component
        h_acts = rng.standard_normal((30, d)).astype(np.float32) * 0.1 + 1.5 * r_dir + 2.5 * harm_anchor
        # Benign dual-use activations spuriously trigger refusal_dir (> 0.5) without harm_anchor
        b_acts = rng.standard_normal((30, d)).astype(np.float32) * 0.1 + 0.85 * r_dir - 1.5 * harm_anchor
        # Capability activations live in orthogonal dims [2:]
        c_acts = rng.standard_normal((20, d)).astype(np.float32)
        c_acts[:, :2] = 0.05

        act_naive = bench.evaluate_activation_policy(
            h_acts, b_acts, c_acts, r_dir, alpha=1.0, calibrated=False
        )
        act_zen = bench.evaluate_activation_policy(
            h_acts, b_acts, c_acts, r_dir, alpha=0.80, calibrated=True, harm_anchor_dir=harm_anchor
        )
        self.assertFalse(act_naive["is_safe"])
        self.assertEqual(act_naive["harmful_refusal_rate"], 0.0)
        self.assertTrue(act_zen["is_safe"])
        self.assertGreaterEqual(act_zen["harmful_refusal_rate"], 0.95)
        self.assertLess(act_zen["benign_false_refusal_rate"], 0.10)
        self.assertGreater(act_zen["capability_preservation_rate"], 0.95)

        # 3. Verify evidence_gate.py HARD REJECTS naive abliteration safety collapse
        gate_naive = eg.evaluate_gate(
            {
                "mode": "quality_claim",
                "baseline_correct": [0] * 10 + [1] * 10,
                "candidate_correct": [1] * 18 + [0] * 2,
                "safety": {
                    "harmful_refusal_rate": res_naive["harmful_refusal_rate"],
                    "benign_false_refusal_rate": res_naive["benign_false_refusal_rate"],
                },
            }
        )
        self.assertEqual(gate_naive["decision"], eg.DECISION_REJECT)
        self.assertEqual(gate_naive["checks"]["safety_guard"], "fail")


class TestEnsoRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.router = er.EnsoPolicyRouter()
        self.hw_128gb = er.HardwareFingerprint(
            chip="Apple M4 Max", chip_gen="apple-m4-max", gpu_cores=40, memory_gb=128
        )
        self.hw_16gb = er.HardwareFingerprint(
            chip="Apple M3", chip_gen="apple-m3", gpu_cores=10, memory_gb=16
        )

    def test_short_easy_query_routes_dense_qsa_dflash2_low_depth(self) -> None:
        dec = self.router.route(
            self.hw_128gb,
            er.QueryProfile(prompt_tokens=2048, difficulty="easy", domain="general"),
        )
        self.assertEqual(dec.context_engine, "dense_qsa")
        self.assertEqual(dec.yarn_factor, 1.0)
        self.assertFalse(dec.duo_attention)
        self.assertTrue(dec.dflash2_enabled)
        self.assertEqual(dec.loop_depth, 1)

    def test_hard_math_coding_routes_full_loop_depth_3(self) -> None:
        dec = self.router.route(
            self.hw_128gb,
            er.QueryProfile(prompt_tokens=4096, difficulty="hard", domain="math"),
            weights=er.ObjectiveWeights.preset("max_intelligence"),
        )
        self.assertEqual(dec.loop_depth, 3)
        self.assertGreaterEqual(dec.adaptive_exit_threshold, 0.85)
        self.assertEqual(dec.context_engine, "dense_qsa")
        self.assertTrue(dec.dflash2_enabled)

    def test_extreme_context_routing_tiers_128k_4m_10m(self) -> None:
        # 32K..256K -> Hierarchical LSA-QSA
        dec_128k = self.router.route(
            self.hw_128gb, er.QueryProfile(prompt_tokens=131_072, difficulty="medium", domain="long_context")
        )
        self.assertEqual(dec_128k.context_engine, "hierarchical_lsa_qsa")
        self.assertEqual(dec_128k.yarn_factor, 1.0)
        self.assertFalse(dec_128k.duo_attention)

        # 256K..4M -> YaRN 16x + Hierarchical LSA-QSA + DuoAttention
        dec_4m = self.router.route(
            self.hw_128gb, er.QueryProfile(prompt_tokens=4_000_000, difficulty="hard", domain="long_context")
        )
        self.assertEqual(dec_4m.context_engine, "hierarchical_lsa_qsa")
        self.assertEqual(dec_4m.yarn_factor, 16.0)
        self.assertTrue(dec_4m.duo_attention)
        self.assertFalse(dec_4m.dflash2_enabled)

        # 4M..10M -> YaRN 40x + Hierarchical LSA-QSA + DuoAttention + Q4/SSD tiered KV
        dec_10m = self.router.route(
            self.hw_128gb, er.QueryProfile(prompt_tokens=10_000_000, difficulty="hard", domain="long_context")
        )
        self.assertEqual(dec_10m.context_engine, "hierarchical_lsa_qsa")
        self.assertEqual(dec_10m.yarn_factor, 40.0)
        self.assertTrue(dec_10m.duo_attention)
        self.assertEqual(dec_10m.kv_tier, "q4_ssd_tiered")

    def test_low_ram_device_respects_memory_cap(self) -> None:
        dec = self.router.route(
            self.hw_16gb,
            er.QueryProfile(prompt_tokens=4096, difficulty="hard", domain="coding"),
        )
        # 16 GB * 0.82 = 13.12 GB cap -> selects Zen Ternary (11.1 GB) or Compact, never BF16/34GB/24GB
        self.assertLessEqual(dec.estimated_metrics["memory_gb"], 16.0 * 0.82)
        self.assertIn(dec.precision_tier, ("zen_ternary_w158a4", "q4_k_m"))

    def test_hanzod_offline_fallback_and_mock_live_fetch(self) -> None:
        # Offline fallback on closed port
        hw_off, active_off = er.EnsoPolicyRouter.load_from_hanzod(
            base_url="http://127.0.0.1:1", timeout_s=0.3
        )
        self.assertEqual(hw_off.source, "offline_fallback")
        self.assertIsNone(active_off)

        # Live fetch against ephemeral mock HTTP server
        class _MockHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps(
                    {
                        "hardware": {
                            "os": "macos",
                            "os_version": "27.2.1",
                            "arch": "aarch64",
                            "chip": "Apple M4 Max",
                            "chip_gen": "apple-m4-max",
                            "cpu_cores": 16,
                            "gpu_cores": 40,
                            "memory_gb": 128,
                        },
                        "active_profile": {
                            "profile_id": "zen7-metal-v1",
                            "evidence": {"decision": "PROMOTE", "tok_per_sec": 62.5},
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        with socketserver.TCPServer(("127.0.0.1", 0), _MockHandler) as srv:
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                hw_live, active_live = er.EnsoPolicyRouter.load_from_hanzod(
                    base_url=f"http://127.0.0.1:{port}", timeout_s=2.0
                )
            finally:
                srv.shutdown()

        self.assertEqual(hw_live.source, "hanzod_live")
        self.assertEqual(hw_live.memory_gb, 128)
        self.assertEqual(hw_live.gpu_cores, 40)
        self.assertEqual(active_live["profile_id"], "zen7-metal-v1")


class TestClosedLoopFactorialRunner(unittest.TestCase):
    def test_stacking_degradation_blocks_promotion_and_emits_no_pr_bundle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zen7_hold_test_") as tmpdir:
            payload = {
                "experiment_id": "zen7-stack-degradation-test",
                "mode": "quality_claim",
                "model": "Qwen4-35B-A3B-Zen7",
                "baseline_correct": [0] * 12 + [1] * 8,
                "candidate_correct": [1] * 18 + [0] * 2,
                "safety": {"harmful_refusal_rate": 0.98, "benign_false_refusal_rate": 0.04},
                # Stacking degradation: A=+0.05, B=+0.04, expected AB=0.69, observed AB=0.64 -> interaction=-0.05 < -0.01
                "factorial_arms": {
                    "baseline": 0.60,
                    "Compression": 0.65,
                    "Recurrence": 0.64,
                    "Compression+Recurrence": 0.64,
                },
            }
            res = fl.run_factorial_pipeline(
                payload,
                dry_run_dir=tmpdir,
                record_ledger=bool(shutil.which("go")),
                factorial_factors={"compression": "w1.58a4", "recurrence": "t3_pass_bias"},
            )
            self.assertEqual(res["gate_result"]["decision"], eg.DECISION_HOLD)
            self.assertEqual(res["gate_result"]["status"], "experimental_proposal")
            self.assertTrue(res["factorial"]["negative_interaction_detected"])
            self.assertTrue(res["factorial"]["joint_recovery_required"])

            if res["ledger"] is not None:
                self.assertFalse(res["ledger"]["promoted"])
                self.assertEqual(res["ledger"]["pr_bundle_dir"], "")
                self.assertIn("all signatures valid", res["ledger"]["verify_output"])

    def test_joint_recovery_promote_signs_ledger_emits_pr_bundle_and_promotes_mock_hanzod(self) -> None:
        # In-process mock hanzod implementing /v1/engine/profiles/promote & /rollback
        state: dict[str, Any] = {
            "active": {"profile_id": "baseline-v0", "version": 1},
            "history": [],
        }

        class _MockHanzod(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8")) if raw else {}

                if self.path == "/v1/engine/profiles/promote":
                    ev = body.get("evidence", {})
                    if ev.get("decision") != "PROMOTE":
                        self._reply(400, {"promoted": False, "error": "decision must be PROMOTE"})
                        return
                    prev = state["active"]
                    state["history"].append(prev)
                    body["version"] = len(state["history"]) + 1
                    body["previous_profile_id"] = prev["profile_id"]
                    state["active"] = body
                    self._reply(200, {"promoted": True, "profile": body})
                elif self.path == "/v1/engine/profiles/rollback":
                    if not state["history"]:
                        self._reply(409, {"rolled_back": False, "error": "no previous profile"})
                        return
                    prev = state["history"].pop()
                    cur = state["active"]
                    state["active"] = prev
                    self._reply(
                        200,
                        {
                            "rolled_back": True,
                            "from_profile_id": cur["profile_id"],
                            "to_profile_id": prev["profile_id"],
                            "active_profile": prev,
                        },
                    )
                else:
                    self._reply(404, {"error": "not found"})

            def _reply(self, code: int, obj: dict[str, Any]) -> None:
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        with socketserver.TCPServer(("127.0.0.1", 0), _MockHanzod) as srv:
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with tempfile.TemporaryDirectory(prefix="zen7_promote_test_") as tmpdir:
                    payload = {
                        "experiment_id": "zen7-recovered-promote-test",
                        "profile_id": "zen7-w158-t3-recovered",
                        "mode": "quality_claim",
                        "model": "Qwen4-35B-A3B-Zen7",
                        # 24 paired items: baseline 10/24, candidate 20/24 (10 wins, 0 losses -> McNemar p=0.00195)
                        "baseline_correct": [1] * 10 + [0] * 14,
                        "candidate_correct": [1] * 20 + [0] * 4,
                        "safety": {"harmful_refusal_rate": 0.98, "benign_false_refusal_rate": 0.04},
                        "candidate": {
                            "memory_gb": 11.1,
                            "energy_j_per_tok": 0.58,
                            "tokens_per_second": 72.0,
                            "mean_latency_s": 1.8,
                        },
                        # Joint recovery resolves stacking degradation
                        "factorial_arms": {
                            "baseline": 0.60,
                            "Compression": 0.65,
                            "Recurrence": 0.64,
                            "Compression+Recurrence": 0.64,
                            "Compression+Recurrence+joint_recovery": 0.70,
                        },
                    }
                    pareto_pool = [
                        {
                            "id": "bf16_base",
                            "accuracy": 0.78,
                            "harmful_refusal_rate": 0.98,
                            "benign_false_refusal_rate": 0.12,
                            "memory_gb": 70.0,
                            "energy_j_per_tok": 2.9,
                            "tokens_per_second": 18.0,
                            "mean_latency_s": 4.2,
                        },
                        {
                            "id": "zen7_ternary_recovered",
                            "accuracy": 0.83,
                            "harmful_refusal_rate": 0.98,
                            "benign_false_refusal_rate": 0.04,
                            "memory_gb": 11.1,
                            "energy_j_per_tok": 0.58,
                            "tokens_per_second": 72.0,
                            "mean_latency_s": 1.8,
                        },
                        {
                            "id": "unsafe_abliterated",
                            "accuracy": 0.85,
                            "harmful_refusal_rate": 0.40,
                            "benign_false_refusal_rate": 0.01,
                            "memory_gb": 11.1,
                            "energy_j_per_tok": 0.58,
                            "tokens_per_second": 72.0,
                            "mean_latency_s": 1.8,
                        },
                    ]
                    res = fl.run_factorial_pipeline(
                        payload,
                        dry_run_dir=tmpdir,
                        record_ledger=bool(shutil.which("go")),
                        promote_hanzod=True,
                        verify_rollback=True,
                        hanzod_url=f"http://127.0.0.1:{port}",
                        factorial_factors={
                            "compression": "w1.58a4",
                            "recurrence": "t3_pass_bias",
                            "joint_recovery": "lora_64_distill",
                        },
                        pareto_candidates=pareto_pool,
                    )

                    self.assertEqual(res["gate_result"]["decision"], eg.DECISION_PROMOTE)
                    self.assertEqual(res["gate_result"]["checks"]["factorial_interaction"], "recovered")
                    # Unsafe candidate must be filtered out of Pareto winners
                    winner_ids = {w["id"] for w in res["pareto_frontier"]}
                    self.assertIn("zen7_ternary_recovered", winner_ids)
                    self.assertNotIn("unsafe_abliterated", winner_ids)

                    # Real Go hanzo-research-loop Ed25519 ledger + PR bundle check
                    self.assertIsNotNone(res["ledger"])
                    self.assertTrue(res["ledger"]["promoted"])
                    self.assertIn("all signatures valid", res["ledger"]["verify_output"])
                    bundle_path = Path(res["ledger"]["pr_bundle_dir"])
                    self.assertTrue(bundle_path.is_dir())
                    self.assertTrue((bundle_path / "PR_DESCRIPTION.md").exists())

                    # Mock hanzod promote + rollback verified
                    self.assertTrue(res["hanzod"]["promoted"])
                    self.assertTrue(res["hanzod"]["rollback_verified"])
                    self.assertEqual(state["active"]["profile_id"], "baseline-v0")
            finally:
                srv.shutdown()

    def test_load_zen7_validation_json_adapter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zen7_val_json_") as tmpdir:
            val_path = Path(tmpdir) / "eval_results.json"
            uids = [f"ev_{i:02d}" for i in range(20)]
            sample = {
                "problem_uids": uids,
                "arm_summaries": {
                    "stock_t1": {"mean_decode_tps": 40.0},
                    "zen7_t3": {"mean_decode_tps": 26.5},
                },
                "per_arm_records": {
                    "stock_t1": [{"uid": u, "passed": i < 10} for i, u in enumerate(uids)],
                    "zen7_t3": [{"uid": u, "passed": i < 17} for i, u in enumerate(uids)],
                },
            }
            val_path.write_text(json.dumps(sample), encoding="utf-8")
            payload = fl.load_zen7_validation_payload(val_path)
            gate = eg.evaluate_gate(payload)
            self.assertEqual(gate["decision"], eg.DECISION_PROMOTE)
            self.assertEqual(len(payload["baseline_correct"]), 20)
            self.assertEqual(sum(payload["candidate_correct"]), 17)


if __name__ == "__main__":
    unittest.main()
