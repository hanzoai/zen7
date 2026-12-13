"""Unit tests for Zen 7 on Qwen4-35B-A3B (MLX Metal GPU).

Verifies:
  1. T=1 output is bit-identical to Stock Qwen4-35B-A3B (max abs diff == 0.0).
  2. Zero adapter + zero pass_bias at T=1 and T=3 is bit-identical to Stock (max abs diff == 0.0).
  3. All 54 tensors of default_t3 and all 35 tensors of default_t2 load with 0 missing/0 unused keys.
  4. Prefill + step-by-step cached decode matches full-sequence uncached forward pass across
     Stock T=1, Published Open-Channel T=3, Zen 7 T=3 (non-zero pass_bias), and LoopCD (logits & hidden).
  5. Differentiable gradient flow through Core + Coda to `pass_bias` (8,192 params) on Metal GPU.
"""

from __future__ import annotations

import time
import mlx.core as mx
import mlx.nn as nn
import mlx_lm

from zen7_runtime import Zen7Qwen4Model, compute_topk_jaccard_divergence

BASE_MODEL_DIR = "/Users/a/.hanzo/models/Qwen4-35B-A3B-3bit-text"
ADAPTER_T3_DIR = "/Users/a/.hanzo/models/Looped-Qwen4-35B-A3B/mlx/default_t3"
ADAPTER_T2_DIR = "/Users/a/.hanzo/models/Looped-Qwen4-35B-A3B/mlx/default_t2"


def run_all_tests() -> None:
    print(f"[test] MLX {mx.__version__} on {mx.default_device()}")
    t0 = time.perf_counter()
    base_model, tokenizer = mlx_lm.load(BASE_MODEL_DIR)
    print(f"[test] Loaded Qwen4-35B-A3B in {time.perf_counter() - t0:.2f}s")

    zen7 = Zen7Qwen4Model(base_model)
    prompt = "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)\n"
    toks = tokenizer.encode(prompt)
    ids = mx.array([toks], dtype=mx.int32)
    print(f"[test] Test sequence length: {ids.shape[1]} tokens")

    # 1. Stock reference forward
    stock_logits = base_model(ids)
    mx.eval(stock_logits)

    # 2. Zero adapter + zero pass_bias at T=1 and T=3
    zen7.clear_open_channel_adapter()
    zen7.set_pass_bias_enabled(False)
    z_zero_t1 = zen7(ids, num_passes=1)
    z_zero_t3 = zen7(ids, num_passes=3)
    mx.eval(z_zero_t1, z_zero_t3)

    diff_z1 = float(mx.max(mx.abs(stock_logits.astype(mx.float32) - z_zero_t1.astype(mx.float32))).item())
    diff_z3 = float(mx.max(mx.abs(stock_logits.astype(mx.float32) - z_zero_t3.astype(mx.float32))).item())
    print(f"[PASS/CHECK] Zero adapter T=1 max_abs_diff = {diff_z1:.6e}")
    print(f"[PASS/CHECK] Zero adapter T=3 max_abs_diff = {diff_z3:.6e}")
    assert diff_z1 == 0.0, f"Expected exact 0.0 for zero adapter T=1, got {diff_z1}"
    assert diff_z3 == 0.0, f"Expected exact 0.0 for zero adapter T=3, got {diff_z3}"

    # 3. Strict load of default_t2 (35 tensors) and default_t3 (54 tensors)
    res_t2 = zen7.load_open_channel_adapter(ADAPTER_T2_DIR, strict=True)
    print(
        f"[PASS] default_t2 strict load: {res_t2['loaded_tensors']}/{res_t2['total_tensors']} tensors, "
        f"missing={len(res_t2['missing'])}, unused={len(res_t2['unused'])}"
    )
    assert res_t2["loaded_tensors"] == 35 and res_t2["total_tensors"] == 35
    assert not res_t2["missing"] and not res_t2["unused"]

    res_t3 = zen7.load_open_channel_adapter(ADAPTER_T3_DIR, strict=True)
    print(
        f"[PASS] default_t3 strict load: {res_t3['loaded_tensors']}/{res_t3['total_tensors']} tensors, "
        f"missing={len(res_t3['missing'])}, unused={len(res_t3['unused'])}"
    )
    assert res_t3["loaded_tensors"] == 54 and res_t3["total_tensors"] == 54
    assert not res_t3["missing"] and not res_t3["unused"]

    # 4. With default_t3 loaded, T=1 MUST still be bit-identical to Stock!
    zen7.set_pass_bias_enabled(True)
    # Even with non-zero pass_bias enabled, T=1 must ignore pass_bias and match Stock bit-identically!
    zen7.router_bias.pass_bias = mx.random.normal(zen7.router_bias.pass_bias.shape) * 0.25
    mx.eval(zen7.router_bias.pass_bias)
    t1_with_adapter = zen7(ids, num_passes=1)
    mx.eval(t1_with_adapter)
    diff_t1 = float(mx.max(mx.abs(stock_logits.astype(mx.float32) - t1_with_adapter.astype(mx.float32))).item())
    print(f"[PASS/CHECK] Adapter+Bias loaded, T=1 max_abs_diff vs Stock = {diff_t1:.6e}")
    assert diff_t1 == 0.0, f"Expected exact 0.0 for T=1 with adapter loaded, got {diff_t1}"

    # Check that T=3 with adapter actually modifies logits and check NLL vs T=1
    zen7.router_bias.pass_bias = mx.zeros_like(zen7.router_bias.pass_bias)
    zen7.set_pass_bias_enabled(False)
    t3_pub_logits, details = zen7(ids, num_passes=3, track_experts=True, return_details=True)
    mx.eval(t3_pub_logits)
    diff_t3_vs_t1 = float(mx.max(mx.abs(stock_logits.astype(mx.float32) - t3_pub_logits.astype(mx.float32))).item())
    targets = ids[:, 1:]
    nll_t1 = float(nn.losses.cross_entropy(stock_logits[:, :-1].astype(mx.float32), targets, reduction="mean").item())
    nll_t3 = float(nn.losses.cross_entropy(t3_pub_logits[:, :-1].astype(mx.float32), targets, reduction="mean").item())
    j_01, chg_01 = compute_topk_jaccard_divergence(details["pass_topks"][0][0], details["pass_topks"][1][0])
    print(
        f"[PASS] Published default_t3 T=3 active: max_diff_vs_T1={diff_t3_vs_t1:.4f}, "
        f"sample NLL T=1={nll_t1:.4f} -> T=3={nll_t3:.4f}, L12 Pass1->2 changed={chg_01:.2f}% (J={j_01:.4f})"
    )
    assert diff_t3_vs_t1 > 1e-3, "Expected T=3 with default_t3 adapter to differ from T=1"

    # 5. Prefill + step-by-step cached decode vs full uncached forward
    split = ids.shape[1] - 4
    assert split >= 4

    def check_cache_parity(label: str, *, num_passes: int, omega: float, cd_mode: str, use_pb: bool) -> None:
        full_logits = zen7(
            ids,
            cache=None,
            num_passes=num_passes,
            loop_cd_omega=omega,
            loop_cd_mode=cd_mode,
            use_pass_bias=use_pb,
        )
        mx.eval(full_logits)

        need_ref = num_passes > 1 and omega != 0.0 and cd_mode == "logits"
        cache = zen7.make_cache(num_passes=num_passes, need_ref_coda=need_ref)
        pre_out = zen7(
            ids[:, :split],
            cache=cache,
            num_passes=num_passes,
            loop_cd_omega=omega,
            loop_cd_mode=cd_mode,
            use_pass_bias=use_pb,
        )
        mx.eval(pre_out)
        step_outs = [pre_out]
        for t in range(split, ids.shape[1]):
            st = zen7(
                ids[:, t : t + 1],
                cache=cache,
                num_passes=num_passes,
                loop_cd_omega=omega,
                loop_cd_mode=cd_mode,
                use_pass_bias=use_pb,
            )
            mx.eval(st)
            step_outs.append(st)
        cat_logits = mx.concatenate(step_outs, axis=1)
        mx.eval(cat_logits)

        diff = mx.abs(full_logits.astype(mx.float32) - cat_logits.astype(mx.float32))
        max_diff = float(mx.max(diff).item())
        mean_diff = float(mx.mean(diff).item())
        # Argmax agreement across all decoded tail tokens
        full_top = mx.argmax(full_logits[0, split:], axis=-1).tolist()
        cat_top = mx.argmax(cat_logits[0, split:], axis=-1).tolist()
        print(
            f"[PASS/CHECK] Cache parity ({label}): max_diff={max_diff:.4e}, "
            f"mean_diff={mean_diff:.4e}, argmax_match={full_top == cat_top}"
        )
        # Note: bf16 matmul / GDN kernel vs chunk rounding typically yields ~1e-2..1e-1 max logit diff
        assert mean_diff < 5e-2, f"Cache mean_diff too large for {label}: {mean_diff}"
        assert full_top == cat_top, f"Top-1 argmax mismatch for {label}: {full_top} vs {cat_top}"

    check_cache_parity("Stock T=1", num_passes=1, omega=0.0, cd_mode="logits", use_pb=False)
    check_cache_parity("Published T=3", num_passes=3, omega=0.0, cd_mode="logits", use_pb=False)

    # Enable non-zero pass_bias and verify cache parity + LoopCD parity
    mx.random.seed(42)
    zen7.router_bias.pass_bias = mx.random.normal((2, 16, 256), dtype=mx.float32) * 0.15
    mx.eval(zen7.router_bias.pass_bias)
    check_cache_parity("Zen7 T=3 + pass_bias", num_passes=3, omega=0.0, cd_mode="logits", use_pb=True)
    check_cache_parity("Zen7 T=3 + pass_bias + LoopCD-logits", num_passes=3, omega=0.15, cd_mode="logits", use_pb=True)
    check_cache_parity("Zen7 T=3 + pass_bias + LoopCD-hidden", num_passes=3, omega=0.15, cd_mode="hidden", use_pb=True)

    # 6. Gradient flow test on Metal GPU for pass_bias (8,192 params)
    zen7.router_bias.pass_bias = mx.zeros((2, 16, 256), dtype=mx.float32)
    mx.eval(zen7.router_bias.pass_bias)
    # Precompute frozen anchor and s_0
    anchor = zen7.run_prelude(ids)
    s_0, _ = zen7.run_core_pass(anchor, ids, pass_id=0)
    mx.eval(anchor, s_0)

    zen7.set_recurrent_trainable_mode(True)
    def loss_fn(pb: mx.array) -> mx.array:
        h_final = zen7.forward_extra_passes_from_anchor(
            anchor, s_0, ids, pb, num_passes=3, checkpoint_layers=True
        )
        logits = zen7.base.lm_head(h_final[:, :-1]).astype(mx.float32)
        return nn.losses.cross_entropy(logits, ids[:, 1:], reduction="mean")

    t_g0 = time.perf_counter()
    loss_val, grad_pb = mx.value_and_grad(loss_fn)(zen7.router_bias.pass_bias)
    mx.eval(loss_val, grad_pb)
    t_g1 = time.perf_counter()
    zen7.set_recurrent_trainable_mode(False)

    grad_norm = float(mx.sqrt(mx.sum(grad_pb * grad_pb)).item())
    grad_max = float(mx.max(mx.abs(grad_pb)).item())
    nz_frac = float(mx.mean((mx.abs(grad_pb) > 0).astype(mx.float32)).item())
    has_nan = bool(mx.any(mx.isnan(grad_pb)).item())
    print(
        f"[PASS] Metal GPU grad check: loss={loss_val.item():.4f}, "
        f"grad_L2={grad_norm:.4e}, grad_max={grad_max:.4e}, "
        f"nonzero_params={nz_frac*100:.1f}%, has_nan={has_nan}, "
        f"step_time={t_g1 - t_g0:.2f}s, peak_mem={mx.get_peak_memory()/1e9:.2f} GB"
    )
    assert not has_nan, "NaN in pass_bias gradient!"
    assert grad_norm > 0.0, "Zero gradient for pass_bias!"
    print("\nALL ZEN 7 UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
