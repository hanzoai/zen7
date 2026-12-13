"""Independent Paired 4-Arm Validation Benchmark for Zen 7 on Qwen4-35B-A3B (MLX Metal).

Evaluates 4 arms with deterministic greedy decoding (`temperature=0.0`) on:
  A. Held-out 16-sequence validation split:
     - Token-weighted NLL (nats) & Perplexity across T=1, T=2, T=3 (plus LoopCD omega=0.15)
     - Per-layer (L12..27) top-8 MoE expert routing Jaccard & % experts changed (Pass 1->2, 2->3, 1->3)
  B. Independent 20-problem paired benchmark (10 hard competition math/reasoning + 10 hard Python coding):
     1. Stock Qwen4-35B-A3B (`T=1`)
     2. Published `Looped-Qwen4-35B-A3B` v1.0 (`T=3`, zero `pass_bias`)
     3. Zen 7 (`T=3` + trained `pass_bias[pass_id, layer_id]`)
     4. Zen 7 (`T=3` + trained `pass_bias` + LoopCD `omega=0.15` blending Pass 3 vs Pass 1 logits)

Records exact pass/fail, paired wins/losses/ties vs Stock T=1, avg output tokens, and live Metal tok/s.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm

from dataset_zen7 import EvalProblem, build_eval_benchmark, build_val_examples
from train_zen7_pass_bias import evaluate_val_split, precompute_cached_split
from zen7_runtime import Zen7Qwen4Model

BASE_MODEL_DIR = "/Users/a/.hanzo/models/Qwen4-35B-A3B-3bit-text"
ZEN7_EXPORT_DIR = Path("/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop")
RESULTS_OUT = Path("/Users/a/work/hanzo/hanzoai/zen7/eval_results.json")


@dataclass
class ArmSpec:
    arm_id: str
    label: str
    num_passes: int
    use_pass_bias: bool
    loop_cd_omega: float
    loop_cd_mode: str = "logits"


ARMS: list[ArmSpec] = [
    ArmSpec("stock_t1", "Stock Qwen4-35B-A3B (T=1)", num_passes=1, use_pass_bias=False, loop_cd_omega=0.0),
    ArmSpec("published_t3", "Published Looped-Qwen4 v1.0 (T=3, bias=0)", num_passes=3, use_pass_bias=False, loop_cd_omega=0.0),
    ArmSpec("zen7_t3", "Zen 7 (T=3 + trained pass_bias)", num_passes=3, use_pass_bias=True, loop_cd_omega=0.0),
    ArmSpec("zen7_t3_cd", "Zen 7 (T=3 + pass_bias + LoopCD ω=0.15)", num_passes=3, use_pass_bias=True, loop_cd_omega=0.15, loop_cd_mode="logits"),
]


def parse_final_int(text: str) -> int | None:
    """Strictly extract integer answer from `FINAL_ANSWER: <int>` (or fallback `\\boxed{<int>}`)."""
    # Strip commas inside numbers like 4,053
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    matches = re.findall(r"FINAL_ANSWER\s*[:=]\s*`?([+-]?\d+)`?", cleaned, flags=re.IGNORECASE)
    if matches:
        return int(matches[-1])
    boxed = re.findall(r"\\boxed\{\s*([+-]?\d+)\s*\}", cleaned)
    if boxed:
        return int(boxed[-1])
    ans = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\*?\*?([+-]?\d+)\*?\*?", cleaned, flags=re.IGNORECASE)
    if ans:
        return int(ans[-1])
    return None


def extract_python_code(text: str, func_name: str) -> str | None:
    """Extract Python implementation containing `def <func_name>` from fenced code blocks."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    # Prefer the last block defining func_name
    for blk in reversed(blocks):
        if re.search(rf"\bdef\s+{re.escape(func_name)}\b", blk):
            return blk.strip()
    if blocks:
        return blocks[-1].strip()
    # Fallback: raw code starting from def
    m = re.search(rf"(def\s+{re.escape(func_name)}\b.*)", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


def grade_coding_problem(prob: EvalProblem, response_text: str) -> tuple[bool, str]:
    assert prob.func_name and prob.test_code
    code = extract_python_code(response_text, prob.func_name)
    if not code:
        return False, "no_code_block"

    # Enforce prompt constraints honestly
    if prob.uid == "ev_code_02" and re.search(r"\beval\s*\(", code):
        return False, "disallowed_eval"
    if prob.uid == "ev_code_06" and re.search(r"\bimport\s+re\b|\bfrom\s+re\b", code):
        return False, "disallowed_re_module"

    script = code + "\n\n" + prob.test_code + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:200] if err else f"exit_{proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "timeout_5s"
    except Exception as e:
        return False, f"runner_error:{e}"


def eval_loop_cd_val_nll(
    zen7: Zen7Qwen4Model,
    val_seqs: list[Any],
    pass_bias: mx.array,
    omega: float,
    cd_mode: str,
) -> dict[str, float]:
    """Compute held-out val NLL & PPL for Zen 7 + LoopCD (both logits & hidden modes)."""
    zen7.set_recurrent_trainable_mode(False)
    tot_tok = 0
    sum_nll = 0.0
    for seq in val_seqs:
        w_tok = seq.num_sup_tokens
        tot_tok += w_tok
        x_1 = zen7.workspace_entry(seq.anchor, seq.s_0, pass_id=1)
        s_1, _ = zen7.run_core_pass(x_1, seq.ids, pass_id=1, s_prev=seq.s_0, pass_bias=pass_bias)
        x_2 = zen7.workspace_entry(seq.anchor, s_1, pass_id=2)
        s_2, _ = zen7.run_core_pass(x_2, seq.ids, pass_id=2, s_prev=s_1, pass_bias=pass_bias)
        targets = seq.ids[:, seq.sup_start:]
        if cd_mode == "logits":
            h_t3 = zen7.base.model.hyper_connection_mixer(zen7.run_coda(s_2, seq.ids))
            h_t1 = zen7.base.model.hyper_connection_mixer(zen7.run_coda(seq.s_0, seq.ids))
            l3 = zen7.base.lm_head(h_t3[:, seq.sup_start - 1 : -1]).astype(mx.float32)
            l1 = zen7.base.lm_head(h_t1[:, seq.sup_start - 1 : -1]).astype(mx.float32)
            logits = l3 + omega * (l3 - l1)
        else:
            from zen7_runtime import apply_loop_cd_hidden
            s_cd = apply_loop_cd_hidden(
                s_2, seq.s_0, omega,
                hc_count=zen7.cfg.hc_count,
                rms_match_streams=True,
                rms_mode="per_stream",
            )
            h_cd = zen7.base.model.hyper_connection_mixer(zen7.run_coda(s_cd, seq.ids))
            logits = zen7.base.lm_head(h_cd[:, seq.sup_start - 1 : -1]).astype(mx.float32)
        nll = float(nn.losses.cross_entropy(logits, targets, reduction="mean").item())
        sum_nll += nll * w_tok
        mx.eval(s_1, s_2)
    mean_nll = sum_nll / max(1, tot_tok)
    return {"nll": mean_nll, "ppl": math.exp(mean_nll)}


def main() -> None:
    mx.set_cache_limit(4 * 1024**3)
    print(f"[eval] MLX {mx.__version__} on {mx.default_device()} (cache_limit=4.0 GB)")
    t0 = time.perf_counter()
    base_model, tokenizer = mlx_lm.load(BASE_MODEL_DIR)
    print(f"[eval] Loaded Qwen4-35B-A3B in {time.perf_counter() - t0:.2f}s")

    zen7 = Zen7Qwen4Model(base_model)
    zen7.load_open_channel_adapter(ZEN7_EXPORT_DIR, strict=True)
    pb_trained = zen7.load_pass_bias(ZEN7_EXPORT_DIR / "zen7_pass_bias.safetensors")
    print(
        f"[eval] Loaded exported Zen 7 bundle from {ZEN7_EXPORT_DIR} "
        f"(pass_bias shape={tuple(pb_trained.shape)}, L2={float(mx.sqrt(mx.sum(pb_trained**2)).item()):.4f})"
    )

    # --- PART A: Held-out Val NLL/PPL + Per-Layer Expert Routing Divergence ---
    print("\n" + "=" * 78)
    print("PART A: HELD-OUT VALIDATION NLL / PPL & PER-LAYER EXPERT ROUTING DIVERGENCE")
    print("=" * 78)
    val_examples = build_val_examples()
    val_seqs = precompute_cached_split(zen7, tokenizer, val_examples, "val")

    zero_pb = mx.zeros_like(pb_trained)
    val_pub = evaluate_val_split(zen7, val_seqs, zero_pb, measure_routing=True)
    val_zen7 = evaluate_val_split(zen7, val_seqs, pb_trained, measure_routing=True)
    val_cd_logits = eval_loop_cd_val_nll(zen7, val_seqs, pb_trained, omega=0.15, cd_mode="logits")
    val_cd_hidden = eval_loop_cd_val_nll(zen7, val_seqs, pb_trained, omega=0.15, cd_mode="hidden")

    print(
        f"  Stock T=1                  : NLL={val_pub['nll_t1']:.5f}  PPL={val_pub['ppl_t1']:.4f}"
    )
    print(
        f"  Published v1.0 T=2         : NLL={val_pub['nll_t2']:.5f}  PPL={val_pub['ppl_t2']:.4f}  "
        f"(Δ={val_pub['delta_t2_vs_t1']:+.5f})"
    )
    print(
        f"  Published v1.0 T=3         : NLL={val_pub['nll_t3']:.5f}  PPL={val_pub['ppl_t3']:.4f}  "
        f"(Δ={val_pub['delta_t3_vs_t1']:+.5f}) | "
        f"chg P1->2={val_pub['routing_mean_p1_to_p2_pct_changed']:.2f}%, "
        f"P2->3={val_pub['routing_mean_p2_to_p3_pct_changed']:.2f}%"
    )
    print(
        f"  Zen 7 T=2 (+pass_bias)     : NLL={val_zen7['nll_t2']:.5f}  PPL={val_zen7['ppl_t2']:.4f}  "
        f"(Δ={val_zen7['delta_t2_vs_t1']:+.5f})"
    )
    print(
        f"  Zen 7 T=3 (+pass_bias)     : NLL={val_zen7['nll_t3']:.5f}  PPL={val_zen7['ppl_t3']:.4f}  "
        f"(Δ={val_zen7['delta_t3_vs_t1']:+.5f}) | "
        f"chg P1->2={val_zen7['routing_mean_p1_to_p2_pct_changed']:.2f}%, "
        f"P2->3={val_zen7['routing_mean_p2_to_p3_pct_changed']:.2f}%, "
        f"P1->3={val_zen7['routing_mean_p1_to_p3_pct_changed']:.2f}%"
    )
    print(
        f"  Zen 7 T=3 + LoopCD-logits  : NLL={val_cd_logits['nll']:.5f}  PPL={val_cd_logits['ppl']:.4f}  "
        f"(Δ={val_cd_logits['nll'] - val_pub['nll_t1']:+.5f})"
    )
    print(
        f"  Zen 7 T=3 + LoopCD-hidden  : NLL={val_cd_hidden['nll']:.5f}  PPL={val_cd_hidden['ppl']:.4f}  "
        f"(Δ={val_cd_hidden['nll'] - val_pub['nll_t1']:+.5f})"
    )

    # --- PART B: Independent 20-Problem Paired 4-Arm Benchmark ---
    print("\n" + "=" * 78)
    print("PART B: INDEPENDENT 20-PROBLEM PAIRED 4-ARM BENCHMARK (temp=0.0)")
    print("=" * 78)

    eos_ids = base_model.args.text.eos_token_id
    eos_set = set(eos_ids) if isinstance(eos_ids, list) else {int(eos_ids)}
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_set.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_set.add(int(tokenizer.eos_token_id))
    # Also include <|im_end|> (248046) and <|endoftext|> (248044)
    eos_set.update({248044, 248046})

    problems = build_eval_benchmark()
    max_new_tokens = 1400

    # Warmup Metal shaders once so tok/s measurements are clean
    warm_ids = tokenizer.encode("Hello", add_special_tokens=False)
    _ = zen7.generate_greedy(warm_ids, eos_token_ids=eos_set, max_new_tokens=4, num_passes=3, use_pass_bias=True)

    per_arm_records: dict[str, list[dict[str, Any]]] = {arm.arm_id: [] for arm in ARMS}
    t_bench_start = time.perf_counter()

    for p_idx, prob in enumerate(problems, 1):
        msgs = [{"role": "user", "content": prob.prompt}]
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        print(f"\n--- Problem {p_idx:02d}/20: {prob.uid} ({prob.category}, prompt={len(prompt_ids)} tok) ---")

        for arm in ARMS:
            gen = zen7.generate_greedy(
                prompt_ids,
                eos_token_ids=eos_set,
                max_new_tokens=max_new_tokens,
                num_passes=arm.num_passes,
                loop_cd_omega=arm.loop_cd_omega,
                loop_cd_mode=arm.loop_cd_mode,
                use_pass_bias=arm.use_pass_bias,
            )
            text = tokenizer.decode(gen["token_ids"], skip_special_tokens=True)

            if prob.category in ("math", "reasoning"):
                parsed = parse_final_int(text)
                passed = parsed == prob.expected_int
                detail = f"parsed={parsed} expected={prob.expected_int}"
            else:
                passed, detail = grade_coding_problem(prob, text)

            rec = {
                "uid": prob.uid,
                "category": prob.category,
                "passed": bool(passed),
                "detail": detail,
                "num_tokens": gen["num_tokens"],
                "stop_reason": gen["stop_reason"],
                "prefill_tps": round(gen["prefill_tps"], 2),
                "decode_tps": round(gen["decode_tps"], 2),
                "total_tps": round(gen["total_tps"], 2),
                "wall_sec": round(gen["prefill_sec"] + gen["decode_sec"], 2),
                "response_tail": text[-300:],
            }
            per_arm_records[arm.arm_id].append(rec)
            status = "PASS" if passed else "FAIL"
            print(
                f"  [{arm.arm_id:12s}] {status} | {detail[:48]:48s} | "
                f"tok={gen['num_tokens']:4d} ({gen['stop_reason']:6s}) | "
                f"{gen['decode_tps']:5.1f} tok/s ({rec['wall_sec']:.1f}s)"
            )

        # Save incremental checkpoint after every problem so progress is never lost
        mx.clear_cache()
        _write_results(
            val_pub, val_zen7, val_cd_logits, val_cd_hidden, per_arm_records, problems, t_bench_start
        )

    summary = _write_results(
        val_pub, val_zen7, val_cd_logits, val_cd_hidden, per_arm_records, problems, t_bench_start
    )

    print("\n" + "=" * 78)
    print("FINAL 4-ARM PAIRED VALIDATION SUMMARY")
    print("=" * 78)
    for arm_id, s in summary["arm_summaries"].items():
        print(
            f"  {arm_id:12s} | {s['passed']:2d}/{s['total']} ({s['accuracy_pct']:5.1f}%) | "
            f"Math={s['math_passed']:2d}/10 Code={s['code_passed']:2d}/10 | "
            f"vs Stock: +{s['wins_vs_stock']}/-{s['losses_vs_stock']} (ties={s['ties_vs_stock']}) | "
            f"avg_tok={s['avg_tokens']:6.1f} | decode={s['mean_decode_tps']:5.1f} tok/s"
        )
    print(f"\nSaved full results to {RESULTS_OUT}")


def _write_results(
    val_pub: dict[str, Any],
    val_zen7: dict[str, Any],
    val_cd_logits: dict[str, float],
    val_cd_hidden: dict[str, float],
    per_arm_records: dict[str, list[dict[str, Any]]],
    problems: list[EvalProblem],
    t_bench_start: float,
) -> dict[str, Any]:
    stock_by_uid = {r["uid"]: r["passed"] for r in per_arm_records["stock_t1"]}
    pub_by_uid = {r["uid"]: r["passed"] for r in per_arm_records["published_t3"]}

    arm_summaries: dict[str, Any] = {}
    for arm in ARMS:
        recs = per_arm_records[arm.arm_id]
        n = len(recs)
        passed = sum(1 for r in recs if r["passed"])
        math_recs = [r for r in recs if r["category"] in ("math", "reasoning")]
        code_recs = [r for r in recs if r["category"] == "coding"]
        wins_s = sum(1 for r in recs if r["passed"] and not stock_by_uid.get(r["uid"], False))
        losses_s = sum(1 for r in recs if (not r["passed"]) and stock_by_uid.get(r["uid"], False))
        ties_s = n - wins_s - losses_s
        wins_p = sum(1 for r in recs if r["passed"] and not pub_by_uid.get(r["uid"], False))
        losses_p = sum(1 for r in recs if (not r["passed"]) and pub_by_uid.get(r["uid"], False))
        avg_tok = sum(r["num_tokens"] for r in recs) / max(1, n)
        mean_dec_tps = sum(r["decode_tps"] for r in recs) / max(1, n)
        mean_pre_tps = sum(r["prefill_tps"] for r in recs) / max(1, n)
        arm_summaries[arm.arm_id] = {
            "label": arm.label,
            "total": n,
            "passed": passed,
            "accuracy_pct": round(100.0 * passed / max(1, n), 2),
            "math_passed": sum(1 for r in math_recs if r["passed"]),
            "math_total": len(math_recs),
            "code_passed": sum(1 for r in code_recs if r["passed"]),
            "code_total": len(code_recs),
            "wins_vs_stock": wins_s,
            "losses_vs_stock": losses_s,
            "ties_vs_stock": ties_s,
            "wins_vs_published": wins_p,
            "losses_vs_published": losses_p,
            "avg_tokens": round(avg_tok, 1),
            "mean_decode_tps": round(mean_dec_tps, 2),
            "mean_prefill_tps": round(mean_pre_tps, 2),
        }

    payload = {
        "eval_wall_sec": round(time.perf_counter() - t_bench_start, 1),
        "val_nll_and_routing": {
            "published_v1": val_pub,
            "zen7_trained": val_zen7,
            "zen7_loopcd_logits_015": val_cd_logits,
            "zen7_loopcd_hidden_015": val_cd_hidden,
        },
        "arm_summaries": arm_summaries,
        "per_arm_records": per_arm_records,
        "problem_uids": [p.uid for p in problems],
    }
    RESULTS_OUT.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    main()
