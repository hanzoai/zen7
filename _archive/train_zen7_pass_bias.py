"""Train Zen 7's 8,192 `pass_bias` parameters (`[2, 16, 256]`) on Apple Silicon MLX Metal GPU.

- Freezes 100% of the 35B base Qwen4-35B-A3B weights (and Open-Channel v4 recurrence weights).
- Precomputes frozen Prelude (`L0..11`, including 10.2B 3-gram PLE) anchors and Pass 0 (`s_0`)
  once per sequence for fast Metal GPU training.
- Optimizes `pass_bias` using `nn.value_and_grad` + `optim.AdamW` with deep supervision
  (`0.35 * CE(T=2) + 0.65 * CE(T=3)`), cosine LR decay, gradient accumulation, and strict
  held-out validation NLL checkpoint selection.
- Runs BOTH:
  1. Primary: Zen 7 (`pass_bias`) on top of published Open-Channel v4 (`default_t3`).
  2. Ablation: Zen 7 Standalone (`pass_bias` only, zero Open-Channel adapter).
- Exports the best validation checkpoint to `/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/`.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm

from dataset_zen7 import SFTExample, build_train_examples, build_val_examples
from zen7_runtime import (
    Zen7Qwen4Model,
    compute_topk_jaccard_divergence,
)

BASE_MODEL_DIR = "/Users/a/.hanzo/models/Qwen4-35B-A3B-3bit-text"
ADAPTER_T3_DIR = "/Users/a/.hanzo/models/Looped-Qwen4-35B-A3B/mlx/default_t3"
EXPORT_DIR = Path("/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop")
METRICS_OUT = Path("/Users/a/work/hanzo/hanzoai/zen7/training_metrics.json")


@dataclass
class CachedSequence:
    uid: str
    ids: mx.array  # [1, S] int32
    sup_start: int  # first assistant token index in ids
    anchor: mx.array  # [1, S, 8192] bf16 (output of L11)
    s_0: mx.array  # [1, S, 8192] bf16 (output of Pass 0 Core L12..27)
    nll_t1: float  # frozen Stock T=1 NLL on assistant tokens
    num_sup_tokens: int


def tokenize_sft_example(tokenizer: Any, ex: SFTExample) -> tuple[list[int], int]:
    """Tokenize `(prompt, response)` using Qwen4's native `enable_thinking=False` chat template."""
    msgs = [{"role": "user", "content": ex.prompt}]
    prefix_text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    resp_ids = tokenizer.encode(ex.response, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    full_ids = prefix_ids + resp_ids + [int(eos_id)]
    return full_ids, len(prefix_ids)


def precompute_cached_split(
    zen7: Zen7Qwen4Model,
    tokenizer: Any,
    examples: list[SFTExample],
    split_name: str,
) -> list[CachedSequence]:
    """Precompute frozen Prelude `anchor`, Pass 0 `s_0`, and Stock `T=1` NLL once per sequence."""
    zen7.set_recurrent_trainable_mode(False)
    cached: list[CachedSequence] = []
    t0 = time.perf_counter()
    for ex in examples:
        full_ids, sup_start = tokenize_sft_example(tokenizer, ex)
        ids = mx.array([full_ids], dtype=mx.int32)
        anchor = zen7.run_prelude(ids)
        s_0, _ = zen7.run_core_pass(anchor, ids, pass_id=0)
        h_coda_1 = zen7.run_coda(s_0, ids)
        h_final_1 = zen7.base.model.hyper_connection_mixer(h_coda_1)
        # Predict ids[sup_start:] from positions sup_start-1 .. S-2
        pred_h = h_final_1[:, sup_start - 1 : -1]
        targets = ids[:, sup_start:]
        logits_1 = zen7.base.lm_head(pred_h).astype(mx.float32)
        nll_1 = float(nn.losses.cross_entropy(logits_1, targets, reduction="mean").item())
        mx.eval(anchor, s_0)
        cached.append(
            CachedSequence(
                uid=ex.uid,
                ids=ids,
                sup_start=sup_start,
                anchor=anchor,
                s_0=s_0,
                nll_t1=nll_1,
                num_sup_tokens=int(targets.shape[1]),
            )
        )
    tot_tok = sum(c.num_sup_tokens for c in cached)
    mean_t1 = sum(c.nll_t1 * c.num_sup_tokens for c in cached) / max(1, tot_tok)
    print(
        f"[precompute:{split_name}] {len(cached)} seqs ({tot_tok} sup tokens) in "
        f"{time.perf_counter() - t0:.1f}s | Stock T=1 NLL={mean_t1:.5f} (PPL={math.exp(mean_t1):.3f})"
    )
    return cached


def evaluate_val_split(
    zen7: Zen7Qwen4Model,
    val_seqs: list[CachedSequence],
    pass_bias: mx.array | None,
    *,
    measure_routing: bool = True,
) -> dict[str, Any]:
    """Evaluate token-weighted held-out validation NLL & PPL at T=1, T=2, T=3,
    plus per-layer top-8 expert routing divergence across passes 1->2, 2->3, 1->3."""
    zen7.set_recurrent_trainable_mode(False)
    tot_tok = 0
    sum_nll_t1 = 0.0
    sum_nll_t2 = 0.0
    sum_nll_t3 = 0.0

    num_core = zen7.cfg.num_core_layers
    # Accumulate per-layer top-8 indices over all val tokens
    layer_topks: list[list[list[mx.array]]] = [[[] for _ in range(num_core)] for _ in range(3)]

    for seq in val_seqs:
        w_tok = seq.num_sup_tokens
        tot_tok += w_tok
        sum_nll_t1 += seq.nll_t1 * w_tok

        if measure_routing:
            _, topk_0 = zen7.run_core_pass(
                seq.anchor, seq.ids, pass_id=0, track_experts=True
            )
            assert topk_0 is not None
            for l_idx in range(num_core):
                layer_topks[0][l_idx].append(topk_0[l_idx][0, seq.sup_start - 1 : -1])

        # Pass 1 (T=2)
        x_1 = zen7.workspace_entry(seq.anchor, seq.s_0, pass_id=1)
        s_1, topk_1 = zen7.run_core_pass(
            x_1,
            seq.ids,
            pass_id=1,
            s_prev=seq.s_0,
            pass_bias=pass_bias,
            track_experts=measure_routing,
        )
        h_coda_2 = zen7.run_coda(s_1, seq.ids)
        h_fin_2 = zen7.base.model.hyper_connection_mixer(h_coda_2)
        logits_2 = zen7.base.lm_head(h_fin_2[:, seq.sup_start - 1 : -1]).astype(mx.float32)
        targets = seq.ids[:, seq.sup_start:]
        nll_2 = float(nn.losses.cross_entropy(logits_2, targets, reduction="mean").item())
        sum_nll_t2 += nll_2 * w_tok

        # Pass 2 (T=3)
        x_2 = zen7.workspace_entry(seq.anchor, s_1, pass_id=2)
        s_2, topk_2 = zen7.run_core_pass(
            x_2,
            seq.ids,
            pass_id=2,
            s_prev=s_1,
            pass_bias=pass_bias,
            track_experts=measure_routing,
        )
        h_coda_3 = zen7.run_coda(s_2, seq.ids)
        h_fin_3 = zen7.base.model.hyper_connection_mixer(h_coda_3)
        logits_3 = zen7.base.lm_head(h_fin_3[:, seq.sup_start - 1 : -1]).astype(mx.float32)
        nll_3 = float(nn.losses.cross_entropy(logits_3, targets, reduction="mean").item())
        sum_nll_t3 += nll_3 * w_tok

        if measure_routing:
            assert topk_1 is not None and topk_2 is not None
            for l_idx in range(num_core):
                layer_topks[1][l_idx].append(topk_1[l_idx][0, seq.sup_start - 1 : -1])
                layer_topks[2][l_idx].append(topk_2[l_idx][0, seq.sup_start - 1 : -1])
        mx.eval(s_1, s_2)

    nll_t1 = sum_nll_t1 / max(1, tot_tok)
    nll_t2 = sum_nll_t2 / max(1, tot_tok)
    nll_t3 = sum_nll_t3 / max(1, tot_tok)

    result: dict[str, Any] = {
        "val_tokens": tot_tok,
        "nll_t1": nll_t1,
        "ppl_t1": math.exp(nll_t1),
        "nll_t2": nll_t2,
        "ppl_t2": math.exp(nll_t2),
        "nll_t3": nll_t3,
        "ppl_t3": math.exp(nll_t3),
        "delta_t2_vs_t1": nll_t2 - nll_t1,
        "delta_t3_vs_t1": nll_t3 - nll_t1,
    }

    if measure_routing:
        per_layer = []
        for l_idx in range(num_core):
            lid = zen7.cfg.core_start + l_idx
            t0_cat = mx.concatenate(layer_topks[0][l_idx], axis=0)
            t1_cat = mx.concatenate(layer_topks[1][l_idx], axis=0)
            t2_cat = mx.concatenate(layer_topks[2][l_idx], axis=0)
            j12, chg12 = compute_topk_jaccard_divergence(t0_cat, t1_cat, zen7.cfg.top_k)
            j23, chg23 = compute_topk_jaccard_divergence(t1_cat, t2_cat, zen7.cfg.top_k)
            j13, chg13 = compute_topk_jaccard_divergence(t0_cat, t2_cat, zen7.cfg.top_k)
            per_layer.append(
                {
                    "layer": lid,
                    "p1_to_p2_jaccard": round(j12, 4),
                    "p1_to_p2_pct_changed": round(chg12, 2),
                    "p2_to_p3_jaccard": round(j23, 4),
                    "p2_to_p3_pct_changed": round(chg23, 2),
                    "p1_to_p3_jaccard": round(j13, 4),
                    "p1_to_p3_pct_changed": round(chg13, 2),
                }
            )
        result["routing_per_layer"] = per_layer
        result["routing_mean_p1_to_p2_pct_changed"] = sum(
            r["p1_to_p2_pct_changed"] for r in per_layer
        ) / len(per_layer)
        result["routing_mean_p2_to_p3_pct_changed"] = sum(
            r["p2_to_p3_pct_changed"] for r in per_layer
        ) / len(per_layer)
        result["routing_mean_p1_to_p3_pct_changed"] = sum(
            r["p1_to_p3_pct_changed"] for r in per_layer
        ) / len(per_layer)
        result["routing_mean_p1_to_p2_jaccard"] = sum(
            r["p1_to_p2_jaccard"] for r in per_layer
        ) / len(per_layer)
        result["routing_mean_p2_to_p3_jaccard"] = sum(
            r["p2_to_p3_jaccard"] for r in per_layer
        ) / len(per_layer)

    return result


def train_pass_bias_run(
    zen7: Zen7Qwen4Model,
    train_seqs: list[CachedSequence],
    val_seqs: list[CachedSequence],
    *,
    run_name: str,
    epochs: int = 5,
    accum_steps: int = 4,
    lr_max: float = 2.5e-2,
    lr_min: float = 2.5e-3,
    weight_decay: float = 0.05,
    t2_weight: float = 0.35,
    t3_weight: float = 0.65,
    max_grad_norm: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Zen 7's 8,192 `pass_bias` parameters via `nn.value_and_grad` + AdamW."""
    print(f"\n{'=' * 78}")
    print(f"TRAINING RUN: {run_name}")
    print(f"{'=' * 78}")

    # Fresh zero initialization of pass_bias -> step 0 is exact Published / Stock baseline
    zen7.router_bias.pass_bias = mx.zeros(
        (zen7.cfg.num_extra_passes, zen7.cfg.num_core_layers, zen7.cfg.num_experts),
        dtype=mx.float32,
    )
    mx.eval(zen7.router_bias.pass_bias)

    # Evaluate step 0 baseline on held-out val
    val_init = evaluate_val_split(zen7, val_seqs, zen7.router_bias.pass_bias, measure_routing=True)
    print(
        f"[step 0 / init] val NLL: T1={val_init['nll_t1']:.5f}, "
        f"T2={val_init['nll_t2']:.5f} ({val_init['delta_t2_vs_t1']:+.5f}), "
        f"T3={val_init['nll_t3']:.5f} ({val_init['delta_t3_vs_t1']:+.5f}) | "
        f"routing chg P1->2={val_init['routing_mean_p1_to_p2_pct_changed']:.2f}%, "
        f"P2->3={val_init['routing_mean_p2_to_p3_pct_changed']:.2f}%"
    )

    total_opt_steps = math.ceil(len(train_seqs) / accum_steps) * epochs
    lr_schedule = optim.cosine_decay(lr_max, total_opt_steps, lr_min)
    optimizer = optim.AdamW(
        learning_rate=lr_schedule, weight_decay=weight_decay, bias_correction=True
    )

    # Loss function taking the nn.Module `zen7.router_bias` so `nn.value_and_grad` tracks its params!
    def seq_loss_fn(router_mod: nn.Module, seq: CachedSequence) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        pb = router_mod.pass_bias
        states = zen7.forward_extra_passes_from_anchor(
            seq.anchor,
            seq.s_0,
            seq.ids,
            pb,
            num_passes=3,
            checkpoint_layers=True,
            return_all_pass_states=True,
        )
        assert isinstance(states, list) and len(states) == 3
        targets = seq.ids[:, seq.sup_start:]

        # Pass 1 (T=2) readout
        h_coda_2 = zen7.run_coda(states[1], seq.ids, checkpoint_layers=True)
        h_fin_2 = zen7.base.model.hyper_connection_mixer(h_coda_2)
        logits_2 = zen7.base.lm_head(h_fin_2[:, seq.sup_start - 1 : -1]).astype(mx.float32)
        ce_t2 = nn.losses.cross_entropy(logits_2, targets, reduction="mean")

        # Pass 2 (T=3) readout
        h_coda_3 = zen7.run_coda(states[2], seq.ids, checkpoint_layers=True)
        h_fin_3 = zen7.base.model.hyper_connection_mixer(h_coda_3)
        logits_3 = zen7.base.lm_head(h_fin_3[:, seq.sup_start - 1 : -1]).astype(mx.float32)
        ce_t3 = nn.losses.cross_entropy(logits_3, targets, reduction="mean")

        total = t2_weight * ce_t2 + t3_weight * ce_t3
        return total, (ce_t2, ce_t3)

    loss_and_grad_fn = nn.value_and_grad(zen7.router_bias, seq_loss_fn)

    best_val_nll_t3 = val_init["nll_t3"]
    best_epoch = 0
    best_pass_bias = mx.array(zen7.router_bias.pass_bias)
    best_val_metrics = val_init

    step_logs: list[dict[str, Any]] = []
    epoch_logs: list[dict[str, Any]] = [
        {"epoch": 0, "opt_step": 0, **{k: v for k, v in val_init.items() if k != "routing_per_layer"}}
    ]

    # Deterministic shuffling per epoch
    import random
    rng = random.Random(seed)
    opt_step = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        zen7.set_recurrent_trainable_mode(True)
        order = list(range(len(train_seqs)))
        rng.shuffle(order)

        grad_accum: mx.array | None = None
        acc_count = 0
        acc_loss = 0.0
        acc_t2 = 0.0
        acc_t3 = 0.0
        t_step_start = time.perf_counter()

        for idx_pos, seq_idx in enumerate(order):
            seq = train_seqs[seq_idx]
            (loss_val, (ce2, ce3)), grads = loss_and_grad_fn(zen7.router_bias, seq)
            g_pb = grads["pass_bias"]
            mx.eval(loss_val, ce2, ce3, g_pb)

            acc_loss += float(loss_val.item())
            acc_t2 += float(ce2.item())
            acc_t3 += float(ce3.item())
            grad_accum = g_pb if grad_accum is None else (grad_accum + g_pb)
            mx.eval(grad_accum)
            del loss_val, ce2, ce3, grads, g_pb
            mx.clear_cache()
            acc_count += 1

            is_last = idx_pos == len(order) - 1
            if acc_count == accum_steps or is_last:
                g_mean = grad_accum / float(acc_count)
                g_norm = float(mx.sqrt(mx.sum(g_mean * g_mean)).item())
                if g_norm > max_grad_norm and g_norm > 0.0:
                    g_mean = g_mean * (max_grad_norm / g_norm)

                optimizer.update(zen7.router_bias, {"pass_bias": g_mean})
                mx.eval(zen7.router_bias.parameters(), optimizer.state)
                opt_step += 1

                pb = zen7.router_bias.pass_bias
                pb_l2 = float(mx.sqrt(mx.sum(pb * pb)).item())
                pb_max = float(mx.max(mx.abs(pb)).item())
                pb_p1_l2 = float(mx.sqrt(mx.sum(pb[0] * pb[0])).item())
                pb_p2_l2 = float(mx.sqrt(mx.sum(pb[1] * pb[1])).item())
                cur_lr = float(optimizer.learning_rate.item()) if hasattr(optimizer.learning_rate, "item") else float(optimizer.learning_rate)
                dt = time.perf_counter() - t_step_start

                row = {
                    "epoch": epoch,
                    "opt_step": opt_step,
                    "train_loss": round(acc_loss / acc_count, 5),
                    "train_ce_t2": round(acc_t2 / acc_count, 5),
                    "train_ce_t3": round(acc_t3 / acc_count, 5),
                    "grad_norm": round(g_norm, 5),
                    "lr": round(cur_lr, 6),
                    "pb_l2": round(pb_l2, 4),
                    "pb_max": round(pb_max, 4),
                    "pb_p1_l2": round(pb_p1_l2, 4),
                    "pb_p2_l2": round(pb_p2_l2, 4),
                    "active_gb": round(mx.get_active_memory() / 1e9, 2),
                    "step_sec": round(dt, 2),
                }
                step_logs.append(row)
                print(
                    f"  [ep {epoch}/{epochs} step {opt_step:02d}] "
                    f"loss={row['train_loss']:.5f} (T2={row['train_ce_t2']:.5f}, T3={row['train_ce_t3']:.5f}) | "
                    f"g_norm={row['grad_norm']:.4f} lr={row['lr']:.5f} | "
                    f"pb_L2={row['pb_l2']:.3f} (P1={row['pb_p1_l2']:.3f}, P2={row['pb_p2_l2']:.3f}) "
                    f"pb_max={row['pb_max']:.4f} | mem={row['active_gb']:.1f}GB ({row['step_sec']:.1f}s)"
                )

                grad_accum = None
                mx.clear_cache()
                acc_count = 0
                acc_loss = 0.0
                acc_t2 = 0.0
                acc_t3 = 0.0
                t_step_start = time.perf_counter()

        # Held-out validation at end of each epoch
        val_m = evaluate_val_split(zen7, val_seqs, zen7.router_bias.pass_bias, measure_routing=True)
        improved = val_m["nll_t3"] < best_val_nll_t3
        if improved:
            best_val_nll_t3 = val_m["nll_t3"]
            best_epoch = epoch
            best_pass_bias = mx.array(zen7.router_bias.pass_bias)
            mx.eval(best_pass_bias)
            best_val_metrics = val_m

        epoch_logs.append(
            {
                "epoch": epoch,
                "opt_step": opt_step,
                "improved": improved,
                **{k: v for k, v in val_m.items() if k != "routing_per_layer"},
            }
        )
        star = " *BEST*" if improved else ""
        print(
            f"[epoch {epoch} VAL] T1={val_m['nll_t1']:.5f} | "
            f"T2={val_m['nll_t2']:.5f} ({val_m['delta_t2_vs_t1']:+.5f}) | "
            f"T3={val_m['nll_t3']:.5f} ({val_m['delta_t3_vs_t1']:+.5f}, PPL={val_m['ppl_t3']:.3f}) | "
            f"routing chg P1->2={val_m['routing_mean_p1_to_p2_pct_changed']:.2f}%, "
            f"P2->3={val_m['routing_mean_p2_to_p3_pct_changed']:.2f}%, "
            f"P1->3={val_m['routing_mean_p1_to_p3_pct_changed']:.2f}%{star}"
        )

    zen7.set_recurrent_trainable_mode(False)
    total_sec = time.perf_counter() - t_train_start

    # Compute final pass_bias norms of best checkpoint
    pb_best_l2 = float(mx.sqrt(mx.sum(best_pass_bias * best_pass_bias)).item())
    pb_best_max = float(mx.max(mx.abs(best_pass_bias)).item())
    pb_best_p1_l2 = float(mx.sqrt(mx.sum(best_pass_bias[0] * best_pass_bias[0])).item())
    pb_best_p2_l2 = float(mx.sqrt(mx.sum(best_pass_bias[1] * best_pass_bias[1])).item())
    pb_cosine = float(
        (
            mx.sum(best_pass_bias[0] * best_pass_bias[1])
            / (mx.sqrt(mx.sum(best_pass_bias[0] ** 2)) * mx.sqrt(mx.sum(best_pass_bias[1] ** 2)) + 1e-12)
        ).item()
    )

    return {
        "run_name": run_name,
        "train_sec": round(total_sec, 1),
        "best_epoch": best_epoch,
        "best_pass_bias": best_pass_bias,
        "best_pb_stats": {
            "l2_norm": round(pb_best_l2, 4),
            "max_abs": round(pb_best_max, 4),
            "pass1_l2_norm": round(pb_best_p1_l2, 4),
            "pass2_l2_norm": round(pb_best_p2_l2, 4),
            "pass1_vs_pass2_cosine": round(pb_cosine, 4),
        },
        "init_val": val_init,
        "best_val": best_val_metrics,
        "step_logs": step_logs,
        "epoch_logs": epoch_logs,
    }


def main() -> None:
    mx.set_cache_limit(2 * 1024**3)
    print(f"[train] MLX {mx.__version__} on {mx.default_device()} (cache_limit=2.0 GB)")
    t0 = time.perf_counter()
    base_model, tokenizer = mlx_lm.load(BASE_MODEL_DIR)
    print(f"[train] Loaded Qwen4-35B-A3B in {time.perf_counter() - t0:.2f}s")

    zen7 = Zen7Qwen4Model(base_model)
    zen7.load_open_channel_adapter(ADAPTER_T3_DIR, strict=True)

    train_examples = build_train_examples()
    val_examples = build_val_examples()

    train_seqs = precompute_cached_split(zen7, tokenizer, train_examples, "train")
    val_seqs = precompute_cached_split(zen7, tokenizer, val_examples, "val")
    mx.clear_cache()

    # 1. Primary Run: Zen 7 pass_bias on top of Published Open-Channel v4 (default_t3)
    primary_res = train_pass_bias_run(
        zen7,
        train_seqs,
        val_seqs,
        run_name="Zen7_OpenChannel_v4_Plus_PassBias",
        epochs=4,
        accum_steps=4,
        lr_max=4e-3,
        lr_min=4e-4,
        weight_decay=0.05,
        t2_weight=0.35,
        t3_weight=0.65,
        seed=42,
    )
    mx.clear_cache()

    # 2. Ablation Run: Standalone pass_bias (zero Open-Channel adapter)
    zen7.clear_open_channel_adapter()
    standalone_res = train_pass_bias_run(
        zen7,
        train_seqs,
        val_seqs,
        run_name="Zen7_Standalone_PassBias_Only",
        epochs=3,
        accum_steps=4,
        lr_max=4e-3,
        lr_min=4e-4,
        weight_decay=0.05,
        t2_weight=0.35,
        t3_weight=0.65,
        seed=42,
    )
    mx.clear_cache()

    # Reload Open-Channel v4 + best primary pass_bias and export to /Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/
    zen7.load_open_channel_adapter(ADAPTER_T3_DIR, strict=True)
    zen7.router_bias.pass_bias = primary_res["best_pass_bias"]
    zen7.set_pass_bias_enabled(True)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    pb_file = EXPORT_DIR / "zen7_pass_bias.safetensors"
    zen7.save_pass_bias(pb_file)

    # Bundle Open-Channel v4 adapter files alongside zen7_pass_bias.safetensors
    shutil.copy2(Path(ADAPTER_T3_DIR) / "loop_adapter_mlx.safetensors", EXPORT_DIR / "loop_adapter_mlx.safetensors")
    shutil.copy2(Path(ADAPTER_T3_DIR) / "loop_adapter_mlx.json", EXPORT_DIR / "loop_adapter_mlx.json")

    config_payload = {
        "architecture": "Zen7-Qwen4-35B-A3B-Loop",
        "base_model": BASE_MODEL_DIR,
        "open_channel_adapter_file": "loop_adapter_mlx.safetensors",
        "open_channel_meta_file": "loop_adapter_mlx.json",
        "pass_bias_file": "zen7_pass_bias.safetensors",
        "pass_bias_shape": [2, 16, 256],
        "pass_bias_dtype": "float32",
        "pass_bias_params": 8192,
        "num_passes": 3,
        "core_start": 12,
        "core_end": 28,
        "num_experts": 256,
        "top_k": 8,
        "mixer_layers": [15, 19, 23, 27],
        "mixer_source": "core_exit",
        "s_hat_mode": "rms_match",
        "delta_rms_match": True,
        "training_summary": {
            "train_sequences": len(train_seqs),
            "val_sequences": len(val_seqs),
            "train_sup_tokens": sum(s.num_sup_tokens for s in train_seqs),
            "val_sup_tokens": sum(s.num_sup_tokens for s in val_seqs),
            "primary_best_epoch": primary_res["best_epoch"],
            "primary_train_sec": primary_res["train_sec"],
            "primary_pass_bias_stats": primary_res["best_pb_stats"],
            "val_nll_stock_t1": round(primary_res["init_val"]["nll_t1"], 5),
            "val_nll_published_t2": round(primary_res["init_val"]["nll_t2"], 5),
            "val_nll_published_t3": round(primary_res["init_val"]["nll_t3"], 5),
            "val_nll_zen7_t2": round(primary_res["best_val"]["nll_t2"], 5),
            "val_nll_zen7_t3": round(primary_res["best_val"]["nll_t3"], 5),
            "val_ppl_stock_t1": round(primary_res["init_val"]["ppl_t1"], 4),
            "val_ppl_published_t3": round(primary_res["init_val"]["ppl_t3"], 4),
            "val_ppl_zen7_t3": round(primary_res["best_val"]["ppl_t3"], 4),
            "routing_published_p1_to_p2_pct_changed": round(
                primary_res["init_val"]["routing_mean_p1_to_p2_pct_changed"], 2
            ),
            "routing_published_p2_to_p3_pct_changed": round(
                primary_res["init_val"]["routing_mean_p2_to_p3_pct_changed"], 2
            ),
            "routing_zen7_p1_to_p2_pct_changed": round(
                primary_res["best_val"]["routing_mean_p1_to_p2_pct_changed"], 2
            ),
            "routing_zen7_p2_to_p3_pct_changed": round(
                primary_res["best_val"]["routing_mean_p2_to_p3_pct_changed"], 2
            ),
            "routing_zen7_p1_to_p3_pct_changed": round(
                primary_res["best_val"]["routing_mean_p1_to_p3_pct_changed"], 2
            ),
            "standalone_ablation": {
                "best_epoch": standalone_res["best_epoch"],
                "val_nll_t1": round(standalone_res["init_val"]["nll_t1"], 5),
                "val_nll_t2": round(standalone_res["best_val"]["nll_t2"], 5),
                "val_nll_t3": round(standalone_res["best_val"]["nll_t3"], 5),
                "pass_bias_stats": standalone_res["best_pb_stats"],
                "routing_p1_to_p2_pct_changed": round(
                    standalone_res["best_val"]["routing_mean_p1_to_p2_pct_changed"], 2
                ),
                "routing_p2_to_p3_pct_changed": round(
                    standalone_res["best_val"]["routing_mean_p2_to_p3_pct_changed"], 2
                ),
            },
        },
    }
    (EXPORT_DIR / "zen7_loop_config.json").write_text(json.dumps(config_payload, indent=2) + "\n")

    # Strip non-JSON mx.array before writing full training_metrics.json
    metrics_dump = {
        "primary": {k: v for k, v in primary_res.items() if k != "best_pass_bias"},
        "standalone": {k: v for k, v in standalone_res.items() if k != "best_pass_bias"},
        "export_dir": str(EXPORT_DIR),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    METRICS_OUT.write_text(json.dumps(metrics_dump, indent=2) + "\n")

    print("\n" + "=" * 78)
    print(f"EXPORTED BEST CHECKPOINT TO: {EXPORT_DIR}")
    print(f"SAVED FULL TRAINING METRICS TO: {METRICS_OUT}")
    print(f"Peak Metal GPU memory: {mx.get_peak_memory()/1e9:.2f} GB")
    print("=" * 78)


if __name__ == "__main__":
    main()
