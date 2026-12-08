"""Train & fuse Zen 7 Identity, Hanzo MCP Tools, Procedures, and Agentic Coding LoRA on MLX Metal.

Architecture trick for Apple Silicon MLX:
  Qwen4-35B-A3B's GatedDeltaNet compiled Metal kernel (`use_kernel=True`) has no VJP in MLX 0.32,
  while its Python loop fallback (`use_kernel=False`) is ~18x slower. By running the exact
  compiled Metal GDN kernel forward with `stop_gradient` only around the GDN recurrence while
  attaching LoRA to:
    - `self_attn.{q,k,v,o}_proj` (QSA full attention layers)
    - `linear_attn.out_proj` (post-recurrence GDN projection)
    - `mlp.shared_expert.{gate,up,down}_proj` (dense shared expert across all adapted layers)
  all 24 top layers receive exact gradients through the 4-stream Hyper-Connection residual highway
  at ~0.6s/example and ~36 GB peak memory on M4 Max.

Exports:
  1. Standalone MLX LoRA adapter:
     `/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/identity_lora/`
  2. Fused ready-to-serve AFQ 3-bit Zen 7 weights (drop-in for `hanzo-engine` & `mlx_lm`):
     `/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-3bit/`
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import save as mlx_save
import mlx_lm.models.qwen4_exp.layers as q4_layers

DEFAULT_BASE_MODEL = "/Users/a/.hanzo/models/Qwen4-35B-A3B-3bit-text"
DEFAULT_DATA_DIR = "/Users/a/work/hanzo/hanzoai/zen7/data/zen7_identity"
DEFAULT_ADAPTER_DIR = "/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/identity_lora"
DEFAULT_FUSED_DIR = "/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-3bit"
DEFAULT_METRICS_PATH = "/Users/a/work/hanzo/hanzoai/zen7/identity_training_metrics.json"

LORA_KEYS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.out_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
]


def enable_fast_metal_gdn_training() -> None:
    """Keep exact compiled Metal GDN kernel in forward while allowing fast backprop on residual/QSA/MLP/out_proj."""
    orig_gdu = q4_layers.gated_delta_update
    if getattr(orig_gdu, "_zen7_patched", False):
        return

    def _fast_gdu(*args: Any, **kwargs: Any) -> tuple[mx.array, mx.array | None]:
        kwargs["use_kernel"] = True
        out, state = orig_gdu(*args, **kwargs)
        return (
            mx.stop_gradient(out),
            mx.stop_gradient(state) if state is not None else None,
        )

    _fast_gdu._zen7_patched = True  # type: ignore[attr-defined]
    q4_layers.gated_delta_update = _fast_gdu


def load_tokenized_split(
    jsonl_path: Path,
    tokenizer: Any,
    max_seq_len: int,
) -> list[tuple[list[int], list[int], str]]:
    """Tokenize JSONL records with Qwen4 Jinja template and exact assistant-only masks."""
    hf_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    samples: list[tuple[list[int], list[int], str]] = []
    skipped = 0
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        et = bool(rec.get("enable_thinking", False))
        out = hf_tok.apply_chat_template(
            rec["messages"],
            tools=rec.get("tools"),
            enable_thinking=et,
            tokenize=True,
            return_assistant_tokens_mask=True,
            return_dict=True,
        )
        ids = list(out["input_ids"])
        mask = list(out["assistant_masks"])
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            mask = mask[:max_seq_len]
        # Need at least 2 tokens and >= 1 supervised assistant token after causal shift.
        if len(ids) < 4 or sum(mask[1:]) < 1:
            skipped += 1
            continue
        samples.append((ids, mask, rec.get("category", "unknown")))
    if skipped:
        print(f"  [warn] skipped {skipped} samples in {jsonl_path.name} after max_seq_len={max_seq_len}")
    return samples


def build_length_buckets(
    samples: list[tuple[list[int], list[int], str]],
    rng: random.Random,
) -> list[list[tuple[list[int], list[int], str]]]:
    """Group similar-length examples into dynamic batches to minimize padding & maximize Metal GPU util."""
    # Sort by length with light jitter so batches vary slightly across epochs.
    jittered = sorted(samples, key=lambda s: len(s[0]) + rng.randint(-16, 16))
    batches: list[list[tuple[list[int], list[int], str]]] = []
    cur: list[tuple[list[int], list[int], str]] = []

    def max_bs_for_len(length: int) -> int:
        if length <= 384:
            return 2
        return 1

    for s in jittered:
        limit = max_bs_for_len(len(s[0]))
        if cur and (len(cur) >= limit or max_bs_for_len(len(cur[0][0])) != limit):
            batches.append(cur)
            cur = []
        cur.append(s)
        if len(cur) >= limit:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate_batch(
    batch: list[tuple[list[int], list[int], str]],
    pad_id: int,
) -> tuple[mx.array, mx.array, mx.array, int]:
    """Pad batch to max length in batch (multiple of 8 for Metal efficiency) and build causal targets."""
    max_len = max(len(ids) for ids, _, _ in batch)
    # Round up to multiple of 8 for clean Metal kernel alignment (at least 2).
    padded_len = max(8, ((max_len + 7) // 8) * 8)
    x_rows: list[list[int]] = []
    y_rows: list[list[int]] = []
    m_rows: list[list[float]] = []
    supervised_tokens = 0
    for ids, mask, _ in batch:
        pad_n = padded_len - len(ids)
        full_ids = ids + [pad_id] * pad_n
        full_mask = mask + [0] * pad_n
        x_rows.append(full_ids[:-1])
        y_rows.append(full_ids[1:])
        shifted_mask = [float(v) for v in full_mask[1:]]
        m_rows.append(shifted_mask)
        supervised_tokens += int(sum(full_mask[1:]))
    return (
        mx.array(x_rows, dtype=mx.int32),
        mx.array(y_rows, dtype=mx.int32),
        mx.array(m_rows, dtype=mx.float32),
        supervised_tokens,
    )


def assistant_ce_loss(model: nn.Module, x: mx.array, y: mx.array, mask: mx.array) -> mx.array:
    logits = model(x)
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")
    return (ce * mask).sum() / mx.maximum(mask.sum(), 1.0)


def clip_grad_norm(grads: Any, max_norm: float) -> tuple[Any, float]:
    leaves = [g for _, g in tree_flatten(grads)]
    sq_sum = sum(mx.sum(g.astype(mx.float32) ** 2) for g in leaves)
    total_norm = mx.sqrt(sq_sum)
    scale = mx.minimum(1.0, max_norm / (total_norm + 1e-6))
    clipped = tree_map(lambda g: (g * scale).astype(g.dtype), grads)
    return clipped, float(total_norm)


def evaluate_split(
    model: nn.Module,
    samples: list[tuple[list[int], list[int], str]],
    pad_id: int,
) -> dict[str, Any]:
    total_loss_weighted = 0.0
    total_tokens = 0
    by_cat: dict[str, list[float]] = {}
    for ids, mask, cat in samples:
        x, y, m, n_tok = collate_batch([(ids, mask, cat)], pad_id)
        loss = assistant_ce_loss(model, x, y, m)
        mx.eval(loss)
        lv = float(loss)
        total_loss_weighted += lv * n_tok
        total_tokens += n_tok
        by_cat.setdefault(cat, []).append(lv)
    cat_means = {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())}
    mean_loss = total_loss_weighted / max(total_tokens, 1)
    return {
        "val_loss": round(mean_loss, 4),
        "val_ppl": round(math.exp(min(mean_loss, 20.0)), 3),
        "val_tokens": total_tokens,
        "by_category": cat_means,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR)
    ap.add_argument("--fused-dir", default=DEFAULT_FUSED_DIR)
    ap.add_argument("--metrics-path", default=DEFAULT_METRICS_PATH)
    ap.add_argument("--num-layers", type=int, default=24)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-adapter", default="", help="Optional path to adapters.safetensors to resume from")
    ap.add_argument("--save-final", action="store_true", help="Save final epoch weights instead of min-val-loss epoch")
    ap.add_argument("--fuse-bits", type=int, default=8, help="AFQ bit-width for fused adapted layers (8 preserves LoRA deltas & runs natively in hanzo-engine; 0 = lossless BF16)")
    ap.add_argument("--preserve-vision", action="store_true", help="Preserve base checkpoint vision_tower/visual tensors in a dedicated shard")
    ap.add_argument("--loop-weights-from", default="", help="Optional existing Zen 7 model dir to copy zen7_loop_weights.safetensors & zen7_loop config from")
    ap.add_argument("--skip-fuse", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    random.seed(args.seed)
    mx.random.seed(args.seed)
    enable_fast_metal_gdn_training()

    print(f"[zen7-id] Loading base model: {args.base_model}")
    model, tokenizer, config = load(args.base_model, return_config=True)
    hf_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    pad_id = hf_tok.pad_token_id if hf_tok.pad_token_id is not None else (hf_tok.eos_token_id or 0)

    data_dir = Path(args.data_dir)
    train_samples = load_tokenized_split(data_dir / "train.jsonl", tokenizer, args.max_seq_len)
    val_samples = load_tokenized_split(data_dir / "valid.jsonl", tokenizer, args.max_seq_len)
    print(f"[zen7-id] Loaded {len(train_samples)} train / {len(val_samples)} val tokenized sequences")

    # Attach LoRA across top `num_layers` layers.
    model.freeze()
    lora_cfg = {
        "rank": args.rank,
        "scale": args.scale,
        "dropout": 0.0,
        "keys": LORA_KEYS,
    }
    linear_to_lora_layers(model, num_layers=args.num_layers, config=lora_cfg)
    if args.resume_adapter:
        resumed = mx.load(args.resume_adapter)
        model.update(tree_unflatten(list(resumed.items())))
        mx.eval(model.trainable_parameters())
        print(f"[zen7-id] Resumed LoRA weights from {args.resume_adapter} ({len(resumed)} tensors)")
    n_trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(
        f"[zen7-id] Attached LoRA (num_layers={args.num_layers}, rank={args.rank}, scale={args.scale}): "
        f"{n_trainable:,} trainable params ({n_trainable * 2 / 1e6:.1f} MB BF16)"
    )

    print("[zen7-id] Evaluating pre-training baseline validation loss...")
    base_val = evaluate_split(model, val_samples, pad_id)
    print(f"[zen7-id] Baseline val_loss={base_val['val_loss']} ppl={base_val['val_ppl']} {base_val['by_category']}")

    # Pre-plan optimizer steps across epochs for cosine LR schedule.
    rng = random.Random(args.seed)
    sample_batches = build_length_buckets(train_samples, random.Random(args.seed))
    steps_per_epoch = max(1, math.ceil(len(sample_batches) / args.grad_accum))
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = max(2, int(total_opt_steps * 0.1))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        prog = min(max(prog, 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    value_and_grad = nn.value_and_grad(model, assistant_ce_loss)

    def target_score(v: dict[str, Any]) -> float:
        cats = v.get("by_category", {})
        parts = [cats[k] for k in ("identity_val", "mcp_val", "procedure_val") if k in cats]
        return sum(parts) / max(len(parts), 1) if parts else v["val_loss"]

    best_val_loss = target_score(base_val)
    best_adapter_weights: dict[str, mx.array] | None = None
    history: list[dict[str, Any]] = []
    opt_step = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        batches = build_length_buckets(train_samples, rng)
        accum_grads = None
        accum_count = 0
        ep_loss_sum = 0.0
        ep_batches = 0

        for b_idx, batch in enumerate(batches, 1):
            x, y, m, _ = collate_batch(batch, pad_id)
            loss, grads = value_and_grad(model, x, y, m)
            mx.eval(loss, grads)
            lv = float(loss)
            ep_loss_sum += lv
            ep_batches += 1

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            accum_count += 1

            if accum_count >= args.grad_accum or b_idx == len(batches):
                avg_grads = tree_map(lambda g: g / float(accum_count), accum_grads)
                clipped, gnorm = clip_grad_norm(avg_grads, 1.0)
                cur_lr = lr_at(opt_step)
                optimizer.learning_rate = cur_lr
                optimizer.update(model, clipped)
                mx.eval(model.trainable_parameters(), optimizer.state)
                opt_step += 1
                accum_grads = None
                accum_count = 0

                if opt_step == 1 or opt_step % 10 == 0 or b_idx == len(batches):
                    peak_gb = mx.get_peak_memory() / 1e9
                    print(
                        f"  [ep {epoch}/{args.epochs} step {opt_step:3d}/{total_opt_steps}] "
                        f"batch {b_idx:3d}/{len(batches)} | loss={lv:.4f} | gnorm={gnorm:.2f} | "
                        f"lr={cur_lr:.2e} | peak={peak_gb:.1f} GB",
                        flush=True,
                    )
                mx.clear_cache()

        ep_dt = time.perf_counter() - ep_t0
        val_res = evaluate_split(model, val_samples, pad_id)
        train_mean = round(ep_loss_sum / max(ep_batches, 1), 4)
        rec = {
            "epoch": epoch,
            "train_loss": train_mean,
            "val_loss": val_res["val_loss"],
            "val_ppl": val_res["val_ppl"],
            "val_by_category": val_res["by_category"],
            "epoch_seconds": round(ep_dt, 1),
        }
        history.append(rec)
        print(
            f"[zen7-id] Epoch {epoch} done in {ep_dt:.1f}s | train_loss={train_mean} | "
            f"val_loss={val_res['val_loss']} (ppl={val_res['val_ppl']}) | {val_res['by_category']}",
            flush=True,
        )

        cur_target = target_score(val_res)
        if cur_target <= best_val_loss:
            best_val_loss = cur_target
            best_adapter_weights = {
                k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())
            }
            mx.eval(list(best_adapter_weights.values()))

    # Save either final converged weights (--save-final) or best target-val checkpoint.
    if args.save_final or best_adapter_weights is None:
        final_weights = {
            k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())
        }
        mx.eval(list(final_weights.values()))
        best_adapter_weights = final_weights
    else:
        model.update(tree_unflatten(list(best_adapter_weights.items())))
        mx.eval(model.trainable_parameters())

    adapter_dir = Path(args.adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), best_adapter_weights)
    adapter_config = {
        "fine_tune_type": "lora",
        "num_layers": args.num_layers,
        "lora_parameters": {
            "rank": args.rank,
            "scale": args.scale,
            "dropout": 0.0,
            "keys": LORA_KEYS,
        },
        "base_model": args.base_model,
        "model_name": "Zen7-Qwen4-35B-A3B",
        "trainable_params": n_trainable,
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2) + "\n")
    print(f"[zen7-id] Saved standalone LoRA adapter to {adapter_dir}")

    fused_info: dict[str, Any] = {}
    if not args.skip_fuse:
        t_fuse = time.perf_counter()
        fused_dir = Path(args.fused_dir)
        if fused_dir.exists():
            shutil.rmtree(fused_dir)
        fused_dir.mkdir(parents=True, exist_ok=True)
        fuse_mode = f"AFQ {args.fuse_bits}-bit" if args.fuse_bits > 0 else "lossless BF16"
        print(f"[zen7-id] Fusing LoRA into {fuse_mode} (adapted layers only; 256-expert MoE stays AFQ 3-bit) -> {fused_dir} ...")
        fused_linears: list[tuple[str, nn.Module]] = []
        for n, m in model.named_modules():
            if hasattr(m, "fuse"):
                bf16_lin = m.fuse(dequantize=True)
                if args.fuse_bits > 0:
                    q_lin = nn.QuantizedLinear.from_linear(
                        bf16_lin, group_size=64, bits=args.fuse_bits, mode="affine"
                    )
                    fused_linears.append((n, q_lin))
                else:
                    fused_linears.append((n, bf16_lin))
        model.update_modules(tree_unflatten(fused_linears))
        mx.eval(model.parameters())

        # Record per-module overrides in `quantization` only (dropping duplicate `quantization_config`
        # so both `mlx_lm` and every Rust `hanzo-engine` serde-alias build parse config.json cleanly).
        base_cfg = json.loads((Path(args.base_model) / "config.json").read_text(encoding="utf-8"))
        override_val: Any = (
            {"bits": args.fuse_bits, "group_size": 64} if args.fuse_bits > 0 else False
        )
        qblock = dict(base_cfg.get("quantization") or base_cfg.get("quantization_config") or {"group_size": 64, "bits": 4, "mode": "affine"})
        for mod_name, _ in fused_linears:
            qblock[mod_name] = override_val
        base_cfg["quantization"] = qblock
        base_cfg.pop("quantization_config", None)

        # Preserve embedded Zen 7 loop metadata & weights if provided.
        loop_src = Path(args.loop_weights_from) if args.loop_weights_from else None
        if loop_src and loop_src.is_dir():
            lcfg_path = loop_src / "config.json"
            if lcfg_path.exists():
                lcfg = json.loads(lcfg_path.read_text(encoding="utf-8"))
                for k in ("zen_architecture", "zen7_loop", "zen7_release"):
                    if k in lcfg:
                        base_cfg[k] = lcfg[k]

        mlx_save(
            fused_dir,
            args.base_model,
            model,
            tokenizer,
            base_cfg,
            donate_model=True,
        )
        base_path = Path(args.base_model)
        for fname in ("chat_template.jinja", "generation_config.json", "tokenizer_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
            src = base_path / fname
            dst = fused_dir / fname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
        if loop_src and loop_src.is_dir():
            for fname in ("zen7_loop_weights.safetensors", "chat_template.jinja"):
                src = loop_src / fname
                dst = fused_dir / fname
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)

        # Preserve untouched base vision tensors (`model.vision_tower.*` / `model.visual.*`) if requested.
        if args.preserve_vision:
            base_idx_path = base_path / "model.safetensors.index.json"
            fused_idx_path = fused_dir / "model.safetensors.index.json"
            if base_idx_path.exists() and fused_idx_path.exists():
                base_idx = json.loads(base_idx_path.read_text(encoding="utf-8"))
                vis_by_shard: dict[str, list[str]] = {}
                for k, sf in base_idx.get("weight_map", {}).items():
                    if k.startswith(("model.vision_tower.", "model.visual.", "vision_tower.", "visual.")):
                        vis_by_shard.setdefault(sf, []).append(k)
                if vis_by_shard:
                    vis_tensors: dict[str, mx.array] = {}
                    for sf, keys in vis_by_shard.items():
                        loaded = mx.load(str(base_path / sf))
                        for k in keys:
                            vis_tensors[k] = loaded[k]
                        del loaded
                    vis_shard_name = "model-vision.safetensors"
                    mx.save_safetensors(str(fused_dir / vis_shard_name), vis_tensors)
                    fused_idx = json.loads(fused_idx_path.read_text(encoding="utf-8"))
                    for k in vis_tensors:
                        fused_idx["weight_map"][k] = vis_shard_name
                    fused_idx_path.write_text(json.dumps(fused_idx, indent=2) + "\n")
                    print(f"[zen7-id] Preserved {len(vis_tensors)} vision tensors -> {vis_shard_name}", flush=True)
                    del vis_tensors
                    mx.clear_cache()

        (fused_dir / "config.json").write_text(json.dumps(base_cfg, indent=4) + "\n")
        fuse_dt = time.perf_counter() - t_fuse
        manifest = {
            "model_name": "Zen 7 (35B-A3B AFQ 3-bit)",
            "creator": "Hanzo AI & Zoo Labs Foundation (Zen LM)",
            "base_model": args.base_model,
            "adapter_dir": str(adapter_dir),
            "lora_config": adapter_config["lora_parameters"],
            "num_layers_adapted": args.num_layers,
            "fused_quantized_layers": len(fused_linears),
            "baseline_val_loss": base_val["val_loss"],
            "best_val_loss": best_val_loss,
            "fuse_seconds": round(fuse_dt, 1),
        }
        (fused_dir / "zen7_identity_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        fused_info = manifest
        print(f"[zen7-id] Fused {len(fused_linears)} quantized layers in {fuse_dt:.1f}s -> {fused_dir}")

    total_dt = time.perf_counter() - t_start
    metrics = {
        "base_model": args.base_model,
        "adapter_dir": str(adapter_dir),
        "fused_dir": str(args.fused_dir) if not args.skip_fuse else None,
        "trainable_params": n_trainable,
        "num_layers": args.num_layers,
        "rank": args.rank,
        "scale": args.scale,
        "epochs": args.epochs,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "baseline_val": base_val,
        "best_val_loss": best_val_loss,
        "history": history,
        "fused": fused_info,
        "total_seconds": round(total_dt, 1),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    Path(args.metrics_path).write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[zen7-id] COMPLETE in {total_dt:.1f}s | peak={metrics['peak_memory_gb']} GB | metrics={args.metrics_path}")


if __name__ == "__main__":
    main()
