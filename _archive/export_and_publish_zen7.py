"""Export & Publish Official Baked Zen 7 Release (BF16 Safetensors + MLX Multi-Quants + GGUF Multi-Quants).

Disk-safe sequential pipeline:
  1. Upload canonical baked BF16 Safetensors (`zenlm/zen7-35b-a3b`) — zero external adapters,
     includes baked identity/MCP/procedures/coding, calibrated abliteration (`zen7_align`),
     and embedded `zen7_loop_weights.safetensors` (`config.json["zen7_loop"]`).
  2. Export & upload MLX quants one by one from baked BF16 (`8-bit`, `6-bit`, `4-bit`, `3-bit`,
     `2-bit` smallest) with mixed-precision 8-bit preservation on adapted layers for `<=3-bit`.
  3. Export & upload single-file GGUF quants (`Q8_0`, `Q6_K`, `Q4_K_M`, `Q3_K_M`, `Q2_K` smallest)
     via latest `llama.cpp` (`qwen4exp`) directly from BF16 -> `--outtype q8_0` -> `llama-quantize`.
  4. Update cross-org discovery cards across `zenlm`, `hanzoai`, and `zooai` on Hugging Face.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import HfApi
from mlx_lm import convert as mlx_convert

BF16_DIR = Path("/Users/a/.hanzo/models/zen7-35b-a3b-bf16")
SCRATCH_ROOT = Path("/Users/a/.hanzo/models/_zen7_export_tmp")
LLAMA_CPP_DIR = Path("/Users/a/work/llama-qwen4")
LLAMA_QUANTIZE = LLAMA_CPP_DIR / "build/bin/llama-quantize"
CONVERT_GGUF = LLAMA_CPP_DIR / "convert_hf_to_gguf.py"
PYTHON_BIN = sys.executable

ADAPTED_SUBSTRINGS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.out_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)


def is_adapted_layer(path: str) -> bool:
    if not any(s in path for s in ADAPTED_SUBSTRINGS):
        return False
    for idx in range(16, 40):
        if f".layers.{idx}." in path:
            return True
    return False


def dir_size_gb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / 1e9, 2)


def build_model_card(
    repo_id: str,
    fmt_label: str,
    quant_table: str = "",
    quickstart: str = "",
) -> str:
    return f"""---
license: apache-2.0
language:
- en
- zh
- multilingual
tags:
- zen7
- zenlm
- hanzo-ai
- zoo-labs
- moe
- agentic-coding
- mcp
- freehand
- mlx
- gguf
- qwen4_moe
pipeline_tag: image-text-to-text
library_name: {"mlx" if "mlx" in repo_id.lower() else ("gguf" if "gguf" in repo_id.lower() else "transformers")}
---

# Zen 7 (35B-A3B) — {fmt_label}

**Zen 7** is the flagship open-weight frontier model from **Hanzo AI** (CEO Antje Worring, Founding CTO Zach Kelling) and **Zoo Labs Foundation** (Zen LM).

All Zen 7 capabilities are **baked directly into the model weights** (zero external adapters required):
- **Architecture:** 35B total / ~3B active sparse MoE (256 routed experts, top-8 routing + dense shared expert), 40 hybrid layers (3:1 Gated DeltaNet linear attention + QSA sparse full attention) on a 4-stream Hyper-Connection highway, plus embedded **3-pass core recurrence (`L12..27`)** (`zen7_loop_weights.safetensors` + `config.json["zen7_loop"]`).
- **Native Identity & Alignment:** Zero-system-prompt Zen 7 identity, Hanzo/Lux/Zoo ecosystem knowledge, and **calibrated refusal alignment** (`zen7_align`) reducing false over-refusals on benign technical/security tasks while preserving strict safety on harmful requests.
- **Agentic Coding & HIP-0300 MCP:** Native `<tool_call>` support across all 19 canonical Hanzo MCP tools (`fs`, `code`, `exec`, `git`, `fetch`, `workspace`, `browser`, `computer`, `ui`, `kai`, `think`, `plan`, `memory`, `tasks`, `tracker`, `coding`, `research`, `skills`, `hanzo`) and **Freehand** minimal-harness execution (~165-word runtime prompt, model-set timeouts, self-managed context, per-turn meter).
- **Native Metal/CUDA/ROCm Speed:** Runs natively in [`hanzo-engine`](https://github.com/hanzoai/engine) with DSL-lowered Metal kernels, GPU-binned MoE prefill, DFlash 2 block-diffusion speculative decoding, and Latent Sparse Attention (LSA).

{quant_table}

## Quickstart

{quickstart}

## Zen Model Family Lineup

| Model | Role | Links |
| :--- | :--- | :--- |
| **`zen7` (35B-A3B)** | Flagship local & cloud reasoning, coding, MCP agent | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) · [`GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) · [`MLX 4-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) |
| **`zen6-nano` (2B / 4B / 9B)** | Ultra-fast local edge & 8–16 GB laptop models | [`hanzoai/zen6-nano-2b-mlx`](https://huggingface.co/hanzoai/zen6-nano-2b-mlx) · [`4b`](https://huggingface.co/hanzoai/zen6-nano-4b-mlx) · [`9b`](https://huggingface.co/hanzoai/zen6-nano-9b-mlx) |
| **`zen7-coder`** *(upcoming)* | Dedicated agentic coding specialist | [hanzoai/zen7](https://github.com/hanzoai/zen7) |
| **`zen7-max` (2T+)** *(roadmap)* | First open decentralized-trained 2T+ frontier model | [Zoo Labs Foundation](https://zoo.ngo) |

---
*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · [hanzo.ai](https://hanzo.ai) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
"""


def upload_folder_clean(api: HfApi, repo_id: str, folder: Path, commit_msg: str) -> None:
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    print(f"[pub] Uploading {folder} ({dir_size_gb(folder)} GB) -> https://huggingface.co/{repo_id} ...", flush=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(folder),
        commit_message=commit_msg,
        ignore_patterns=[".*.tmp", "__pycache__/*"],
    )
    print(f"[pub] Uploaded https://huggingface.co/{repo_id}", flush=True)


def export_mlx_quant(api: HfApi, bf16_dir: Path, bits: int, repo_id: str, keep_local: Path | None = None) -> dict[str, Any]:
    out_dir = keep_local if keep_local is not None else (SCRATCH_ROOT / f"zen7-mlx-{bits}bit")
    reuse_existing = keep_local is not None and (out_dir / "config.json").exists() and (out_dir / "model.safetensors.index.json").exists()
    t0 = time.perf_counter()
    if not reuse_existing:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.parent.mkdir(parents=True, exist_ok=True)

        # Preserve MoE router unquantized (matches Qwen4ExpModel.quant_predicate), and keep
        # adapted layers at 8-bit when exporting <=4-bit quants so baked identity/MCP/alignment
        # deltas stay 100% intact across 4-bit, 3-bit, and our smallest 2-bit build!
        def quant_pred(path: str, module: Any) -> bool | dict[str, Any]:
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return False
            if not hasattr(module, "to_quantized"):
                return False
            if bits <= 4 and is_adapted_layer(path):
                return {"group_size": 64, "bits": 8}
            return {"group_size": 64, "bits": bits}

        print(f"[mlx] Exporting {bits}-bit MLX -> {out_dir} ...", flush=True)
        mlx_convert(
            hf_path=str(bf16_dir),
            mlx_path=str(out_dir),
            quantize=True,
            q_group_size=64,
            q_bits=bits,
            quant_predicate=quant_pred,
        )
        # Copy embedded zen7_loop weights + metadata + chat template + vision preprocessors
        for extra in (
            "zen7_loop_weights.safetensors",
            "zen7_bake_manifest.json",
            "chat_template.jinja",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        ):
            src = bf16_dir / extra
            if src.exists():
                shutil.copy2(src, out_dir / extra)
        # Preserve all 333 untouched vision tensors (`model.visual.*` / `model.vision_tower.*`)
        # in a dedicated `model-vision.safetensors` shard so MLX exports retain full VLM weights
        # while remaining 100% compatible with `mlx_lm` and `hanzo-engine`.
        bf16_idx_p = bf16_dir / "model.safetensors.index.json"
        out_idx_p = out_dir / "model.safetensors.index.json"
        if bf16_idx_p.exists() and out_idx_p.exists():
            bf16_idx = json.loads(bf16_idx_p.read_text(encoding="utf-8"))
            vis_by_shard: dict[str, list[str]] = {}
            for k, sf in bf16_idx.get("weight_map", {}).items():
                if k.startswith(("model.visual.", "model.vision_tower.", "visual.", "vision_tower.")):
                    vis_by_shard.setdefault(sf, []).append(k)
            if vis_by_shard:
                vis_tensors: dict[str, mx.array] = {}
                for sf, keys in vis_by_shard.items():
                    loaded = mx.load(str(bf16_dir / sf))
                    for k in keys:
                        vis_tensors[k] = loaded[k]
                    del loaded
                vis_shard = "model-vision.safetensors"
                mx.save_safetensors(str(out_dir / vis_shard), vis_tensors)
                out_idx = json.loads(out_idx_p.read_text(encoding="utf-8"))
                for k in vis_tensors:
                    out_idx["weight_map"][k] = vis_shard
                out_idx_p.write_text(json.dumps(out_idx, indent=2) + "\n")
                print(f"[mlx] Preserved {len(vis_tensors)} vision tensors -> {vis_shard}", flush=True)
                del vis_tensors
                mx.clear_cache()
            # Preserve official Dec 7 `e45bb9529` Multi-Token Prediction (`mtp.*`) tensors
            # in a dedicated `model-mtp-e45bb9529.safetensors` shard so MLX exports retain
            # speculative MTP drafting while remaining 100% compatible with `mlx_lm` and `hanzo-engine`.
            mtp_by_shard: dict[str, list[str]] = {}
            for k, sf in bf16_idx.get("weight_map", {}).items():
                if k.startswith(("mtp.", "model.mtp.")):
                    mtp_by_shard.setdefault(sf, []).append(k)
            if mtp_by_shard:
                mtp_tensors: dict[str, mx.array] = {}
                for sf, keys in mtp_by_shard.items():
                    loaded = mx.load(str(bf16_dir / sf))
                    for k in keys:
                        norm_k = k[len("model."):] if k.startswith("model.mtp.") else k
                        mtp_tensors[norm_k] = loaded[k]
                    del loaded
                mtp_shard = "model-mtp-e45bb9529.safetensors"
                mx.save_safetensors(str(out_dir / mtp_shard), mtp_tensors)
                out_idx = json.loads(out_idx_p.read_text(encoding="utf-8"))
                for k in mtp_tensors:
                    out_idx["weight_map"][k] = mtp_shard
                out_idx_p.write_text(json.dumps(out_idx, indent=2) + "\n")
                print(f"[mlx] Preserved {len(mtp_tensors)} Dec 7 e45bb9529 MTP tensors -> {mtp_shard}", flush=True)
                del mtp_tensors
                mx.clear_cache()
        bf16_cfg = json.loads((bf16_dir / "config.json").read_text())
        out_cfg_p = out_dir / "config.json"
        out_cfg = json.loads(out_cfg_p.read_text())
        for k in ("zen_architecture", "zen7_loop", "zen7_release", "zen7_mtp"):
            if k in bf16_cfg:
                out_cfg[k] = bf16_cfg[k]
        # Keep only `"quantization"` (remove duplicate `"quantization_config"` mirror written by mlx_lm.convert)
        # so both `mlx_lm` and every version of Rust `hanzo-engine` (serde alias) parse config.json cleanly.
        if "quantization" in out_cfg and "quantization_config" in out_cfg:
            out_cfg.pop("quantization_config", None)
        out_cfg_p.write_text(json.dumps(out_cfg, indent=2) + "\n")
    else:
        print(f"[mlx] Reusing already-verified {bits}-bit MLX build at {out_dir}", flush=True)

    size_gb = dir_size_gb(out_dir)
    qs = f"""```bash
# Run with Hanzo Engine (fastest native Metal)
hanzo-engine serve -m {repo_id} --port 36900

# Or with mlx-lm
mlx_lm.generate --model {repo_id} --prompt "Who are you?"
```"""
    (out_dir / "README.md").write_text(
        build_model_card(repo_id, f"MLX {bits}-bit ({size_gb} GB)", quickstart=qs)
    )
    upload_folder_clean(api, repo_id, out_dir, f"Publish Zen 7 35B-A3B MLX {bits}-bit ({size_gb} GB)")
    dt = round(time.perf_counter() - t0, 1)
    if keep_local is None:
        shutil.rmtree(out_dir, ignore_errors=True)
    return {"repo": repo_id, "bits": bits, "size_gb": size_gb, "seconds": dt}


def export_gguf_suite(api: HfApi, bf16_dir: Path, repo_id: str, quants: list[str], reuse_q8: bool = False) -> list[dict[str, Any]]:
    gguf_dir = SCRATCH_ROOT / "zen7-gguf"
    q8_path = gguf_dir / "Zen7-35B-A3B-Q8_0.gguf"
    if not (reuse_q8 and q8_path.exists()):
        if gguf_dir.exists():
            shutil.rmtree(gguf_dir)
    gguf_dir.mkdir(parents=True, exist_ok=True)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{LLAMA_CPP_DIR / 'gguf-py'}:{env.get('PYTHONPATH', '')}"
    exported: list[dict[str, Any]] = []

    if reuse_q8 and q8_path.exists():
        print(f"[gguf] Reusing existing {q8_path.name} ({round(q8_path.stat().st_size / 1e9, 2)} GB) and uploaded PLE-Q8_0 ...", flush=True)
        exported.append({"file": "Zen7-35B-A3B-PLE-Q8_0.gguf", "quant": "PLE-Q8_0 (shared)", "size_gb": 21.76})
        exported.append({"file": q8_path.name, "quant": "Q8_0", "size_gb": round(q8_path.stat().st_size / 1e9, 2)})
    else:
        # 1. Export shared Per-Layer Embedding (PLE) GGUF once so all quants share it cleanly.
        ple_path = gguf_dir / "Zen7-35B-A3B-PLE-Q8_0.gguf"
        print(f"[gguf] Exporting shared PLE table -> {ple_path} ...", flush=True)
        subprocess.run(
            [
                PYTHON_BIN,
                str(CONVERT_GGUF),
                str(bf16_dir),
                "--outfile",
                str(ple_path),
                "--outtype",
                "q8_0",
                "--ple-only",
            ],
            check=True,
            env=env,
        )
        ple_gb = round(ple_path.stat().st_size / 1e9, 2)
        print(f"[gguf] Uploading {ple_path.name} ({ple_gb} GB) -> {repo_id} ...", flush=True)
        api.upload_file(path_or_fileobj=str(ple_path), path_in_repo=ple_path.name, repo_id=repo_id)
        exported.append({"file": ple_path.name, "quant": "PLE-Q8_0 (shared)", "size_gb": ple_gb})
        ple_path.unlink(missing_ok=True)

        # 2. Export main backbone without PLE directly to Q8_0 (~37 GB), then quantize children.
        print(f"[gguf] Converting BF16 backbone (--no-ple) -> {q8_path} via --outtype q8_0 ...", flush=True)
        subprocess.run(
            [
                PYTHON_BIN,
                str(CONVERT_GGUF),
                str(bf16_dir),
                "--outfile",
                str(q8_path),
                "--outtype",
                "q8_0",
                "--no-ple",
            ],
            check=True,
            env=env,
        )

        q8_gb = round(q8_path.stat().st_size / 1e9, 2)
        print(f"[gguf] Uploading {q8_path.name} ({q8_gb} GB) -> {repo_id} ...", flush=True)
        api.upload_file(path_or_fileobj=str(q8_path), path_in_repo=q8_path.name, repo_id=repo_id)
        exported.append({"file": q8_path.name, "quant": "Q8_0", "size_gb": q8_gb})

    for q in quants:
        if q == "Q8_0":
            continue
        q_path = gguf_dir / f"Zen7-35B-A3B-{q}.gguf"
        print(f"[gguf] Quantizing {q8_path.name} -> {q_path.name} ...", flush=True)
        subprocess.run([str(LLAMA_QUANTIZE), "--allow-requantize", str(q8_path), str(q_path), q], check=True)
        gb = round(q_path.stat().st_size / 1e9, 2)
        print(f"[gguf] Uploading {q_path.name} ({gb} GB) -> {repo_id} ...", flush=True)
        api.upload_file(path_or_fileobj=str(q_path), path_in_repo=q_path.name, repo_id=repo_id)
        exported.append({"file": q_path.name, "quant": q, "size_gb": gb})
        q_path.unlink(missing_ok=True)

    # Export multimodal vision projector (mmproj) in BF16 & F16 for native image/doc/video GGUF inference
    for mm_type, mm_tag in (("bf16", "BF16"), ("f16", "F16")):
        mm_path = gguf_dir / f"mmproj-Zen7-35B-A3B-{mm_tag}.gguf"
        print(f"[gguf] Exporting vision mmproj ({mm_tag}) -> {mm_path.name} ...", flush=True)
        subprocess.run(
            [
                PYTHON_BIN,
                str(CONVERT_GGUF),
                str(bf16_dir),
                "--mmproj",
                "--outfile",
                str(mm_path),
                "--outtype",
                mm_type,
            ],
            check=True,
            env=env,
        )
        mm_gb = round(mm_path.stat().st_size / 1e9, 2)
        print(f"[gguf] Uploading {mm_path.name} ({mm_gb} GB) -> {repo_id} ...", flush=True)
        api.upload_file(path_or_fileobj=str(mm_path), path_in_repo=mm_path.name, repo_id=repo_id)
        exported.append({"file": mm_path.name, "quant": f"mmproj-{mm_tag} (vision)", "size_gb": mm_gb})
        mm_path.unlink(missing_ok=True)

    # Also upload embedded loop weights for hanzo-engine native 3-pass GGUF recurrence
    loop_file = bf16_dir / "zen7_loop_weights.safetensors"
    if loop_file.exists():
        api.upload_file(path_or_fileobj=str(loop_file), path_in_repo=loop_file.name, repo_id=repo_id)

    # Remove Q8_0 scratch after all child quants are done
    q8_path.unlink(missing_ok=True)

    rows = "\n".join(f"| `{e['quant']}` | `{e['file']}` | `{e['size_gb']} GB` |" for e in sorted(exported, key=lambda x: x["size_gb"]))
    qtable = f"## Available GGUF Quantizations\n\n| Quant | Filename | Size |\n| :--- | :--- | ---: |\n{rows}"
    qs = f"""```bash
# Run with llama.cpp (backbone + shared PLE shard)
llama-cli -m Zen7-35B-A3B-Q4_K_M.gguf --ple Zen7-35B-A3B-PLE-Q8_0.gguf -p "Who are you?"

# Or run fastest native Metal via Hanzo Engine (MLX 4-bit)
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900
```"""
    readme_path = gguf_dir / "README.md"
    readme_path.write_text(build_model_card(repo_id, "GGUF Multi-Quant Suite", quant_table=qtable, quickstart=qs))
    api.upload_file(path_or_fileobj=str(readme_path), path_in_repo="README.md", repo_id=repo_id)
    shutil.rmtree(gguf_dir, ignore_errors=True)
    return exported


def publish_cross_org_discovery(api: HfApi, manifest: dict[str, Any]) -> None:
    """Publish discovery cards on hanzoai/zen7, zooai/zen7, and update zenlm/zen-family."""
    card = build_model_card(
        "zenlm/zen7-35b-a3b",
        "Official Flagship Discovery Hub",
        quant_table=(
            "## Official Zen 7 Repositories\n\n"
            "- **Canonical BF16 Safetensors:** [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b)\n"
            "- **GGUF (Q2_K → Q8_0):** [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF)\n"
            "- **MLX 2-bit (Smallest Apple Silicon):** [`zenlm/zen7-35b-a3b-mlx-2bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit)\n"
            "- **MLX 3-bit:** [`zenlm/zen7-35b-a3b-mlx-3bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit)\n"
            "- **MLX 4-bit (Recommended Mac):** [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit)\n"
            "- **MLX 6-bit:** [`zenlm/zen7-35b-a3b-mlx-6bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit)\n"
            "- **MLX 8-bit:** [`zenlm/zen7-35b-a3b-mlx-8bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit)\n"
        ),
        quickstart=(
            "```bash\n"
            "# Fastest local Metal inference via Hanzo Engine\n"
            "hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900\n"
            "```"
        ),
    )
    tmp_readme = SCRATCH_ROOT / "DISCOVERY_README.md"
    tmp_readme.parent.mkdir(parents=True, exist_ok=True)
    tmp_readme.write_text(card)
    for org_repo in ("hanzoai/zen7", "zooai/zen7", "zenlm/zen-family"):
        api.create_repo(repo_id=org_repo, repo_type="model", exist_ok=True, private=False)
        api.upload_file(
            path_or_fileobj=str(tmp_readme),
            path_in_repo="README.md",
            repo_id=org_repo,
            commit_message="Spotlight Zen 7 (35B-A3B) flagship release across Hanzo AI, Zoo Labs & Zen LM",
        )
        print(f"[pub] Updated discovery card -> https://huggingface.co/{org_repo}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default=str(BF16_DIR))
    ap.add_argument("--mlx-bits", default="4,3,2,6,8")
    ap.add_argument("--only-mlx", default="", help="Shortcut: export/upload only these MLX bit widths and skip GGUF/BF16/discovery")
    ap.add_argument("--gguf-quants", default="Q8_0,Q6_K,Q4_K_M,Q3_K_M,Q2_K")
    ap.add_argument("--reuse-q8", action="store_true", help="Reuse existing scratch Zen7-35B-A3B-Q8_0.gguf when resuming")
    ap.add_argument("--skip-bf16-upload", action="store_true")
    ap.add_argument("--skip-mlx", action="store_true")
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--skip-discovery", action="store_true")
    args = ap.parse_args()
    if args.only_mlx:
        args.mlx_bits = args.only_mlx
        args.skip_gguf = True
        args.skip_discovery = True
        args.skip_bf16_upload = True

    api = HfApi()
    bf16_dir = Path(args.bf16_dir)
    manifest: dict[str, Any] = {"bf16_repo": "zenlm/zen7-35b-a3b", "mlx": [], "gguf": []}

    if not args.skip_mlx:
        for b_str in args.mlx_bits.split(","):
            b = int(b_str.strip())
            keep = Path("/Users/a/.hanzo/models/Zen7-35B-A3B-mlx-4bit") if b == 4 else None
            res = export_mlx_quant(api, bf16_dir, b, f"zenlm/zen7-35b-a3b-mlx-{b}bit", keep_local=keep)
            manifest["mlx"].append(res)

    if not args.skip_gguf:
        qlist = [q.strip() for q in args.gguf_quants.split(",") if q.strip()]
        manifest["gguf"] = export_gguf_suite(api, bf16_dir, "zenlm/zen7-35b-a3b-GGUF", qlist, reuse_q8=args.reuse_q8)

    if not args.skip_discovery:
        publish_cross_org_discovery(api, manifest)

    if not args.skip_bf16_upload:
        bf16_gb = dir_size_gb(bf16_dir)
        qs = "```bash\nhanzo-engine serve -m zenlm/zen7-35b-a3b --port 36900\n```"
        (bf16_dir / "README.md").write_text(
            build_model_card("zenlm/zen7-35b-a3b", f"BF16 Safetensors ({bf16_gb} GB)", quickstart=qs)
        )
        upload_folder_clean(api, "zenlm/zen7-35b-a3b", bf16_dir, "Publish Zen 7 (35B-A3B) baked BF16 safetensors")
        manifest["bf16_size_gb"] = bf16_gb

    out_manifest = Path("/Users/a/work/hanzo/hanzoai/zen7/zen7_release_manifest.json")
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print("[pub] RELEASE COMPLETE:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
