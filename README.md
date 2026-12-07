# Zen 7 (35B-A3B)

**Zen 7** is the flagship open-weight frontier model from **Hanzo AI** and **Zoo Labs Foundation** ([Zen LM](https://huggingface.co/zenlm)).

All Zen 7 capabilities are **baked directly into standalone weights** (no external adapters required):
- **Architecture:** 35B total / ~3B active sparse MoE (256 routed experts, top-8 routing + dense shared expert), 40 hybrid layers (3:1 Gated DeltaNet + QSA sparse attention) on a 4-stream Hyper-Connection highway, plus embedded **3-pass core recurrence (`L12..27`)** (`zen7_loop_weights.safetensors` + `config.json["zen7_loop"]`).
- **Identity, MCP & Alignment:** Zero-system-prompt Zen 7 identity (`0` leaks), native `<tool_call>` support across all 19 canonical Hanzo MCP (HIP-0300) tools, Hanzo engineering procedures, and calibrated alignment (`100%` benign dual-use non-refusal, `100%` harmful refusal).
- **Freehand Minimal Harness:** Built for [Freehand](https://arxiv.org/abs/2612.02442) minimal-harness execution (~165-word descriptive runtime prompt, model-set timeouts, self-managed context, per-turn meter) in [Hanzo Desktop](https://hanzo.app) and [`hanzo-engine`](https://github.com/hanzoai/engine).
- **Native Apple Silicon Metal Speed:** **`91.75 tok/s`** (`94.3 tok/s` decode, `421.8 tok/s` prefill) on Apple M4 Max via `hanzo-engine` on `zenlm/zen7-35b-a3b-mlx-4bit`.

## Official Hugging Face Releases

| Format | Repository | Notes |
| :--- | :--- | :--- |
| **BF16 Safetensors** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | Canonical baked full-precision weights + embedded loop tensors |
| **MLX 4-bit (Recommended Mac)** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) | `31.5 GB`, `91.75 tok/s` on M4 Max (`hanzo-engine` Metal) |
| **MLX 3-bit / 2-bit (Smallest MLX)** | [`zenlm/zen7-35b-a3b-mlx-3bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) · [`2-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) | Mixed-precision 8-bit adapted layers + 3-bit / 2-bit MoE |
| **MLX 6-bit / 8-bit** | [`zenlm/zen7-35b-a3b-mlx-6bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) · [`8-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit) | High-precision Apple Silicon builds |
| **GGUF (`Q2_K` → `Q8_0` + PLE)** | [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | `llama.cpp`, `hanzo-engine`, Ollama, LM Studio |
| **Discovery Hubs** | [`hanzoai/zen7`](https://huggingface.co/hanzoai/zen7) · [`zooai/zen7`](https://huggingface.co/zooai/zen7) · [`zenlm/zen-family`](https://huggingface.co/zenlm/zen-family) | Cross-org pointers across Hanzo AI, Zoo Labs, Zen LM |

## Quickstart

```bash
# Fastest native local Metal inference (Hanzo Engine)
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900

# MLX-LM
mlx_lm.generate --model zenlm/zen7-35b-a3b-mlx-4bit --prompt "Who are you?"
```

## Pipeline Scripts

- `dataset_zen7_identity.py` — Zero-leakage identity, 19 Hanzo MCP (HIP-0300) tools, procedures, agentic coding, and alignment dataset builder.
- `train_zen7_identity.py` — Fast Metal-GDN MLX LoRA trainer + mixed-precision fusion.
- `eval_zen7_identity.py` — 33-prompt paired evaluation harness (Stock vs. Baked Zen 7).
- `bake_zen7_release.py` — In-place shard-by-shard BF16 baker + embedded `zen7_loop_weights.safetensors`.
- `export_and_publish_zen7.py` — Multi-quant MLX & GGUF exporter and Hugging Face publisher.

---
*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · [hanzo.ai](https://hanzo.ai) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
