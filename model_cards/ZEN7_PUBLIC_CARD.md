---
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: transformers
language:
- en
tags:
- zen7
- zenlm
- hanzo
- zoo
- mode
- moe
- multimodal
- vision-language
- mcp
- agentic
- mlx
- gguf
---

# Zen 7 (`zenlm/zen7-35b-a3b`)

**Zen 7** is the flagship open-weight multimodal reasoning, coding, and agentic systems model developed by **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.** ([Zen LM](https://huggingface.co/zenlm)).

All capabilities are delivered in standalone weights under **Apache 2.0** with **zero external adapters required** and **all 333 multimodal vision tensors preserved intact**.

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) |
| **License** | Apache 2.0 (Open Weights) |
| **Pipeline Tag** | `image-text-to-text` |
| **Parameters** | 35B total / ~3B active per token (sparse MoDE: 256 routed experts, top-8 routing + dense shared expert) |
| **Layers** | 40 hybrid layers (3:1 Gated DeltaNet + sparse attention) on a 4-stream Hyper-Connection highway |
| **Vision Modality** | All **333 vision tensors** preserved intact (`model-vision.safetensors` in MLX; `mmproj` in GGUF) |
| **Distribution Formats** | BF16 Safetensors (`113.71 GB`), MLX `2/3/4/6/8-bit` (Zen 7 Mini local), GGUF `Q2_K`–`Q8_0` + `mmproj` |
| **Ecosystem Scope** | Public Hanzo, Lux, and Zoo open-source ecosystems only (`0` private internal repository paths) |

---

## Key Capabilities

1. **Multimodal Vision-Language & Long-Context Reasoning (`image-text-to-text`):** Full vision-language support across UI screenshots, diagrams, documents, and code alongside strong general STEM, math, and software engineering reasoning.
2. **1-Click Local Private AI:** Ready for one-click offline download in **[Hanzo Desktop](https://hanzo.app)** and native Metal/CUDA/CPU serving via **[`hanzo-engine`](https://github.com/hanzoai/engine)**.
3. **Native Hanzo, Lux & Zoo OSS Fluency:**
   - Coverage of **2,173 paths / 2,982 live REST operations** in `https://api.hanzo.ai/v1/openapi.json`
   - Native `<tool_call>` orchestration across all **19 canonical HIP-0300 Hanzo MCP tools**
   - Fluency with the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI)
4. **Native Live AST & Code-Intelligence Retrieval:** Pairs directly with `hanzo-engine` and HIP-0300 MCP (`code`, `fs`, `skills`) for local AST indexing (`~500k tok/s`, <2 min for 100M+ tokens), delivering verbatim code lookup without relying on static weights for volatile line numbers.
5. **Freehand Minimal Harness:** Built for [Freehand](https://arxiv.org/abs/2612.02442) minimal-harness agent execution in [Hanzo Desktop](https://hanzo.app) and [`hanzo-engine`](https://github.com/hanzoai/engine).
6. **Calibrated Safety & Alignment:** Distinguishes legitimate technical and dual-use engineering queries from harmful requests while preserving zero-system-prompt Zen 7 identity.

---

## Benchmark Publication Policy & Verified Local Throughput

### Final Benchmark Receipts

Interim development evaluations remain private during active training and verification. **Final Zen 7 MoDE benchmark receipts** (HumanEval `pass@1`, GSM8K exact match, MMLU, HIP-0300 MCP tool-calling accuracy, and zero-leakage audits) will be published directly in this model card alongside the signed final release weights.

### Verified Local Inference Throughput (Apple M4 Max Metal)

Measured via `hanzo-engine` on Apple M4 Max (128 GB unified memory, native Metal backend, `greedy-argmax`, `zenlm/zen7-35b-a3b-mlx-4bit`):

| Phase | Concurrency | Tokens | Mean Throughput | Range (Min – Max) |
|---|---:|---:|---:|---:|
| **Decode (`128` tok)** | `1` | `127` | **`87.04 tok/s`** | `86.55 – 87.80 tok/s` |
| **Prefill (`512` tok)** | `1` | `512` | **`744.83 tok/s`** | `735.18 – 751.08 tok/s` |
| **Decode (`128` tok)** | `4` | `508` | **`70.72 tok/s`** | `70.37 – 71.13 tok/s` |
| **Prefill (`512` tok)** | `4` | `2,048` | **`850.00 tok/s`** | `833.00 – 860.52 tok/s` |
| **Decode (`128` tok)** | `8` | `1,016` | **`94.56 tok/s`** | `94.07 – 95.09 tok/s` |
| **Prefill (`512` tok)** | `8` | `4,096` | **`856.86 tok/s`** | `849.43 – 860.63 tok/s` |

---

## Quantized & Portable Distributions (Zen 7 Mini Local Suite)

| Format | Repository | Footprint |
|---|---|---|
| **BF16 Safetensors** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | `113.71 GB` (canonical full precision + 333 vision tensors) |
| **MLX 4-bit (Recommended Mac)** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) | Apple Silicon Metal (`model-vision.safetensors` preserved) |
| **MLX 2-bit / 3-bit / 6-bit / 8-bit** | [`2-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) · [`3-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) · [`6-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) · [`8-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit) | Multi-precision Apple Silicon suite |
| **GGUF (`Q2_K` → `Q8_0` + `mmproj`)** | [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | `Q2_K` `13.46 GB`, `Q3_K_M` `17.39 GB`, `Q4_K_M` `21.98 GB`, `Q6_K` `29.53 GB`, `Q8_0` `38.22 GB` + `mmproj` |

---

## Quickstart

### 1-Click Local Private AI (Hanzo Desktop)

Download **[Hanzo Desktop](https://hanzo.app)** ([hanzo.ai/download](https://hanzo.ai/download)), pick **Zen 7** in the local model manager, and chat or code completely offline with zero account required.

### Hanzo Engine (Recommended Local Metal / OpenAI-Compatible API)

```bash
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900
```

### MLX-LM (Apple Silicon)

```bash
mlx_lm.generate \
  --model zenlm/zen7-35b-a3b-mlx-4bit \
  --prompt "List the core Hanzo MCP tools for inspecting and editing a repository."
```

### Transformers (Python)

```python
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "zenlm/zen7-35b-a3b"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
```

---

## Privacy, Data Provenance & Safety

- **Public Open-Source Boundary:** `zenlm/zen7-35b-a3b` is built strictly from license-cleared public open-source code, public API documentation, and public benchmarks, enforced by automated leak screening (`0` private internal repository paths).
- **Responsible Use:** Zen 7 is designed for software engineering, research, multimodal assistance, and tool-using workflows. Users remain responsible for downstream deployment policies and compliance.

---

## Zen 7 Model Family

- **Zen 7 (Public, Apache 2.0):** [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) — Flagship 35B-A3B MoDE multimodal & reasoning model
- **Zen 7 Mini (Public, Apache 2.0):** [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) · [`GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) — Compressed local 35B-A3B builds
- **Zen 7 Nano (Public, Apache 2.0 Roadmap):** `0.6B–4B` distilled edge & mobile builds
- **Zen 7 Coder (Public, Apache 2.0):** [`zenlm/zen7-coder`](https://huggingface.co/zenlm/zen7-coder) — Agentic software engineering specialist
- **Zen 7 Enterprise (Private Alpha):** `zenlm/zen7-35b-a3b-enterprise` — Isolated enterprise deployment · [Enroll](https://hanzo.ai/beta)
- **Zen 7 Cyber (Private Alpha):** `zenlm/zen7-cyber` — Defensive & authorized security specialist · [Enroll](https://hanzo.ai/beta)
- **Satori (Private Alpha):** Next-generation frontier architecture & long-horizon reasoning research · [Enroll](https://hanzo.ai/beta)

---

## Citation & Contact

- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo) · [github.com/hanzoai/zen7](https://github.com/hanzoai/zen7)
