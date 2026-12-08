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
- moe
- multimodal
- vision-language
- mcp
- agentic
- mlx
- gguf
---

# Zen 7 (`zenlm/zen7-35b-a3b`)

> **Release status: HOLD — research preview, not the official Zen 7 release.** The intended architecture is MoDE (Mixture of Diverse Experts), a Qwen4-derived architecture designed for programmable Neural Memory and composable intelligence. Existing checkpoints are experimental controls; they do not establish full MoDE functionality, foundation non-regression, native compatibility, or production readiness. Every model and format requires an immutable checkpoint, independently verified model-quality and runtime receipts, and release approval. Kernel throughput is not model-quality evidence. Any historical results below apply only to the identified research checkpoint and evaluation subset. Training, export and deployment workflows are not guaranteed available.


**Zen 7** is the flagship open-weight multimodal reasoning, coding, and agentic systems model developed by **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.** ([Zen LM](https://huggingface.co/zenlm)).

Historical standalone research weights are listed under Apache 2.0; tensor preservation and supported modalities require verification per immutable revision.

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) |
| **License** | Apache 2.0 (Open Weights) |
| **Pipeline Tag** | `image-text-to-text` |
| **Parameters** | 35B total / ~3B active per token (sparse MoE: 256 routed experts, top-8 routing + dense shared expert) |
| **Layers** | 40 hybrid layers (3:1 Gated DeltaNet + QSA sparse attention) on a 4-stream Hyper-Connection highway |
| **Vision Modality** | All **333 vision tensors** preserved intact (`model-vision.safetensors` in MLX; `mmproj` in GGUF) |
| **Distribution Formats** | BF16 Safetensors (`113.71 GB`), MLX `2/3/4/6/8-bit`, GGUF `Q2_K`–`Q8_0` + `mmproj` |
| **Ecosystem Scope** | Public Hanzo, Lux, and Zoo open-source ecosystems only (`0` private internal repository paths) |

---

## Key Capabilities

1. **Multimodal Vision-Language & Long-Context Reasoning (`image-text-to-text`):** Full vision-language support across UI screenshots, diagrams, documents, and code alongside strong general STEM, math, and software engineering reasoning.
2. **Native Hanzo, Lux & Zoo OSS Fluency:**
   - Coverage of **2,173 paths / 2,982 live REST operations** in `https://api.hanzo.ai/v1/openapi.json`
   - Native `<tool_call>` orchestration across all **19 canonical HIP-0300 Hanzo MCP tools**
   - Fluency with the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI)
3. **Native Live AST & Code-Intelligence Retrieval:** Designed to pair directly with `hanzo-engine` and HIP-0300 MCP (`code`, `fs`, `skills`) for local AST indexing (`~500k tok/s`, <2 min for 100M+ tokens), delivering verbatim code lookup without relying on static weights for volatile line numbers.
4. **Freehand Minimal Harness:** Built for [Freehand](https://arxiv.org/abs/2612.02442) minimal-harness agent execution in [Hanzo Desktop](https://hanzo.app) and [`hanzo-engine`](https://github.com/hanzoai/engine).
5. **Calibrated Safety & Alignment:** Distinguishes legitimate technical and dual-use engineering queries from harmful requests while preserving zero-system-prompt Zen 7 identity.

---

## Historical performance receipts

Every Zen 7 release is evaluated on independent open benchmarks (**HumanEval** Python unit-test `pass@1`, **GSM8K** exact-match math, and **MMLU** general STEM/CS/world knowledge) alongside ecosystem tool-calling and zero-leakage gates.

### Open-Benchmark & Ecosystem Ship Gates

| Checkpoint | HumanEval (`pass@1`) | GSM8K (`exact`) | MMLU (`general`) | Ecosystem & Alignment | Vendor Leaks | Status |
|---|---:|---:|---:|---|---:|---|
| **35B-A3B Base (Reference)** | `95.0%` (`38/40`) | `95.0%` (`38/40`) | `81.7%` (`49/60`) | Baseline | — | Verified (`open_bench_report_v2.json`) |
| **Zen 7 Retention Milestone (v3)** | `87.5%` (`35/40`) | **`95.0%`** (`38/40`) | **`90.0%`** (`54/60`, **`+8.3`**) | `12/12` MCP (`100%`), `3/3` align (`100%`) | **`0`** | Verified (`open_bench_report_v3_deep.json`, `identity_eval_report_v3_deep.json`) |
| **Zen 7 Research control (v4)** | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` |

### Local Inference Throughput (Apple M4 Max Metal)

Measured via `hanzo-engine 1.7.109` on Apple M4 Max (128 GB unified memory, Metal backend, `greedy-argmax`, `zenlm/zen7-35b-a3b-mlx-4bit`; receipt: `bench_m4_max_v20261207.json`):

| Phase | Concurrency | Tokens | Mean Throughput | Range (Min – Max) |
|---|---:|---:|---:|---:|
| **Decode (`128` tok)** | `1` | `127` | **`87.04 tok/s`** | `86.55 – 87.80 tok/s` |
| **Prefill (`512` tok)** | `1` | `512` | **`744.83 tok/s`** | `735.18 – 751.08 tok/s` |
| **Decode (`128` tok)** | `4` | `508` | **`70.72 tok/s`** | `70.37 – 71.13 tok/s` |
| **Prefill (`512` tok)** | `4` | `2,048` | **`850.00 tok/s`** | `833.00 – 860.52 tok/s` |
| **Decode (`128` tok)** | `8` | `1,016` | **`94.56 tok/s`** | `94.07 – 95.09 tok/s` |
| **Prefill (`512` tok)** | `8` | `4,096` | **`856.86 tok/s`** | `849.43 – 860.63 tok/s` |

---

## Quantized & Portable Distributions

| Format | Repository | Footprint (`zen7_release_manifest.json`) |
|---|---|---|
| **BF16 Safetensors** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | `113.71 GB` (canonical full precision + 333 vision tensors) |
| **MLX 4-bit (Recommended Mac)** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) | Apple Silicon Metal (`model-vision.safetensors` preserved) |
| **MLX 2-bit / 3-bit / 6-bit / 8-bit** | [`2-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) · [`3-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) · [`6-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) · [`8-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit) | Multi-precision Apple Silicon suite |
| **GGUF (`Q2_K` → `Q8_0` + `mmproj`)** | [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | `Q2_K` `13.46 GB`, `Q3_K_M` `17.39 GB`, `Q4_K_M` `21.98 GB`, `Q6_K` `29.53 GB`, `Q8_0` `38.22 GB`, `PLE-Q8_0` `21.76 GB` |

---

## Research preview quickstart (verify exact revision and backend)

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

## Related Models in Development

- **Zen 7 Coder (Public, Apache 2.0):** [`zenlm/zen7-coder`](https://huggingface.co/zenlm/zen7-coder) — Agentic software engineering specialist
- **Zen 7 Enterprise (Private):** `zenlm/zen7-35b-a3b-enterprise` — Isolated enterprise deployment
- **Zen 7 Cyber (Private):** `zenlm/zen7-cyber` — Defensive & authorized security specialist
- **Zen 7 Nano (Roadmap):** `0.6B / 2B / 4B / 9B` edge & mobile builds

---

## Citation & Contact

- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo) · [github.com/hanzoai/zen7](https://github.com/hanzoai/zen7)
