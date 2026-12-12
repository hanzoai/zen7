---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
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
- neural-memory
- moe
- multimodal
- vision-language
- mcp
- agentic
- mlx
- gguf
---

# Zen 7 (`zenlm/zen7-35b-a3b`)

**Zen 7** is the flagship open-weight multimodal reasoning, coding, and agentic intelligence model developed by **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.** ([Zen LM](https://huggingface.co/zenlm)).

Built as a **Mixture of Diverse Experts (MoDE)** architectural extension on top of a **Qwen4 35B-A3B** three-component foundation, Zen 7 delivers standalone open weights under **Apache 2.0** with **zero external adapters required** and **all 333 multimodal vision tensors preserved intact**.

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) |
| **Role in Family** | Flagship intelligence (`35B-A3B MoDE` teacher for Mini, Nano, and specialized variants) |
| **License** | Apache 2.0 (Open Weights) |
| **Pipeline Tag** | `image-text-to-text` |
| **Three-Component Base** | **35B-A3B** sparse MoE backbone (`256` routed experts, top-8 routing + dense shared expert, `40` hybrid 3:1 Gated DeltaNet + sparse-attention layers on a 4-stream Hyper-Connection highway) + **20B** Per-Layer N-Gram Embedding table + **2B** Multi-Token Prediction (MTP) module |
| **MoDE Extensions** | **Neural Memory** (sparse, permission-scoped memory banks), **Neural Patch** (versioned isolated updates & atomic rollback), adaptive recurrence, and **Kai / Nio** decision-policy separation |
| **Vision Modality** | All **333 vision tensors** preserved intact (`model-vision.safetensors` in MLX; `mmproj` in GGUF) |
| **Distribution Formats** | BF16 Safetensors (`113.71 GB`), MLX `2/3/4/6/8-bit`, GGUF `Q2_K`–`Q8_0` + `mmproj` |
| **Ecosystem Scope** | Public Hanzo, Lux, and Zoo open-source ecosystems only (`0` private internal repository paths) |

---

## Run Zen 7 locally

```bash
npm i -g hanzo
hanzo model run zen7
```

Downloads the right weights for your machine, then serves a private OpenAI-compatible `/v1` endpoint. No account, no cloud egress. Full guide: <https://docs.hanzo.ai/docs/services/engine/zen7>

| Machine | `zen7` downloads | Disk |
|---|---|---:|
| Apple Silicon | MLX 4-bit | 31.5 GB |
| Linux, Windows, Intel Mac | GGUF Q4_K_M + shared PLE shard | 43.7 GB |

Pick another quant with `zen7:<variant>`: `mlx-{2,3,4,6,8}bit` (17.7 / 24.6 / 31.5 / 45.2 / 59.1 GB; the 2-bit build was incoherent in our test, use 4-bit or higher) or `gguf-{q2_k,q3_k_m,q4_k_m,q6_k,q8_0}` (35.2 / 39.2 / 43.7 / 51.3 / 60.0 GB, each including the 21.8 GB PLE shard). Budget memory at roughly the download size plus context cache.

Weights, all Apache 2.0 (base model Qwen4-35B-A3B is also Apache 2.0):
[BF16 safetensors, 113.7 GB](https://huggingface.co/zenlm/zen7-35b-a3b) ·
[GGUF Q2_K to Q8_0](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) ·
MLX [2](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) / [3](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) / [4](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) / [6](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) / [8](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit)-bit

Direct engine: `hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit`. One-click: [Hanzo Desktop](https://hanzo.app).

## Key Capabilities

1. **MoDE (Mixture of Diverse Experts) & Neural Memory Contract:** Extends sparse compute routing with dynamically routed, namespace-isolated **Neural Memory** banks and versioned **Neural Patches** while keeping the pretrained linguistic front-end untouched and guaranteeing bit-exact parity when memory banks are disabled or unauthorized.
2. **Multimodal Vision-Language & Long-Context Reasoning (`image-text-to-text`):** Full vision-language understanding across UI screenshots, architecture diagrams, technical documents, and code alongside general STEM, mathematics, and software engineering reasoning.
3. **1-Click Local Private AI:** Ready for one-click offline installation in **[Hanzo Desktop](https://hanzo.app)** and native Metal/CUDA/CPU OpenAI-compatible serving via **[`hanzo-engine`](https://github.com/hanzoai/engine)** — zero cloud egress, zero account required.
4. **Native Hanzo, Lux & Zoo OSS Fluency:**
   - Coverage of **2,173 paths / 2,982 live REST operations** in `https://api.hanzo.ai/v1/openapi.json`
   - Native `<tool_call>` orchestration across all **19 canonical HIP-0300 Hanzo MCP tools**
   - Fluency with the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI)
5. **Native Live AST & Code-Intelligence Retrieval:** Pairs directly with `hanzo-engine` and HIP-0300 MCP (`code`, `fs`, `skills`) for local AST indexing (`~500k tok/s`, <2 min for 100M+ tokens), supplying verbatim symbol and line lookups without forcing static weights to memorize volatile commits.
6. **Freehand Minimal Harness & Kai/Nio Governance:** Built for minimal-harness agent execution in [Hanzo Desktop](https://hanzo.app) and [`hanzo-engine`](https://github.com/hanzoai/engine), with deterministic **Nio** policy enforcement separated from learned model reasoning.

---

## Pre-Release Gate Targets & Benchmark Publication Policy

> **Publication Policy:** Interim development and research evaluations remain private while training and qualification are in progress. All figures in the table below are **proposed release gates — not measured results**. Complete, independently reproducible benchmark receipts (HumanEval, GSM8K, MMLU, HIP-0300 MCP tool accuracy, and zero-leakage audits) will be published in full alongside signed final release weights.

| Qualification Axis | Proposed Release Gate *(Target — Not Measured)* |
|---|---|
| **Held-Out Single-Fact Memory Recall** | `≥ 95%` |
| **Autonomous Multi-Hop Composition** | `≥ 90%` |
| **General Intelligence Regression** | `≤ 1.0 pp` vs unmodified baseline (HumanEval, GSM8K, MMLU) |
| **MoDE Inference Latency Overhead** | `≤ 5%` steady-state overhead in `hanzo-engine` |
| **Disabled / Unauthorized Memory Parity** | Bit-exact (`0` unauthorized cross-namespace reads) |
| **Native Runtime Parity** | Qualified across `hanzo-engine` Metal, CUDA, and CPU backends |
| **Private Data Leakage** | `0` private internal repository paths |

### Verified Local Inference Throughput (Apple M4 Max Metal)

Hardware serving throughput measured via `hanzo-engine` on Apple M4 Max (128 GB unified memory, native Metal backend, `greedy-argmax`, `zenlm/zen7-35b-a3b-mlx-4bit`):

| Phase | Concurrency | Tokens | Mean Throughput | Range (Min – Max) |
|---|---:|---:|---:|---:|
| **Decode (`128` tok)** | `1` | `127` | **`87.04 tok/s`** | `86.55 – 87.80 tok/s` |
| **Prefill (`512` tok)** | `1` | `512` | **`744.83 tok/s`** | `735.18 – 751.08 tok/s` |
| **Decode (`128` tok)** | `4` | `508` | **`70.72 tok/s`** | `70.37 – 71.13 tok/s` |
| **Prefill (`512` tok)** | `4` | `2,048` | **`850.00 tok/s`** | `833.00 – 860.52 tok/s` |
| **Decode (`128` tok)** | `8` | `1,016` | **`94.56 tok/s`** | `94.07 – 95.09 tok/s` |
| **Prefill (`512` tok)** | `8` | `4,096` | **`856.86 tok/s`** | `849.43 – 860.63 tok/s` |

---

## Portable Precision Distributions

| Format | Repository | Footprint |
|---|---|---|
| **BF16 Safetensors** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | `113.71 GB` (canonical full precision + 333 vision tensors) |
| **MLX 4-bit (Recommended Mac)** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) | Apple Silicon Metal (`model-vision.safetensors` preserved) |
| **MLX 2-bit / 3-bit / 6-bit / 8-bit** | [`2-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) · [`3-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) · [`6-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) · [`8-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit) | Multi-precision Apple Silicon suite |
| **GGUF (`Q2_K` → `Q8_0` + `mmproj`)** | [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | `Q2_K` `13.46 GB`, `Q3_K_M` `17.39 GB`, `Q4_K_M` `21.98 GB`, `Q6_K` `29.53 GB`, `Q8_0` `38.22 GB` + `mmproj` |

---

## Quickstart

### 1-Click Local Private AI (Hanzo Desktop)

Download **[Hanzo Desktop](https://hanzo.app)** ([hanzo.ai/download](https://hanzo.ai/download)), select **Zen 7** in the local model manager, and run completely offline with zero account required.

### Hanzo Engine (Native Metal / CUDA / CPU — OpenAI-Compatible API)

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

## Privacy, Provenance & Scientific Governance

- **Public Open-Source Boundary:** `zenlm/zen7-35b-a3b` is constructed strictly from license-cleared public open-source code, public API documentation, and public benchmarks, enforced by automated zero-leakage screening (`0` private internal repository paths).
- **Reproducible Governance:** Release qualification is tracked via `/v1/research` under **HIP-0512**, **HIP-1145**, and **HIP-1334** before signed weight promotion.
- **Responsible Use:** Users remain responsible for downstream deployment policies, access controls, and regulatory compliance.

---

## Canonical Zen 7 Model Family

| Model | Role | Visibility & License | Model Card |
|---|---|---|---|
| **Zen 7** | Flagship 35B-A3B MoDE intelligence | Public · Apache 2.0 | [ZEN7_PUBLIC_CARD.md](ZEN7_PUBLIC_CARD.md) |
| **Zen 7 Mini** | Same 35B-A3B, ternary QAT compression (built after Zen 7 MoDE teacher validates, before Nano) | Public · Apache 2.0 | [ZEN7_MINI_CARD.md](ZEN7_MINI_CARD.md) |
| **Zen 7 Nano** | Distilled `0.6B–4B` for mobile, embedded & browser | Public · Apache 2.0 | [ZEN7_NANO_CARD.md](ZEN7_NANO_CARD.md) |
| **Zen 7 Coder** | Specialized MoDE for agentic software engineering (multi-teacher distillation) | Public · Apache 2.0 | [ZEN7_CODER_CARD.md](ZEN7_CODER_CARD.md) |
| **Zen 7 Enterprise** | Private Neural Memory for organizational intelligence | Private Alpha · Commercial | [ZEN7_ENTERPRISE_CARD.md](ZEN7_ENTERPRISE_CARD.md) |
| **Zen 7 Cyber** | Specialized MoDE for defensive cybersecurity + Kai/Nio | Private Alpha · Authorized | [ZEN7_CYBER_CARD.md](ZEN7_CYBER_CARD.md) |
| **Satori** | Adaptive Reasoning (`Zen 7 MoDE + Sekai + Kai/Nio + continual learning`) | Research Access | [hanzo.ai/satori](https://hanzo.ai/satori) |
| **Mugen** | Proprietary **Zen 8** Enterprise (adaptive intelligence runtime across 6 timescales) | Research Access | [hanzo.ai/mugen](https://hanzo.ai/mugen) |

### Zen Generation Lineage (`Zen 1 → Zen 7 → Zen 8`)

- **Zen 1 – Zen 6:** Earlier open-weight generations.
- **Zen 7 ([hanzo.ai/zen7](https://hanzo.ai/zen7)):** Current flagship programmable **MoDE** generation (`35B-A3B` MoDE + Neural Memory + Ternary Mini + Coder + Nano + Enterprise + Cyber; frozen scope).
- **Zen 8 ([hanzo.ai/zen8](https://hanzo.ai/zen8) — Early Research Access):** Next-generation open architecture (native block diffusion, hybrid AR/diffusion/flow-matching, omnimodal Text/Code/Image/Video/Audio/3D/Tables/Graphs, symbolic logic & exact solvers, energy-based reasoning — not restricted to Qwen4).
- **Mugen ([hanzo.ai/mugen](https://hanzo.ai/mugen) — Proprietary Zen 8 Enterprise):** Adaptive intelligence runtime across 6 timescales.
- **Satori ([hanzo.ai/satori](https://hanzo.ai/satori) — Adaptive Reasoning):** Zen 7 MoDE + **Sekai** + **Kai/Nio** + continual learning.

---

## Technical Reports & Citation

- **Architecture White Paper:** [paper/ZEN7_MODE_WHITEPAPER.md](../paper/ZEN7_MODE_WHITEPAPER.md)
- **Hanzo Deployment Case Study:** [paper/ZEN7_CASE_STUDY.md](../paper/ZEN7_CASE_STUDY.md)
- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/) · [GitHub: zooqueen](https://github.com/zooqueen)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/) · [GitHub: zeekay](https://github.com/zeekay))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo) · [github.com/hanzoai/zen7](https://github.com/hanzoai/zen7)
