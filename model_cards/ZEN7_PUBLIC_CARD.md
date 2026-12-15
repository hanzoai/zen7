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
- neural-memory
- moe
- multimodal
- vision-language
- mcp
- agentic
- gguf
---

# Zen 7 (`zenlm/zen7-35b-a3b`)

**Zen 7** is the flagship open-weight multimodal reasoning, coding, and agentic intelligence model developed by **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.** ([Zen LM](https://huggingface.co/zenlm)).

Built as a **Mixture of Diverse Experts (MoDE)** architectural extension on top of a **35B-A3B** three-component foundation, Zen 7 delivers standalone open weights under **Apache 2.0** with **zero external adapters required** and **all 333 multimodal vision tensors preserved intact**.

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
| **Native Rust Stack** | **Rust all the way down** — `hanzo-engine` (Metal on Apple Silicon, CUDA on NVIDIA GPUs, ROCm on AMD GPUs), `hanzo-ml`, `hanzo-quant`, Kernel DSL, `EngramEdit` / `MoDE`, shared canonical `Q8_0` PLE n-gram table (`/data/models/ple/ple-c7311d67….gguf`), and per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| **Distribution Formats** | BF16 Safetensors (`113.71 GB`), GGUF `Q2_K`–`Q8_0` + shared `Q8_0` PLE + `mmproj`, and optional MLX `2/3/4/6/8-bit` checkpoint interchange (loaded natively by `hanzo-engine` Metal; zero Python MLX runtime) |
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
| Apple Silicon | MLX 4-bit *(optional checkpoint interchange loaded natively by `hanzo-engine` Metal)* | 31.5 GB |
| Linux, Windows, Intel Mac | GGUF Q4_K_M + shared canonical `Q8_0` PLE shard (`/data/models/ple/ple-c7311d67….gguf`) | 43.7 GB |

Pick another quant with `zen7:<variant>`: `mlx-{2,3,4,6,8}bit` (17.7 / 24.6 / 31.5 / 45.2 / 59.1 GB; the 2-bit build was incoherent in our test, use 4-bit or higher) or `gguf-{q2_k,q3_k_m,q4_k_m,q6_k,q8_0}` (35.2 / 39.2 / 43.7 / 51.3 / 60.0 GB, each including the 21.8 GB PLE shard). Budget memory at roughly the download size plus context cache.

Weights, all Apache 2.0 (see NOTICE for the base architecture):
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
| **BF16 Safetensors** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | `113.71 GB` (canonical full precision + 333 vision tensors; source for per-expert adapters $y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| **GGUF (`Q2_K` → `Q8_0` + shared `Q8_0` PLE + `mmproj`)** | [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | `Q2_K` `13.46 GB`, `Q3_K_M` `17.39 GB`, `Q4_K_M` `21.98 GB`, `Q6_K` `29.53 GB`, `Q8_0` `38.22 GB` + shared canonical `Q8_0` PLE (`/data/models/ple/ple-c7311d67….gguf`) + `mmproj` |
| **MLX 4-bit *(Optional Checkpoint Interchange)*** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) | Loaded natively by `hanzo-engine` Metal (`model-vision.safetensors` preserved; zero Python MLX runtime) |
| **MLX 2/3/6/8-bit *(Optional Checkpoint Interchange)*** | [`2-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) · [`3-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) · [`6-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) · [`8-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit) | Optional Apple Silicon checkpoint interchange suite loaded natively by `hanzo-engine` Metal |

---

## Native Rust Stack & Python MLX Retirement

Zen 7 is **Rust all the way down**: `hanzo-engine` (Metal on Apple Silicon, CUDA on NVIDIA GPUs, ROCm on AMD GPUs), `hanzo-ml`, `hanzo-quant`, Kernel DSL, `EngramEdit` / `MoDE`, the shared canonical `Q8_0` PLE n-gram table (`/data/models/ple/ple-c7311d67….gguf`), and per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$). MLX checkpoints are strictly an optional interchange format loaded natively by `hanzo-engine` Metal.

| Archived Python / MLX Script | Canonical Native Rust Replacement |
|---|---|
| `_archive/zen7_runtime.py` | `hanzo-engine` (Metal / CUDA / ROCm) + Kernel DSL + `MoDE` |
| `_archive/test_zen7_runtime.py` | `hanzo-engine` & `hanzo-ml` Rust tests (`cargo test`) + `tests/test_no_python_mlx.py` |
| `_archive/eval_zen7_validation.py` | `eval_zen7_identity.py` (`hanzo-engine` HTTP) + `run_zen7_factorial_loop.py` |
| `_archive/train_zen7_pass_bias.py` | `hanzo-ml` (`MoDE` / `EngramEdit` pass-conditioned routing) |
| `_archive/train_zen7_identity.py` | `hanzo-ml` + per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| `_archive/bake_zen7_release.py` | `hanzo-ml` + `EngramEdit` / `MoDE` + `hanzo-quant` (shared `Q8_0` PLE) |
| `_archive/export_and_publish_zen7.py` | `hanzo-quant` (GGUF + optional MLX checkpoint interchange) + `hf` CLI |
| `_archive/VALIDATION_REPORT.md` | `/v1/research` Rust verification receipts (`HIP-0512`, `HIP-1145`, `HIP-1334`) |

---

## Quickstart

### 1-Click Local Private AI (Hanzo Desktop)

Download **[Hanzo Desktop](https://hanzo.app)** ([hanzo.ai/download](https://hanzo.ai/download)), select **Zen 7** in the local model manager, and run completely offline with zero account required.

### Hanzo Engine (Native Metal / CUDA / CPU — OpenAI-Compatible API)

```bash
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900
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
| **Zen 7 Coder** | Specialized MoDE for agentic software engineering + programmable OSS N-gram memory (strictly isolated from private repos; no Cyber refusal-removal transformations) | Public · Apache 2.0 | [ZEN7_CODER_CARD.md](ZEN7_CODER_CARD.md) |
| **Zen 7 Enterprise** | Private Neural Memory for organizational intelligence | Private Alpha · Commercial | [ZEN7_ENTERPRISE_CARD.md](ZEN7_ENTERPRISE_CARD.md) |
| **Zen 7 Cyber** | Specialized MoDE for defensive cybersecurity + Kai/Nio | Private Alpha · Authorized | [ZEN7_CYBER_CARD.md](ZEN7_CYBER_CARD.md) |
| **Satori** | Adaptive Reasoning (`Zen 7 MoDE + Sekai + Kai/Nio + continual learning`) | Research Access | [hanzo.ai/satori](https://hanzo.ai/satori) |
| **Mugen** | Proprietary **Zen 8** Enterprise (adaptive intelligence runtime across 6 timescales) | Research Access | [hanzo.ai/mugen](https://hanzo.ai/mugen) |

### Zen Generation Lineage (`Zen 1 → Zen 7 → Zen 8`)

- **Zen 1 – Zen 6:** Earlier open-weight generations.
- **Zen 7 ([hanzo.ai/zen7](https://hanzo.ai/zen7)):** Current flagship programmable **MoDE** generation (`35B-A3B` MoDE + Neural Memory + Ternary Mini + Coder + Nano + Enterprise + Cyber; frozen scope).
- **Zen 8 ([hanzo.ai/zen8](https://hanzo.ai/zen8) — Early Research Access):** Next-generation open architecture (native block diffusion, hybrid AR/diffusion/flow-matching, omnimodal Text/Code/Image/Video/Audio/3D/Tables/Graphs, symbolic logic & exact solvers, energy-based reasoning — not restricted to Zen 7).
- **Mugen ([hanzo.ai/mugen](https://hanzo.ai/mugen) — Proprietary Zen 8 Enterprise):** Adaptive intelligence runtime across 6 timescales.
- **Satori ([hanzo.ai/satori](https://hanzo.ai/satori) — Adaptive Reasoning):** Zen 7 MoDE + **Sekai** + **Kai/Nio** + continual learning.

---

## Technical Reports & Citation

- **Unified Zen 7 Family Model Card:** [`MODEL_CARD.md`](../MODEL_CARD.md)
- **Architecture White Paper:** [paper/ZEN7_MODE_WHITEPAPER.md](../paper/ZEN7_MODE_WHITEPAPER.md) · [papers.hanzo.ai](https://papers.hanzo.ai)
- **Hanzo Deployment Case Study:** [paper/ZEN7_CASE_STUDY.md](../paper/ZEN7_CASE_STUDY.md)
- **Complete Zen 1–7 Family Overview:** [github.com/hanzoai/papers/blob/main/zen/zen_family_overview.pdf](https://github.com/hanzoai/papers/blob/main/zen/zen_family_overview.pdf)
- **Sibling Model Cards (Enso 1 · Zen 1–7 · Kai 1–2 · Jin 2 · Sekai 1):** [Enso 1 (`hanzoai/enso`)](https://github.com/hanzoai/enso/blob/main/MODEL_CARD.md) · [Kai 1 & Kai 2 (`hanzoai/kai`)](https://github.com/hanzoai/kai/blob/main/MODEL_CARD.md) · [Jin 2 (`hanzoai/jin`)](https://github.com/hanzoai/jin/blob/main/MODEL_CARD.md)
- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc. (501(c)(3))
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/) · [GitHub: zooqueen](https://github.com/zooqueen)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/) · [GitHub: zeekay](https://github.com/zeekay))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [api.hanzo.ai](https://api.hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo) · [github.com/hanzoai/zen7](https://github.com/hanzoai/zen7)
