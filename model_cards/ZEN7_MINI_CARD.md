---
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: transformers
base_model: zenlm/zen7-35b-a3b
language:
- en
tags:
- zen7
- zen7-mini
- zenlm
- hanzo
- zoo
- mode
- ternary
- qat
- compression
- neural-memory
- local-ai
- gguf
---

# Zen 7 Mini (`zenlm/zen7-mini`)

**Zen 7 Mini** is the ternary quantization-aware trained (**QAT**) compression edition of **Zen 7 (35B-A3B MoDE)** from **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.** ([Zen LM](https://huggingface.co/zenlm)).

Rather than shrinking parameter count prematurely, **Zen 7 Mini retains the full 35B-A3B MoDE architecture and compresses its intelligence via ternary QAT** — dramatically reducing local memory footprint and memory-bandwidth bottlenecks on consumer laptops, workstations, and edge servers while preserving flagship reasoning quality.

> **Sequencing & Release Gate Notice:** Zen 7 Mini is developed **strictly after the official Zen 7 MoDE teacher validates** all flagship quality gates, and **before Zen 7 Nano distillation** begins. All release targets below are **proposed release gates — not measured results**.

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | `zenlm/zen7-mini` *(sequenced after Zen 7 MoDE teacher validation)* |
| **Teacher Model** | Validated [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) (35B-A3B MoDE) |
| **License** | Apache 2.0 (Open Weights) |
| **Pipeline Tag** | `image-text-to-text` (333 multimodal vision tensors preserved) |
| **Architecture** | Same **35B-A3B MoDE** sparse backbone (`256` routed experts, top-8 routing + dense shared expert, `40` hybrid Gated DeltaNet + sparse-attention layers) + **20B** n-gram embedding table + **2B** MTP module |
| **Compression Method** | Ternary QAT against validated Zen 7 MoDE teacher + asymmetric three-component precision budget |
| **Native Rust Stack** | **Rust all the way down** — `hanzo-engine` (Metal on Apple Silicon, CUDA on NVIDIA DGX/RTX, ROCm on AMD EVO), `hanzo-ml`, `hanzo-quant`, Kernel DSL, `EngramEdit` / `MoDE`, shared canonical `Q8_0` PLE n-gram table (`/data/models/ple/ple-c7311d67….gguf`), and per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| **Checkpoint Formats** | GGUF + shared canonical `Q8_0` PLE, optional MLX checkpoint interchange (loaded natively by `hanzo-engine` Metal; zero Python MLX runtime), [Hanzo Desktop](https://hanzo.app) |

---

## Three-Component Precision Architecture

The Qwen4-based Zen 7 architecture contains three structurally distinct parameter components with different quantization sensitivities and memory-bandwidth profiles. Zen 7 Mini applies a **three-component precision strategy** rather than uniform naive quantization:

| Component | Parameter Scale | Precision Role in Zen 7 Mini | Rationale |
|---|---:|---|---|
| **1. Sparse MoE Backbone (`35B-A3B`)** | ~35B total (~3B active) | **Ternary QAT** for routed/shared linear projections; higher-precision routing gates, norms, and sensitive attention projections | Eliminates the primary VRAM and decode memory-bandwidth bottleneck while preserving MoDE expert specialization |
| **2. Per-Layer N-Gram Embedding Table (`20B`)** | ~20B sparse table | **Shared canonical `Q8_0` PLE n-gram table** (`/data/models/ple/ple-c7311d67….gguf`, host-tiered lookup decoupled from dense GPU VRAM) | Accessed sparsely per token (`O(1)` lookup); sharing one canonical `Q8_0` PLE shard across Zen 7 tiers avoids per-variant duplication while preserving full n-gram capacity |
| **3. Multi-Token Prediction Module (`2B` MTP)** | ~2B auxiliary head | **Higher-precision compact draft head** (BF16 / INT8 / FP8) | Small memory footprint relative to the backbone; preserving draft accuracy maximizes speculative acceptance rates (including DFlash-compatible block decoding) |

In addition, **Neural Memory** banks (`EngramEdit` / `MoDE`) and **per-expert BF16-sourced adapters** ($y_e = Q(W_e)x + s_e B_e (A_e x)$) mounted at inference time compose cleanly alongside quantized ternary weights in `hanzo-engine` (`hanzo-ml` / `hanzo-quant` / Kernel DSL) without dequantizing the backbone. All legacy Python MLX training/quant/serving scripts are retired to `_archive/` (see the [migration table](../README.md#native-rust-stack--retired-python-mlx-migration)).

---

## Pre-Release Gate Targets

> **Important:** All figures below are **proposed release gates — not measured results**. Interim research numbers remain private until signed release qualification is complete.

| Qualification Axis | Proposed Release Gate *(Target — Not Measured)* |
|---|---|
| **Ternary Compression Fidelity** | Within **`≤ 1.0 pp`** of FP32 / BF16 Zen 7 MoDE teacher across open benchmarks |
| **Held-Out Single-Fact Memory Recall** | `≥ 95%` |
| **Autonomous Multi-Hop Composition** | `≥ 90%` |
| **General Intelligence Regression** | `≤ 1.0 pp` vs unmodified baseline (HumanEval, GSM8K, MMLU) |
| **MoDE Inference Overhead** | `≤ 5%` steady-state overhead in `hanzo-engine` |
| **Native Runtime Parity** | Qualified bit-exact disabled bypass and ternary kernel parity in `hanzo-engine` |
| **Zero-Leakage Audit** | `0` private internal repository paths |

---

## Planned Deployment Quickstart

Once signed release weights clear all pre-release gates, Zen 7 Mini will be available for 1-click offline installation in **[Hanzo Desktop](https://hanzo.app)** and local serving via **`hanzo-engine`**:

```bash
# Serve Zen 7 Mini locally via Hanzo Engine (OpenAI-compatible /v1/chat/completions)
hanzo-engine serve -m zenlm/zen7-mini --port 36900

# Enable native local coding agent with zero cloud egress
hanzo dev --model zen7-mini "inspect the workspace and run the unit test suite"
```

---

## Role in the Zen 7 Compression Pipeline

1. **Zen 7 (`35B-A3B MoDE`):** Establish and validate the official flagship MoDE teacher.
2. **Zen 7 Mini (This Model — `35B-A3B Ternary QAT`):** Compress the validated flagship intelligence into a compact ternary-QAT footprint for mainstream local laptops and desktops without reducing architectural capacity.
3. **Zen 7 Nano (`0.6B–4B Distilled`):** Distill from the validated flagship/Mini lineage into ultra-small dense/sparse architectures for phones, embedded hardware, and in-browser WebGPU execution.

---

## Technical Reports & Contact

- **Architecture White Paper:** [paper/ZEN7_MODE_WHITEPAPER.md](../paper/ZEN7_MODE_WHITEPAPER.md)
- **Hanzo Deployment Case Study:** [paper/ZEN7_CASE_STUDY.md](../paper/ZEN7_CASE_STUDY.md)
- **Flagship Teacher Card:** [ZEN7_PUBLIC_CARD.md](ZEN7_PUBLIC_CARD.md)
- **Downstream Edge Card:** [ZEN7_NANO_CARD.md](ZEN7_NANO_CARD.md)
- **Zen Lineage (`Zen 1 → Zen 7 → Zen 8`):** Zen 1–6 (previous open-weight generations) → **Zen 7** (current flagship `35B-A3B` MoDE programmable intelligence, frozen around MoDE + Neural Memory + Recurrence + Ternary + Multi-Teacher Coding) → **Zen 8** ([hanzo.ai/zen8](https://hanzo.ai/zen8), Research Access: native block diffusion, hybrid AR/diffusion/flow-matching, omnimodal, symbolic logic, energy-based reasoning — not restricted to Qwen4), with **Mugen** ([hanzo.ai/mugen](https://hanzo.ai/mugen), Proprietary Zen 8 Enterprise) and **Satori** ([hanzo.ai/satori](https://hanzo.ai/satori), Adaptive Reasoning).
- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/) · [GitHub: zooqueen](https://github.com/zooqueen)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/) · [GitHub: zeekay](https://github.com/zeekay))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)
