---
license: apache-2.0
pipeline_tag: text-generation
library_name: transformers
base_model: zenlm/zen7-35b-a3b
language:
- en
tags:
- zen7
- zen7-nano
- zenlm
- hanzo
- zoo
- distilled
- edge-ai
- mobile
- embedded
- webgpu
- browser
- local-ai
- mcp
---

# Zen 7 Nano (`zenlm/zen7-nano-*`)

**Zen 7 Nano** is the ultra-compact (`0.6B–4B` parameter) distilled model tier of the **Zen 7** family from **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.** ([Zen LM](https://huggingface.co/zenlm)), tracked under [`hanzoai/ml#102`](https://github.com/hanzoai/ml/issues/102).

Designed specifically for **mobile devices, embedded systems, and in-browser (WebGPU/WASM) private execution**, Zen 7 Nano brings Zen 7's tool-calling fluency, structured reasoning, and local privacy guarantees to hardware where even a compressed 35B model cannot fit.

> **Sequencing & Release Gate Notice:** Zen 7 Nano is built **strictly downstream after the official Zen 7 MoDE teacher and Zen 7 Mini ternary QAT tier validate**. All targets below are **proposed release gates — not measured results**.

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repositories** | `zenlm/zen7-nano-0.6b` · `zenlm/zen7-nano-2b` · `zenlm/zen7-nano-4b` *(Roadmap — [`hanzoai/ml#102`](https://github.com/hanzoai/ml/issues/102))* |
| **Teacher Lineage** | Distilled from validated **Zen 7 (35B-A3B MoDE)** & **Zen 7 Mini** |
| **License** | Apache 2.0 (Open Weights) |
| **Parameter Tiers** | `0.6B` (ultra-edge / browser / IoT), `2B` (mobile / offline assistant), `4B` (high-capability on-device & laptop edge) |
| **Native Rust Stack** | **Rust all the way down** — `hanzo-engine` (Metal on Apple Silicon, CUDA on NVIDIA DGX/RTX, ROCm on AMD EVO), `hanzo-ml`, `hanzo-quant`, Kernel DSL, `EngramEdit` / `MoDE`, teacher shared canonical `Q8_0` PLE (`/data/models/ple/ple-c7311d67….gguf`), and per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| **Target Surfaces** | iOS / Android mobile runtimes, embedded Linux / ARM64 SBCs, in-browser WebGPU, [Hanzo Desktop](https://hanzo.app), `hanzo-engine` (MLX checkpoints strictly as optional interchange format loaded natively by `hanzo-engine` Metal; zero Python MLX runtime) |
| **Ecosystem Scope** | Public Hanzo, Lux, and Zoo open-source ecosystems only (`0` private internal repository paths) |

---

## Intended Use Cases

1. **On-Device Mobile & Offline Assistants:** Instant, battery-conscious private inference on smartphones and tablets with zero network dependency.
2. **In-Browser WebGPU Intelligence:** Client-side document drafting, structured extraction, and UI workflows running directly inside browser memory with zero server round-trips.
3. **Embedded & Edge Robotics / IoT:** Low-latency structured tool dispatch, local command parsing, and edge telemetry triage on constrained ARM64/NPU hardware.
4. **Fast Local Speculative & Routing Companion:** Lightweight classification, intent routing, and local draft assistance paired with `hanzo-engine` and deterministic **Nio** policy guards.

---

## Distillation & Compression Design

- **Teacher-First Discipline:** Distillation runs only after the flagship **Zen 7 (35B-A3B MoDE)** and **Zen 7 Mini** teachers pass all open-benchmark and ecosystem release gates, avoiding distilling unverified intermediate checkpoints.
- **Logit & Trajectory Distillation (`hanzo-ml` + `hanzo-quant`):** Combines teacher logit distillation from the `hanzo-ml` pipeline with verified HIP-0300 `<tool_call>` schemas, concise structured reasoning traces, and native Rust quantization export (INT4 / ternary GGUF, optional MLX checkpoint interchange for `hanzo-engine` Metal, and WebGPU packs). Legacy Python MLX scripts are retired to `_archive/` (see the [migration table](../README.md#native-rust-stack--retired-python-mlx-migration)).
- **Zero-Adapter Standalone Footprint:** Delivered as standalone weights requiring no external runtime adapters, while optionally pairing with `hanzo-engine` local retrieval and **Nio** policy enforcement.

---

## Pre-Release Gate Targets

> **Important:** All figures below are **proposed release gates — not measured results**. Interim experiments remain private until final signed weights are published.

| Qualification Axis | Proposed Release Gate *(Target — Not Measured)* |
|---|---|
| **General Reasoning Retention (Size-Adjusted)** | Within `≤ 1.0 pp` of matched-scale open baseline on HumanEval, GSM8K, and MMLU |
| **Ternary / Low-Bit Export Parity** | Within `≤ 1.0 pp` of FP32 / BF16 student checkpoint |
| **HIP-0300 Structured Tool Calling** | Qualified valid schema generation across core local MCP tools |
| **Native Runtime Parity** | Qualified across `hanzo-engine` Metal, CPU, mobile, and WebGPU execution paths |
| **Private Data Leakage** | `0` private internal repository paths |

---

## Planned Deployment Quickstart

Once signed release weights clear qualification gates:

```bash
# Serve Zen 7 Nano locally on lightweight CPU/Metal hardware via Hanzo Engine
hanzo-engine serve -m zenlm/zen7-nano-4b --port 36900
```

Or download directly in one click inside **[Hanzo Desktop](https://hanzo.app)** for zero-configuration offline execution.

---

## Technical Reports & Contact

- **Architecture White Paper:** [paper/ZEN7_MODE_WHITEPAPER.md](../paper/ZEN7_MODE_WHITEPAPER.md)
- **Hanzo Deployment Case Study:** [paper/ZEN7_CASE_STUDY.md](../paper/ZEN7_CASE_STUDY.md)
- **Upstream Teacher & Compression Cards:** [ZEN7_PUBLIC_CARD.md](ZEN7_PUBLIC_CARD.md) · [ZEN7_MINI_CARD.md](ZEN7_MINI_CARD.md)
- **Public Tracking Issue:** [`hanzoai/ml#102`](https://github.com/hanzoai/ml/issues/102)
- **Zen Lineage (`Zen 1 → Zen 7 → Zen 8`):** Zen 1–6 (previous open-weight generations) → **Zen 7** (current flagship `35B-A3B` MoDE programmable intelligence) → **Zen 8** ([hanzo.ai/zen8](https://hanzo.ai/zen8), next-generation open architecture) with **Mugen** ([hanzo.ai/mugen](https://hanzo.ai/mugen), Proprietary Zen 8 Enterprise) and **Satori** ([hanzo.ai/satori](https://hanzo.ai/satori), Adaptive Reasoning).
- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/) · [GitHub: zooqueen](https://github.com/zooqueen)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/) · [GitHub: zeekay](https://github.com/zeekay))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)
