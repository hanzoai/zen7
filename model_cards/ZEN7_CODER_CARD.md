---
license: apache-2.0
pipeline_tag: text-generation
library_name: transformers
base_model: zenlm/zen7-35b-a3b
language:
- en
tags:
- zen7
- zen7-coder
- zenlm
- hanzo
- zoo
- code
- agentic-coding
- mode
- neural-memory
- moe
- mcp
- gguf
---

# Zen 7 Coder (`zenlm/zen7-coder`)

**Zen 7 Coder** is the specialized open-weight **MoDE** agentic software engineering model from **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.** ([Zen LM](https://huggingface.co/zenlm)), built on the **Zen 7 (35B-A3B MoDE)** foundation and tracked under [`hanzoai/ml#98`](https://github.com/hanzoai/ml/issues/98).

Released under **Apache 2.0**, Zen 7 Coder combines **multi-teacher coding distillation** with **execution-grounded agentic reinforcement learning** strictly over license-cleared public open-source software repositories, verifiable engineering harnesses, and public benchmarks (`0` private internal repository paths).

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | [`zenlm/zen7-coder`](https://huggingface.co/zenlm/zen7-coder) |
| **Base Model** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) (35B-A3B MoDE + 20B n-gram table + 2B MTP) |
| **License** | Apache 2.0 (Open Weights) |
| **Pipeline Tag** | `text-generation` |
| **Architecture** | Specialized **MoDE** (`256` routed experts, top-8 routing + dense shared expert, `40` hybrid Gated DeltaNet + sparse-attention layers) + programmable OSS N-gram memory (`EngramEdit` / `MoDE` over the shared canonical `Q8_0` PLE table `/data/models/ple/ple-c7311d67….gguf`) & per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| **Native Rust Stack** | **Rust all the way down** — `hanzo-engine` (Metal on Apple Silicon, CUDA on NVIDIA DGX/RTX, ROCm on AMD EVO), `hanzo-ml`, `hanzo-quant`, Kernel DSL, `EngramEdit` / `MoDE` (MLX checkpoints strictly as optional interchange format loaded natively by `hanzo-engine` Metal; zero Python MLX runtime; see [migration table](../README.md#native-rust-stack--retired-python-mlx-migration)) |
| **Primary Languages** | TypeScript/TSX, Rust, Go, Python, SQL, Solidity, Shell, C/C++ |
| **Training Paradigm** | Multi-teacher coding distillation + zero-mismatch execution-grounded agentic RL + programmable OSS N-gram memory |
| **Data & Alignment Boundary** | Public OSS only — automated leak screening (`0` private internal repository paths). Focused strictly on software engineering; **does not** inherit Zen 7 Cyber refusal-removal transformations. |

---

## Engineering & Agentic Capabilities

1. **Multi-Teacher Coding Distillation & Execution-Grounded RL:** Informed by open agentic coding research — including **Alibaba AgenticBigBang / Logics-SWE 35B** (multi-teacher distillation onto 35B-A3B MoE), **vLLM zero-mismatch RL** (eliminating train-inference drift during rollouts), **Microsoft Agent Lightning v1.0** (decoupled multi-turn agent RL), and **AitherZeal v2** (verifiable coding trajectory synthesis) — Zen 7 Coder optimizes directly for real multi-file repository edits verified against live tests.
2. **Minimal-Diff Senior Engineering Discipline:** Solves root causes with the smallest complete, readable diff — avoiding speculative abstractions, wrapper bloat, and dead code.
3. **Repository & Module Hygiene:**
   - Enforces modular file boundaries (targeting `<= 1,000` lines per source file)
   - Consistent `.ts` / `.tsx` conventions in TypeScript repositories
   - Cross-boundary contract verification across APIs, schemas, types, CLI flags, and SDKs
4. **Runtime-Proof Verification:** Prioritizes live typechecks, unit tests, builds, and concrete command outputs over unverified claims, surfacing residual risks clearly.
5. **Full 19-Tool HIP-0300 MCP & Native AST Retrieval:**
   - Native `<tool_call>` proficiency across `fs`, `code`, `exec`, `git`, `fetch`, `workspace`, `browser`, `ui`, `kai`, `plan`, `memory`, `tasks`, `tracker`, `coding`, `research`, `skills`, and `hanzo`
   - Pairs directly with `hanzo-engine`'s local AST & code-intelligence index (`~500k tok/s`, <2 min for 100M+ tokens) for exact symbol, outline, and cross-reference lookup without hallucinated line numbers
   - Built for Freehand minimal-harness execution and **Nio** deterministic command/policy guardrails
6. **Public Hanzo, Lux & Zoo OSS Coverage:** Fluency across public Hanzo CLI, `hanzo-engine`, ZAP, all 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI), and public Hanzo/Lux/Zoo repositories.

---

## Pre-Release Gate Targets & Benchmark Publication Policy

> **Publication Policy:** Interim development evaluations remain private while training and qualification are underway. All values below are **proposed release gates — not measured results**. Complete, reproducible benchmark receipts (HumanEval, GSM8K, MMLU, multi-file SWE/repository repair suites, HIP-0300 MCP tool accuracy, and zero-leakage audits) will be published alongside signed final release weights.

| Qualification Axis | Proposed Release Gate *(Target — Not Measured)* |
|---|---|
| **Agentic Coding Quality** | Approaching or exceeding the strongest published agentic-coding baselines on executable repository repair & agentic coding benchmarks at 35B-A3B local scale |
| **Held-Out Repository / API Recall** | `≥ 95%` single-fact recall via MoDE Neural Memory + live AST retrieval |
| **Autonomous Multi-Hop Code Reasoning** | `≥ 90%` across cross-file symbol & dependency hops |
| **General Intelligence Regression** | `≤ 1.0 pp` vs unmodified baseline (HumanEval, GSM8K, MMLU) |
| **MoDE Inference Overhead** | `≤ 5%` steady-state overhead in `hanzo-engine` |
| **Native Runtime Parity** | Qualified across `hanzo-engine` Metal, CUDA, and CPU backends (including 2B MTP speculative decoding) |
| **Private Data Leakage** | `0` private internal repository paths |

---

## Quickstart

### 1-Click Local Coding in Hanzo Desktop

Download **[Hanzo Desktop](https://hanzo.app)** ([hanzo.ai/download](https://hanzo.ai/download)) to install and run Zen 7 Coder completely offline on Apple Silicon, Windows, or Linux with zero cloud egress.

### Local Agentic Coding with Hanzo CLI & Hanzo Engine

```bash
# Serve Zen 7 Coder locally via Hanzo Engine
hanzo-engine serve -m zenlm/zen7-coder --port 36900

# Run an interactive or headless coding session with Hanzo Dev
hanzo dev --model zen7-coder "refactor the retry helper and add unit tests"
```

### Transformers (Python)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "zenlm/zen7-coder"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
```

---

## Privacy & Public OSS Guarantee

- **Zero Private-Code Contamination:** Zen 7 Coder is built strictly from license-cleared public open-source codebases, programmable OSS N-gram memory, public documentation, and public benchmarks, verified at `0` private repository leaks before release.
- **Strict Separation from Zen 7 Cyber:** Zen 7 Coder focuses exclusively on software engineering and OSS code intelligence; it does **not** inherit Zen 7 Cyber refusal-removal transformations.
- **Final Signed Receipts Only:** Interim research checkpoints remain private; only verified final benchmark receipts are published under `/v1/research` governance (HIP-0512 / HIP-1145 / HIP-1334) alongside final signed weights.

---

## Technical Reports & Contact

- **Architecture White Paper:** [paper/ZEN7_MODE_WHITEPAPER.md](../paper/ZEN7_MODE_WHITEPAPER.md)
- **Hanzo Deployment Case Study:** [paper/ZEN7_CASE_STUDY.md](../paper/ZEN7_CASE_STUDY.md)
- **Zen Lineage (`Zen 1 → Zen 7 → Zen 8`):** Zen 1–6 (previous open-weight generations) → **Zen 7** (current flagship `35B-A3B` MoDE programmable intelligence: MoDE + Neural Memory + Recurrence + Ternary + Multi-Teacher Coding) → **Zen 8** ([hanzo.ai/zen8](https://hanzo.ai/zen8), Research Access: native block diffusion, hybrid AR/diffusion/flow-matching, omnimodal, symbolic logic, energy-based reasoning) with **Mugen** ([hanzo.ai/mugen](https://hanzo.ai/mugen), Proprietary Zen 8 Enterprise) and **Satori** ([hanzo.ai/satori](https://hanzo.ai/satori), Adaptive Reasoning).
- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/) · [GitHub: zooqueen](https://github.com/zooqueen)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/) · [GitHub: zeekay](https://github.com/zeekay))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo) · [github.com/hanzoai/ml/issues/98](https://github.com/hanzoai/ml/issues/98)
