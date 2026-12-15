# Zen 7 (35B-A3B MoDE)

**Zen 7** is the flagship open-weight frontier model family from **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc. (501(c)(3))** ([Zen LM](https://huggingface.co/zenlm)).

- **Unified Model Card:** [`MODEL_CARD.md`](MODEL_CARD.md) (complete Zen 7 family, verified recurrent-loop & `+Jin 2` receipts, provenance & qualification status)
- **White Papers & Zen 1–7 Lineage:** [papers.hanzo.ai](https://papers.hanzo.ai) · [Zen 7 Architecture White Paper](paper/ZEN7_MODE_WHITEPAPER.md) · [Complete Zen 1–7 Family Overview (`hanzoai/papers`)](https://github.com/hanzoai/papers/blob/main/zen/zen_family_overview.pdf)
- **Hosted API & Sibling Model Cards (Enso 1 · Zen 1–7 · Kai 1–2 · Jin 2 · Sekai 1):** [api.hanzo.ai](https://api.hanzo.ai) · [Enso 1 (`hanzoai/enso`)](https://github.com/hanzoai/enso/blob/main/MODEL_CARD.md) · [Kai 1 & Kai 2 (`hanzoai/kai`)](https://github.com/hanzoai/kai/blob/main/MODEL_CARD.md) · [Jin 2 (`hanzoai/jin`)](https://github.com/hanzoai/jin/blob/main/MODEL_CARD.md) *(successor to Jin 1 I-JEPA / Saccade-JEPA; Jin 2 → Sekai 1 spatial world-state integration on roadmap)*

Built on a three-component **35B-A3B** foundation (`35B-A3B` sparse MoE backbone + `20B` Per-Layer N-Gram Embedding table + Dec 7 `2B` Multi-Token Prediction module) and extended with **MoDE (Mixture of Diverse Experts)**, **Neural Memory**, **Neural Patches**, and **Kai / Nio** deterministic policy separation, Zen 7 delivers standalone open weights under **Apache 2.0** with **zero external adapters required**:

- **Architecture (MoDE — Mixture of Diverse Experts):** `35B` total / `~3B` active sparse MoDE (`256` routed experts, top-8 routing + dense shared expert), `40` hybrid Gated DeltaNet + sparse-attention layers on a 4-stream Hyper-Connection highway, `20B` frozen n-gram table, `2B` MTP module, and all **333 vision tensors** preserved intact (`pipeline_tag: image-text-to-text`).
- **Rust All the Way Down:** Native Rust execution across the entire lifecycle — **`hanzo-engine`** (Metal on Apple Silicon, CUDA on NVIDIA GPUs, ROCm on AMD GPUs), **`hanzo-ml`**, **`hanzo-quant`**, **Kernel DSL**, **`EngramEdit` / `MoDE`**, a single **shared canonical `Q8_0` PLE n-gram table** (`/data/models/ple/ple-c7311d67….gguf`), and **per-expert BF16-sourced adapters** ($y_e = Q(W_e)x + s_e B_e (A_e x)$). MLX checkpoints are strictly an **optional checkpoint interchange format** loaded natively by `hanzo-engine` on Metal — zero Python MLX runtime dependencies.
- **1-Click Local Private AI:** Download and run Zen open weights offline in one click inside **[Hanzo Desktop](https://hanzo.app)** or serve locally via **[`hanzo-engine`](https://github.com/hanzoai/engine)** — zero cloud egress, zero configuration, full OpenAI-compatible API.
- **Native Ecosystem Fluency (Hanzo, Lux & Zoo OSS):** Built-in awareness of the public Hanzo, Lux, and Zoo open-source ecosystems — **2,173 paths / 2,982 live REST operations** in `api.hanzo.ai/v1/openapi.json`, all **19 canonical HIP-0300 Hanzo MCP tools**, the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI).
- **Native Live AST & Code-Intelligence Retrieval:** Pairs standalone weights with `hanzo-engine` + HIP-0300 MCP (`code`, `fs`, `skills`) local AST indexing (`~500k tok/s`, <2 min for 100M+ tokens) for verbatim code retrieval without hallucinated line numbers.
- **Freehand Minimal Harness & Kai/Nio Policy Separation:** Built for [Freehand](https://arxiv.org/abs/2612.02442) minimal-harness execution with deterministic **Nio** Rust policy enforcement decoupled from neural generation.
- **Verified Local Metal Throughput:** **`87.04 tok/s`** single-stream decode / **`744.83 tok/s`** prefill (`94.56 tok/s` aggregate decode / `856.86 tok/s` prefill at `c=8`) on Apple M4 Max via `hanzo-engine` Metal.

---

## Run Zen 7 locally

```bash
npm i -g hanzo
hanzo model run zen7
```

Downloads the right weights for your machine, then serves a private OpenAI-compatible `/v1` endpoint. No account, no cloud egress. Full guide: <https://docs.hanzo.ai/docs/services/engine/zen7>

| Machine | `zen7` downloads | Disk |
|---|---|---:|
| Apple Silicon | MLX 4-bit *(optional checkpoint interchange format loaded natively by `hanzo-engine` Metal)* | 31.5 GB |
| Linux, Windows, Intel Mac | GGUF Q4_K_M + shared canonical `Q8_0` PLE shard (`/data/models/ple/ple-c7311d67….gguf`) | 43.7 GB |

Pick another quant with `zen7:<variant>`: `mlx-{2,3,4,6,8}bit` (17.7 / 24.6 / 31.5 / 45.2 / 59.1 GB; the 2-bit build was incoherent in our test, use 4-bit or higher) or `gguf-{q2_k,q3_k_m,q4_k_m,q6_k,q8_0}` (35.2 / 39.2 / 43.7 / 51.3 / 60.0 GB, each including the 21.8 GB PLE shard). Budget memory at roughly the download size plus context cache.

Weights, all Apache 2.0 (see NOTICE for the base architecture):
[BF16 safetensors, 113.7 GB](https://huggingface.co/zenlm/zen7-35b-a3b) ·
[GGUF Q2_K to Q8_0](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) ·
MLX [2](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) / [3](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) / [4](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) / [6](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) / [8](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit)-bit

Direct engine: `hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit`. One-click: [Hanzo Desktop](https://hanzo.app).

## Canonical Zen 7 Model Family

| Model | Repository | Visibility & License | Role | Model Card | Status |
|---|---|---|---|---|---|
| **Zen 7** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | Public · Apache 2.0 | Flagship `35B-A3B` MoDE intelligence (`image-text-to-text`, 333 vision tensors, official MoDE teacher) | [ZEN7_PUBLIC_CARD.md](model_cards/ZEN7_PUBLIC_CARD.md) | Final Release Pipeline |
| **Zen 7 Mini** | `zenlm/zen7-mini` *(sequenced after Zen 7 teacher)* | Public · Apache 2.0 | Same `35B-A3B`, ternary QAT compression — compresses validated Zen 7 intelligence (built after MoDE teacher validates, before Nano) | [ZEN7_MINI_CARD.md](model_cards/ZEN7_MINI_CARD.md) | Post-Teacher Compression |
| **Zen 7 Nano** | `zenlm/zen7-nano-*` | Public · Apache 2.0 | Distilled `0.6B–4B` for mobile, embedded, and in-browser WebGPU private inference (`hanzoai/ml#102`) | [ZEN7_NANO_CARD.md](model_cards/ZEN7_NANO_CARD.md) | Post-Mini Distillation |
| **Zen 7 Coder** | [`zenlm/zen7-coder`](https://huggingface.co/zenlm/zen7-coder) | Public · Apache 2.0 | Specialized MoDE for agentic software engineering & programmable OSS N-gram memory (strictly isolated from private repos; no Cyber refusal-removal transformations) | [ZEN7_CODER_CARD.md](model_cards/ZEN7_CODER_CARD.md) | Final Release Pipeline |
| **Zen 7 Enterprise** | `zenlm/zen7-35b-a3b-enterprise` | Private · Commercial | Private **Neural Memory** & versioned **Neural Patches** for tenant-isolated organizational intelligence | [ZEN7_ENTERPRISE_CARD.md](model_cards/ZEN7_ENTERPRISE_CARD.md) | Private Alpha · [Enroll](https://hanzo.ai/beta) |
| **Zen 7 Cyber** | `zenlm/zen7-cyber` | Private · Authorized | Specialized MoDE for defensive & authorized cybersecurity paired with OpenCyber & **Kai / Nio** | [ZEN7_CYBER_CARD.md](model_cards/ZEN7_CYBER_CARD.md) | Private Alpha · [Enroll](https://hanzo.ai/beta) |
| **Satori** | [hanzo.ai/satori](https://hanzo.ai/satori) | Private · Adaptive Reasoning | Adaptive Reasoning (`Zen 7 MoDE + Sekai + Kai/Nio + continual learning`) | [hanzo.ai/satori](https://hanzo.ai/satori) | Research Access · [Enroll](https://hanzo.ai/beta) |
| **Mugen** | [hanzo.ai/mugen](https://hanzo.ai/mugen) | Private · Enterprise | Proprietary **Zen 8** Enterprise — adaptive intelligence runtime across 6 timescales | [hanzo.ai/mugen](https://hanzo.ai/mugen) | Research Access · [Enroll](https://hanzo.ai/beta) |

---

## Zen Generation Lineage: Zen 1 → Zen 7 → Zen 8

| Generation | Scope & Architecture | Access |
|---|---|---|
| **Zen 1 – Zen 6** | Earlier open-weight Zen LM generations across dense, MoE, coding, and multimodal baselines | Open Weights ([Zen LM](https://huggingface.co/zenlm)) |
| **Zen 7 *(Current Flagship)*** | Current flagship programmable **MoDE** generation (`35B-A3B` MoDE + Neural Memory + Ternary Mini + Coder + Nano + Enterprise + Cyber; frozen scope) | [hanzo.ai/zen7](https://hanzo.ai/zen7) · Apache 2.0 & Private Alpha |
| **Zen 8 *(Early Research Access)*** | Next-generation open architecture — native block diffusion, hybrid AR/diffusion/flow-matching, omnimodal (Text/Code/Image/Video/Audio/3D/Tables/Graphs), symbolic logic & exact solvers, energy-based reasoning (not restricted to Zen 7) | [hanzo.ai/zen8](https://hanzo.ai/zen8) · Early Research Access |
| **Mugen *(Proprietary Zen 8 Enterprise)*** | Adaptive intelligence runtime across 6 timescales | [hanzo.ai/mugen](https://hanzo.ai/mugen) · Research Access |
| **Satori *(Adaptive Reasoning)*** | Zen 7 MoDE + **Sekai** + **Kai/Nio** + continual learning | [hanzo.ai/satori](https://hanzo.ai/satori) · Research Access |

---

## Pre-Release Qualification Gates & Verified Local Throughput

### Benchmark Publication Policy

Interim development and research evaluations remain private while training and qualification are in progress. All figures below are **proposed release gates — not measured results**. Complete, independently reproducible benchmark receipts under `/v1/research` (**HIP-0512**, **HIP-1145**, **HIP-1334**) will be published in full alongside signed final release weights:

- **Held-Out Single-Fact Memory Recall:** `≥ 95%` *(target)*
- **Autonomous Multi-Hop Composition:** `≥ 90%` *(target)*
- **General Intelligence Regression:** `≤ 1.0 pp` on HumanEval, GSM8K, and MMLU *(target)*
- **MoDE Inference Latency Overhead:** `≤ 5%` steady-state overhead in `hanzo-engine` *(target)*
- **Ternary Compression Fidelity (Zen 7 Mini):** Within `≤ 1.0 pp` of FP32 teacher *(target)*
- **Agentic Coding Quality (Zen 7 Coder):** Approaching or exceeding the strongest published agentic-coding baselines *(target)*
- **Native Runtime Parity & Zero Leakage:** Qualified across `hanzo-engine` Metal/CUDA/CPU with `0` private repo leaks *(target)*

### Verified Apple M4 Max Metal Throughput

Measured on Apple M4 Max (128 GB unified memory) via `hanzo-engine` Metal backend (`zenlm/zen7-35b-a3b-mlx-4bit`, `greedy-argmax`):

| Backend & Model | Concurrency | Decode (`128` tok) | Prefill (`512` tok) |
|---|---:|---:|---:|
| `hanzo-engine` Metal (`zenlm/zen7-35b-a3b-mlx-4bit`) | `1` | **`87.04 tok/s`** | **`744.83 tok/s`** |
| `hanzo-engine` Metal (`zenlm/zen7-35b-a3b-mlx-4bit`) | `4` | **`70.72 tok/s`** | **`850.00 tok/s`** |
| `hanzo-engine` Metal (`zenlm/zen7-35b-a3b-mlx-4bit`) | `8` | **`94.56 tok/s`** | **`856.86 tok/s`** |

---

## 1-Click Local Private AI

Running frontier open-weight models privately on your own hardware requires no terminal or manual configuration:

1. **Hanzo Desktop ([hanzo.app](https://hanzo.app) · [hanzo.ai/download](https://hanzo.ai/download)):** Download the native macOS, Windows, or Linux app, open **Models**, and click **Download** on any Zen open-weight build. Choose **Continue without login** for 100% offline local AI with zero cloud telemetry.
2. **Hanzo Engine CLI (Native Metal / CUDA / CPU — OpenAI-Compatible API):**

```bash
# Fastest native local Metal inference (OpenAI-compatible /v1/chat/completions)
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900

```

3. **Private Alpha & Researcher Enrollment:** Request access to **Zen 7 Enterprise**, **Zen 7 Cyber**, and **Satori** at **[hanzo.ai/beta](https://hanzo.ai/beta)**.

---

## Official Hugging Face Releases

| Format | Repository | Notes |
| :--- | :--- | :--- |
| **BF16 Safetensors** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | Canonical full-precision weights (`113.71 GB`) + 333 vision tensors; source for per-expert adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| **GGUF (`Q2_K` → `Q8_0` + shared `Q8_0` PLE + `mmproj`)** | [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | `Q2_K` (`13.46 GB`) → `Q8_0` (`38.22 GB`) + shared canonical `Q8_0` PLE (`/data/models/ple/ple-c7311d67….gguf`) + `mmproj` for `hanzo-engine` (Metal/CUDA/ROCm) |
| **MLX 4-bit *(Optional Checkpoint Interchange)*** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) | Loaded natively by `hanzo-engine` Metal (`87.04 tok/s` `c=1` / `94.56 tok/s` `c=8` on M4 Max); zero Python MLX runtime |
| **MLX 2/3/6/8-bit *(Optional Checkpoint Interchange)*** | [`2-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) · [`3-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) · [`6-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) · [`8-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit) | Optional Apple Silicon checkpoint interchange builds with vision tensors preserved; served via `hanzo-engine` Metal |
| **Discovery Hubs** | [`hanzoai/zen7`](https://huggingface.co/hanzoai/zen7) · [`zooai/zen7`](https://huggingface.co/zooai/zen7) · [`zenlm/zen-family`](https://huggingface.co/zenlm/zen-family) | Cross-org pointers across Hanzo AI, Zoo Labs, and Zen LM |

---

## Native Pure-Rust Workspace & Retired Python Runtime

Zen 7 runs **100% pure Rust all the way down** with **zero Python runtime dependencies** across serving (`hanzo-engine` on Metal / CUDA / ROCm), training & per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$ in `hanzo-ml`), quantization (`hanzo-quant`), Kernel DSL, programmable memory (`EngramEdit` / `MoDE` over the shared canonical `Q8_0` PLE table `/data/models/ple/ple-c7311d67….gguf`), and this repository's native Rust Cargo workspace (`crates/zen7-core/`).

```bash
# Run all pure-Rust unit, integration, and zero-Python regression guard tests
cargo test --workspace

# Run Clippy static checks across all targets (0 warnings)
cargo clippy --workspace --all-targets -- -D warnings

# Inspect 35B-A3B 1.75 bpp ternary footprint, mixed-precision policy, and Enso routing via CLI
cargo run -p zen7-core -- footprint
cargo run -p zen7-core -- policy model.layers.12.mlp.experts.42.gate_proj.weight mini
cargo run -p zen7-core -- route coding 16384
```

### Pure-Rust Crate Architecture (`crates/zen7-core/`)

| Module | Replaces | Responsibility |
|---|---|---|
| `crates/zen7-core/src/adaptive.rs` | `zen7_adaptive.py` | Phase VI §21 hidden-state confidence probes (`p_correct`, `p_pass_improves`, `p_budget_exhaustion`, `p_needs_tool_or_kb`), Platt/temperature calibration, cost-benefit extra-pass policy (`should_run_extra_pass`), and Q4 delta KV compression |
| `crates/zen7-core/src/ternary.rs` | `zen7_ternary.py` | Phase VII §22–§24 **1.75 bpp** base-3 trit packing (`pack_trits_128` / `unpack_trits_128`: 26B trits + 2B FP16 scale per 128 weights), orthogonal `fwht_128`, sensitivity-aware mixed-precision policy table, and $W_{\text{eff}} = Q(W) + UV^T + S + \Delta W_{\text{domain}}$ decomposition |
| `crates/zen7-core/src/memory_gate.rs` | EngramEdit / MoDE spec | Phase II §6 & Phase VIII §25–§26 conditional memory gating ($h_{\text{out}} = h_{\text{base}} + \sum_j g_j(h, k)\Delta E_j(k)$) with fail-closed namespace authorization, domain-isolation zero-contribution guarantee, hash-collision detection, and atomic bit-exact overlay unmount |
| `crates/zen7-core/src/router.rs` | `enso_router.py` | Enso variant routing (`Flagship` / `Mini` / `Coder` / `Cyber`), extreme-context engine selection (`32K`–`10M`), prefix-sticky rendezvous node selection, and deterministic failover |
| `crates/zen7-core/src/dataset.rs` | `dataset_zen7.py`, `dataset_zen7_identity.py`, `zen7_align.py` | JSONL dataset/alignment schema, calibrated orthogonal refusal guardrails, and strict license-provenance validator (rejects unlicensed datasets) |
| `crates/zen7-core/tests/no_python_guard.rs` | `tests/test_no_python_mlx.py` | Automated Rust regression guard (`test_zero_python_ml_runtime`) failing CI if any `.py` file exists outside `_archive/` or any active file imports `torch`, `mlx`, `mlx_lm`, `transformers`, or `vllm` |

### Archived Legacy Python Scripts → Native Rust Replacements

| Retired / Archived Python Script | Canonical Native Rust Replacement |
|---|---|
| `zen7_adaptive.py`, `zen7_ternary.py`, `enso_router.py`, `zen7_align.py`, `dataset_zen7.py`, `dataset_zen7_identity.py`, `test_zen7_unified.py`, `tests/test_no_python_mlx.py` | `crates/zen7-core/` (`cargo test --workspace`) + `test_zero_python_ml_runtime` |
| `eval_zen7_identity.py`, `run_zen7_factorial_loop.py` | Native Rust qualification & benchmark crates (`cargo test --workspace`) + `hanzo-engine` |
| `_archive/zen7_runtime.py` | `hanzo-engine` (Metal / CUDA / ROCm) + Kernel DSL + `MoDE` |
| `_archive/test_zen7_runtime.py` | `hanzo-engine` & `hanzo-ml` Rust tests (`cargo test`) + `crates/zen7-core/tests/no_python_guard.rs` |
| `_archive/eval_zen7_validation.py` | Native Rust evaluation harness against `hanzo-engine` (`/v1/chat/completions`) |
| `_archive/train_zen7_pass_bias.py` | `hanzo-ml` (`MoDE` / `EngramEdit` pass-conditioned routing) |
| `_archive/train_zen7_identity.py` | `hanzo-ml` + per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| `_archive/bake_zen7_release.py` | `hanzo-ml` + `EngramEdit` / `MoDE` + `hanzo-quant` (shared `Q8_0` PLE `/data/models/ple/ple-c7311d67….gguf`) |
| `_archive/export_and_publish_zen7.py` | `hanzo-quant` (GGUF + optional MLX checkpoint interchange) + `hf` CLI |
| `_archive/VALIDATION_REPORT.md` | `/v1/research` Rust verification receipts (`HIP-0512`, `HIP-1145`, `HIP-1334`) |

---

## Technical Papers & Model Cards

### Technical Reports
- **Unified Family Model Card:** [MODEL_CARD.md](MODEL_CARD.md) — Complete Zen 7 family index, verified Blackwell recurrent-loop (`passes=1` vs `passes=3`) and `+Jin 2` trajectory receipts, provenance & qualification status, and cross-links across the five-pillar Hanzo cognitive stack.
- **Public Architecture White Paper:** [paper/ZEN7_MODE_WHITEPAPER.md](paper/ZEN7_MODE_WHITEPAPER.md) — MoDE, Neural Memory inference contract, adaptive recurrence, 3-component compression, multi-teacher coding roadmap, Kai/Nio policy separation, and pre-release gates.
- **Public Hanzo Deployment Case Study:** [paper/ZEN7_CASE_STUDY.md](paper/ZEN7_CASE_STUDY.md) — Deploying Zen 7 MoDE across Hanzo Desktop, CLI/SDK & HIP-0300 MCP, Coder, Kai/Nio, Enterprise Private Neural Memory, and `/v1/research`.
- **Hanzo Papers & Zen 1–7 Family Overview:** [papers.hanzo.ai](https://papers.hanzo.ai) · [Complete Zen 1–7 Overview (`hanzoai/papers/zen`)](https://github.com/hanzoai/papers/blob/main/zen/zen_family_overview.pdf)

### Model Cards (All 6 Zen 7 Tiers + Satori)
- **Zen 7 (Flagship 35B-A3B MoDE):** [model_cards/ZEN7_PUBLIC_CARD.md](model_cards/ZEN7_PUBLIC_CARD.md)
- **Zen 7 Mini (35B-A3B Ternary QAT Compression):** [model_cards/ZEN7_MINI_CARD.md](model_cards/ZEN7_MINI_CARD.md)
- **Zen 7 Nano (Distilled 0.6B–4B Edge / Mobile / Browser):** [model_cards/ZEN7_NANO_CARD.md](model_cards/ZEN7_NANO_CARD.md)
- **Zen 7 Coder (Agentic Software Engineering MoDE):** [model_cards/ZEN7_CODER_CARD.md](model_cards/ZEN7_CODER_CARD.md)
- **Zen 7 Enterprise (Private Neural Memory · Private Alpha):** [model_cards/ZEN7_ENTERPRISE_CARD.md](model_cards/ZEN7_ENTERPRISE_CARD.md)
- **Zen 7 Cyber (Defensive Security + Kai/Nio · Private Alpha):** [model_cards/ZEN7_CYBER_CARD.md](model_cards/ZEN7_CYBER_CARD.md)
- **Zen 8 (Next-Generation Open Architecture · Research Access):** [hanzo.ai/zen8](https://hanzo.ai/zen8)
- **Mugen (Proprietary Zen 8 Enterprise):** [hanzo.ai/mugen](https://hanzo.ai/mugen)
- **Satori (Adaptive Reasoning):** [hanzo.ai/satori](https://hanzo.ai/satori)

---

## Open Engineering Workstreams

Zen 7 engineering is coordinated transparently across six public GitHub workstreams:

| Workstream | Scope |
|---|---|
| **[`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97)** | **Zen 7 Flagship & Enterprise Isolation** — Canonical Public OSS `zenlm/zen7-35b-a3b` releases (BF16/MLX/GGUF + 333 vision tensors), Zen 7 Mini compression, and strictly isolated Private Alpha Enterprise deployments. |
| **[`hanzoai/ml#98`](https://github.com/hanzoai/ml/issues/98)** | **Zen 7 Coder** — Open-weight agentic software engineering specialist via multi-teacher distillation, execution-grounded RL, and 19-tool HIP-0300 code intelligence. |
| **[`hanzoai/engine#194`](https://github.com/hanzoai/engine/issues/194)** | **Hanzo Engine Native Runtime** — Native Metal/CUDA serving, MoDE Neural Memory execution, 2B MTP / DFlash decoding, live AST indexing, and 1-click Desktop execution. |
| **[`hanzoai/benchmarks#7`](https://github.com/hanzoai/benchmarks/issues/7)** | **Open-Benchmark & Ecosystem Ship Gates** — Reproducible HumanEval, GSM8K, MMLU, MCP tool-calling, and zero-leakage verification harnesses under `/v1/research`. |
| **[`hanzoai/ml#102`](https://github.com/hanzoai/ml/issues/102)** | **Zen 7 Nano (`0.6B–4B`)** — Compact mobile, embedded, and in-browser distilled models built downstream of Zen 7 Mini. |
| **[`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6)** | **Zen 7 Cyber & OpenCyber (Private Alpha)** — Defensive & authorized security engineering specialist with `hanzoai/cyber` tooling and **Kai / Nio** deterministic authorization. |

---

## Make Zen 7 Your Own

Customize Apache 2.0 `zenlm/zen7-35b-a3b` on your own repositories, OpenAPI specs, Markdown docs, or Hugging Face datasets with built-in open-benchmark verification gates, tenant-isolated execution, and direct Hugging Face publishing:

- **Interactive Builder:** [hanzo.ai/zen7](https://hanzo.ai/zen7)
- **Researcher & Alpha Enrollment:** [hanzo.ai/beta](https://hanzo.ai/beta)
- **Managed Training Studio:** [platform.hanzo.ai/train/new?base=zenlm/zen7-35b-a3b](https://platform.hanzo.ai/train/new?base=zenlm/zen7-35b-a3b)

---

*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · CEO: [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO: [Zach Kelling](https://www.linkedin.com/in/zeekay/) · [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
