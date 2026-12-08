# Zen 7 (35B-A3B MoDE)

**Zen 7** is the flagship open-weight frontier model family from **Hanzo AI** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation** ([Zen LM](https://huggingface.co/zenlm)).

All Zen 7 capabilities are delivered directly in standalone open weights under **Apache 2.0** with **zero external adapters required**:
- **Architecture (MoDE — Mixture of Diverse Experts):** 35B total / ~3B active sparse MoDE (`256` routed experts, top-8 routing + dense shared expert), `40` hybrid Gated DeltaNet + sparse-attention layers on a 4-stream Hyper-Connection highway, with all **333 vision tensors** preserved intact (`pipeline_tag: image-text-to-text`).
- **1-Click Local Private AI:** Download and run Zen open weights offline in one click inside **[Hanzo Desktop](https://hanzo.app)** or serve locally via **[`hanzo-engine`](https://github.com/hanzoai/engine)** — zero cloud egress, zero configuration, full OpenAI-compatible API.
- **Native Ecosystem Fluency (Hanzo, Lux & Zoo OSS):** Built-in awareness of the public Hanzo, Lux, and Zoo open-source ecosystems — **2,173 paths / 2,982 live REST operations** in `api.hanzo.ai/v1/openapi.json`, all **19 canonical HIP-0300 Hanzo MCP tools**, the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI).
- **Native Live AST & Code-Intelligence Retrieval:** Pairs standalone weights with `hanzo-engine` + HIP-0300 MCP (`code`, `fs`, `skills`) local AST indexing (`~500k tok/s`, <2 min for 100M+ tokens) for verbatim code retrieval without hallucinated line numbers.
- **Freehand Minimal Harness:** Built for [Freehand](https://arxiv.org/abs/2612.02442) minimal-harness execution in [Hanzo Desktop](https://hanzo.app) and [`hanzo-engine`](https://github.com/hanzoai/engine).
- **Verified Local Metal Throughput:** **`87.04 tok/s`** single-stream decode / **`744.83 tok/s`** prefill (`94.56 tok/s` aggregate decode / `856.86 tok/s` prefill at `c=8`) on Apple M4 Max via `hanzo-engine` Metal.

---

## Zen 7 Model Family

| Model | Repository | Visibility & License | Role | Model Card | Status |
|---|---|---|---|---|---|
| **Zen 7** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | Public · Apache 2.0 | Flagship 35B-A3B MoDE multimodal (`image-text-to-text`, 333 vision tensors), reasoning, MCP & OSS ecosystem | [ZEN7_PUBLIC_CARD.md](model_cards/ZEN7_PUBLIC_CARD.md) | Final Release Pipeline |
| **Zen 7 Mini** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) · [`GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | Public · Apache 2.0 | Compressed local 35B-A3B MoDE builds (MLX 2–8 bit & GGUF `Q2_K`–`Q8_0`) for 1-click desktop & laptop private AI | [ZEN7_PUBLIC_CARD.md](model_cards/ZEN7_PUBLIC_CARD.md) | Final Release Pipeline |
| **Zen 7 Nano** | `zenlm/zen7-nano-*` | Public · Apache 2.0 | Distilled edge & mobile models (`0.6B–4B`) for on-device private inference | Roadmap (`hanzoai/ml#102`) | Research Preview |
| **Zen 7 Coder** | [`zenlm/zen7-coder`](https://huggingface.co/zenlm/zen7-coder) | Public · Apache 2.0 | Agentic software engineering, minimal-diff discipline, 19-tool HIP-0300 code intelligence | [ZEN7_CODER_CARD.md](model_cards/ZEN7_CODER_CARD.md) | Final Release Pipeline |
| **Zen 7 Enterprise** | `zenlm/zen7-35b-a3b-enterprise` | Private · Commercial | Isolated organizational deployment branched strictly downstream from verified Public Zen 7 | [ZEN7_ENTERPRISE_CARD.md](model_cards/ZEN7_ENTERPRISE_CARD.md) | Private Alpha · [Enroll](https://hanzo.ai/beta) |
| **Zen 7 Cyber** | `zenlm/zen7-cyber` | Private · Authorized | Defensive & authorized security engineering, `hanzoai/cyber` OpenCyber & Kai authorization | [ZEN7_CYBER_CARD.md](model_cards/ZEN7_CYBER_CARD.md) | Private Alpha · [Enroll](https://hanzo.ai/beta) |
| **Satori** | Private Research Track | Private · Research | Next-generation frontier architecture & long-horizon reasoning research line | Private | Private Alpha · [Enroll](https://hanzo.ai/beta) |

---

## Verified Local Hardware Throughput & Benchmark Policy

### Benchmark Publication Policy

Interim development and research evaluations remain private while training and verification are in progress. **Final Zen 7 MoDE benchmark receipts** (independent open benchmarks — **HumanEval** `pass@1`, **GSM8K**, **MMLU** — alongside HIP-0300 MCP tool-calling accuracy and automated zero-leakage audits) will be published in full alongside the signed final release weights. See [paper/ZEN7_CASE_STUDY.md](paper/ZEN7_CASE_STUDY.md) for architecture and evaluation methodology.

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

# MLX-LM (Apple Silicon)
mlx_lm.generate --model zenlm/zen7-35b-a3b-mlx-4bit --prompt "Who are you?"
```

3. **Private Alpha & Researcher Enrollment:** Request access to **Zen 7 Enterprise**, **Zen 7 Cyber**, and **Satori** at **[hanzo.ai/beta](https://hanzo.ai/beta)**.

---

## Official Hugging Face Releases

| Format | Repository | Notes |
| :--- | :--- | :--- |
| **BF16 Safetensors** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | Canonical full-precision weights (`113.71 GB`) + 333 vision tensors |
| **MLX 4-bit (Recommended Mac)** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) | `87.04 tok/s` (`c=1`) / `94.56 tok/s` (`c=8`) on M4 Max (`hanzo-engine` Metal) |
| **MLX 3-bit / 2-bit (Compact MLX)** | [`zenlm/zen7-35b-a3b-mlx-3bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) · [`2-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) | Compact Apple Silicon builds with vision tensors preserved |
| **MLX 6-bit / 8-bit** | [`zenlm/zen7-35b-a3b-mlx-6bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) · [`8-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit) | High-precision Apple Silicon builds |
| **GGUF (`Q2_K` → `Q8_0` + `mmproj`)** | [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | `Q2_K` (`13.46 GB`) → `Q8_0` (`38.22 GB`) + `mmproj` for `hanzo-engine`, `llama.cpp`, Ollama, LM Studio |
| **Discovery Hubs** | [`hanzoai/zen7`](https://huggingface.co/hanzoai/zen7) · [`zooai/zen7`](https://huggingface.co/zooai/zen7) · [`zenlm/zen-family`](https://huggingface.co/zenlm/zen-family) | Cross-org pointers across Hanzo AI, Zoo Labs, and Zen LM |

---

## Make Zen 7 Your Own

Customize Apache 2.0 `zenlm/zen7-35b-a3b` on your own repositories, OpenAPI specs, Markdown docs, or Hugging Face datasets with built-in open-benchmark verification gates, tenant-isolated execution, and direct Hugging Face publishing:

- **Interactive Builder:** [hanzo.ai/zen7](https://hanzo.ai/zen7)
- **Researcher & Alpha Enrollment:** [hanzo.ai/beta](https://hanzo.ai/beta)
- **Managed Training Studio:** [platform.hanzo.ai/train/new?base=zenlm/zen7-35b-a3b](https://platform.hanzo.ai/train/new?base=zenlm/zen7-35b-a3b)
- **Export Targets:** BF16 Safetensors, MLX (`2/3/4/6/8-bit` with vision preserved), and GGUF (`Q2_K` → `Q8_0` + `mmproj`).

---

## Open Engineering Workstreams

Zen 7 engineering is coordinated transparently across six public GitHub workstreams:

| Workstream | Scope |
|---|---|
| **[`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97)** | **Zen 7 Flagship & Enterprise Isolation** — Canonical Public OSS `zenlm/zen7-35b-a3b` releases (BF16/MLX/GGUF + 333 vision tensors) and strictly isolated Private Alpha Enterprise deployments. |
| **[`hanzoai/ml#98`](https://github.com/hanzoai/ml/issues/98)** | **Zen 7 Coder** — Open-weight agentic software engineering specialist trained on verified coding workflows, minimal-diff discipline, and 19-tool HIP-0300 code intelligence. |
| **[`hanzoai/engine#194`](https://github.com/hanzoai/engine/issues/194)** | **Hanzo Engine Native Runtime** — Native Metal/CUDA serving, live AST code-intelligence indexing, and 1-click Desktop model execution. |
| **[`hanzoai/benchmarks#7`](https://github.com/hanzoai/benchmarks/issues/7)** | **Open-Benchmark & Ecosystem Ship Gates** — Reproducible HumanEval, GSM8K, MMLU, MCP tool-calling, and zero-leakage verification harnesses. |
| **[`hanzoai/ml#102`](https://github.com/hanzoai/ml/issues/102)** | **Zen 7 Nano (`0.6B–4B`)** — Compact, edge-ready, and mobile-optimized distilled models for on-device private inference. |
| **[`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6)** | **Zen 7 Cyber & OpenCyber (Private Alpha)** — Defensive & authorized security engineering specialist with `hanzoai/cyber` tooling, Kai authorization, and calibrated refusal controls. |

---

## Documentation & Model Cards

- **Public Architecture & Performance Case Study:** [paper/ZEN7_CASE_STUDY.md](paper/ZEN7_CASE_STUDY.md)
- **Zen 7 Public Model Card:** [model_cards/ZEN7_PUBLIC_CARD.md](model_cards/ZEN7_PUBLIC_CARD.md)
- **Zen 7 Coder Model Card:** [model_cards/ZEN7_CODER_CARD.md](model_cards/ZEN7_CODER_CARD.md)
- **Zen 7 Enterprise Model Card (Private Alpha):** [model_cards/ZEN7_ENTERPRISE_CARD.md](model_cards/ZEN7_ENTERPRISE_CARD.md)
- **Zen 7 Cyber Model Card (Private Alpha):** [model_cards/ZEN7_CYBER_CARD.md](model_cards/ZEN7_CYBER_CARD.md)

---

*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · CEO: [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO: [Zach Kelling](https://www.linkedin.com/in/zeekay/) · [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
