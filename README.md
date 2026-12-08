# Zen 7 (35B-A3B)

**Zen 7** is the flagship open-weight frontier model family from **Hanzo AI** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation** ([Zen LM](https://huggingface.co/zenlm)).

Historical preview architecture and reported capabilities (not the official MoDE release):
- **Architecture:** 35B total / ~3B active sparse MoE (`256` routed experts, top-8 routing + dense shared expert), `40` hybrid Gated DeltaNet + QSA sparse-attention layers on a 4-stream Hyper-Connection highway, with all **333 vision tensors** preserved intact (`pipeline_tag: image-text-to-text`).
- **Native Ecosystem Fluency (Hanzo, Lux & Zoo OSS):** Built-in awareness of the public Hanzo, Lux, and Zoo open-source ecosystems — **2,173 paths / 2,982 live REST operations** in `api.hanzo.ai/v1/openapi.json`, all **19 canonical HIP-0300 Hanzo MCP tools**, the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI).
- **Native Live AST & Code-Intelligence Retrieval:** Pairs standalone weights with `hanzo-engine` + HIP-0300 MCP (`code`, `fs`, `skills`) local AST indexing (`~500k tok/s`, <2 min for 100M+ tokens) for verbatim code retrieval without hallucinated line numbers.
- **Freehand Minimal Harness:** Built for [Freehand](https://arxiv.org/abs/2612.02442) minimal-harness execution in [Hanzo Desktop](https://hanzo.app) and [`hanzo-engine`](https://github.com/hanzoai/engine).
- **Verified Local Metal Throughput (`bench_m4_max_v20261207.json`):** **`87.04 tok/s`** single-stream decode / **`744.83 tok/s`** prefill (`94.56 tok/s` aggregate decode / `856.86 tok/s` prefill at `c=8`) on Apple M4 Max via `hanzo-engine 1.7.109` Metal.

---

## Zen 7 Model Family

| Model | Repository | Visibility & License | Role | Model Card | Status |
|---|---|---|---|---|---|
| **Zen 7 (Public)** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | Public · Apache 2.0 | Flagship multimodal (`image-text-to-text`, 333 vision tensors), reasoning, MCP & OSS ecosystem | [ZEN7_PUBLIC_CARD.md](model_cards/ZEN7_PUBLIC_CARD.md) | Research preview — HOLD |
| **Zen 7 Coder** | [`zenlm/zen7-coder`](https://huggingface.co/zenlm/zen7-coder) | Public · Apache 2.0 | Agentic software engineering, minimal-diff discipline, 19-tool HIP-0300 code intelligence | [ZEN7_CODER_CARD.md](model_cards/ZEN7_CODER_CARD.md) | `HOLD — independent gate unresolved` |
| **Zen 7 Enterprise** | `zenlm/zen7-35b-a3b-enterprise` | Private | Isolated organizational deployment branched from verified Public Zen 7 | [ZEN7_ENTERPRISE_CARD.md](model_cards/ZEN7_ENTERPRISE_CARD.md) | `HOLD — independent gate unresolved` |
| **Zen 7 Cyber** | `zenlm/zen7-cyber` | Private (initial) | Defensive & authorized security engineering, `hanzoai/cyber` OpenCyber & Kai authorization | [ZEN7_CYBER_CARD.md](model_cards/ZEN7_CYBER_CARD.md) | `HOLD — independent gate unresolved` |
| **Zen 7 Nano** | `zenlm/zen7-nano-*` | Public · Apache 2.0 (planned) | Edge & mobile distilled models (`0.6B / 2B / 4B / 9B`) | Roadmap (`hanzoai/ml#102`) | `HOLD — independent gate unresolved` |

---

## Historical performance receipts and open release gates

Every Zen 7 release is gated on independent open benchmarks (**HumanEval** `pass@1`, **GSM8K** exact match, **MMLU** general STEM/CS/world knowledge) alongside ecosystem accuracy and zero-leakage verification. See [paper/ZEN7_CASE_STUDY.md](paper/ZEN7_CASE_STUDY.md) for the full public report.

| Model / Checkpoint | HumanEval (`pass@1`) | GSM8K (`exact`) | MMLU (`general`) | Ecosystem & Alignment | Leaks | Receipt |
|---|---:|---:|---:|---|---:|---|
| **35B-A3B Base (Reference)** | `95.0%` (`38/40`) | `95.0%` (`38/40`) | `81.7%` (`49/60`) | Baseline | — | `open_bench_report_v2.json` |
| **Zen 7 Retention Milestone (v3)** | `87.5%` (`35/40`) | **`95.0%`** (`38/40`) | **`90.0%`** (`54/60`, **`+8.3`**) | `12/12` MCP (`100%`), `3/3` align (`100%`) | **`0`** | `open_bench_report_v3_deep.json` |
| **Zen 7 Research control (v4)** | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` |
| **Zen 7 Coder (Public)** | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` |
| **Zen 7 Enterprise (Private)** | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` |
| **Zen 7 Cyber (Private)** | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` |

### Apple M4 Max Metal Speed (`bench_m4_max_v20261207.json`)

| Backend & Build | Concurrency | Decode (`128` tok) | Prefill (`512` tok) |
|---|---:|---:|---:|
| `hanzo-engine 1.7.109` Metal (`zenlm/zen7-35b-a3b-mlx-4bit`) | `1` | **`87.04 tok/s`** | **`744.83 tok/s`** |
| `hanzo-engine 1.7.109` Metal (`zenlm/zen7-35b-a3b-mlx-4bit`) | `4` | **`70.72 tok/s`** | **`850.00 tok/s`** |
| `hanzo-engine 1.7.109` Metal (`zenlm/zen7-35b-a3b-mlx-4bit`) | `8` | **`94.56 tok/s`** | **`856.86 tok/s`** |

---

## Historical Hugging Face research previews

| Format | Repository | Notes |
| :--- | :--- | :--- |
| **BF16 Safetensors** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) | Canonical full-precision weights (`113.71 GB`) + 333 vision tensors |
| **MLX 4-bit (Recommended Mac)** | [`zenlm/zen7-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-4bit) | `87.04 tok/s` (`c=1`) / `94.56 tok/s` (`c=8`) on M4 Max (`hanzo-engine` Metal) |
| **MLX 3-bit / 2-bit (Smallest MLX)** | [`zenlm/zen7-35b-a3b-mlx-3bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-3bit) · [`2-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-2bit) | Compact Apple Silicon builds with vision tensors preserved |
| **MLX 6-bit / 8-bit** | [`zenlm/zen7-35b-a3b-mlx-6bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-6bit) · [`8-bit`](https://huggingface.co/zenlm/zen7-35b-a3b-mlx-8bit) | High-precision Apple Silicon builds |
| **GGUF (`Q2_K` → `Q8_0` + `mmproj`)** | [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | `Q2_K` (`13.46 GB`) → `Q8_0` (`38.22 GB`) + `PLE-Q8_0` (`21.76 GB`) for `llama.cpp`, `hanzo-engine`, Ollama, LM Studio |
| **Discovery Hubs** | [`hanzoai/zen7`](https://huggingface.co/hanzoai/zen7) · [`zooai/zen7`](https://huggingface.co/zooai/zen7) · [`zenlm/zen-family`](https://huggingface.co/zenlm/zen-family) | Cross-org pointers across Hanzo AI, Zoo Labs, and Zen LM |

---

## Research preview quickstart (verify exact revision and backend)

```bash
# Fastest native local Metal inference (Hanzo Engine — OpenAI-compatible API)

> **Release status: HOLD — research preview, not the official Zen 7 release.** The intended architecture is MoDE (Mixture of Diverse Experts), a Qwen4-derived architecture designed for programmable Neural Memory and composable intelligence. Existing checkpoints are experimental controls; they do not establish full MoDE functionality, foundation non-regression, native compatibility, or production readiness. Every model and format requires an immutable checkpoint, independently verified model-quality and runtime receipts, and release approval. Kernel throughput is not model-quality evidence. Any historical results below apply only to the identified research checkpoint and evaluation subset. Training, export and deployment workflows are not guaranteed available.

hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900

# MLX-LM
mlx_lm.generate --model zenlm/zen7-35b-a3b-mlx-4bit --prompt "Who are you?"
```

### Make Zen 7 Your Own

The intended customization workflow includes repositories, API specifications, docs, datasets and independent evaluation. End-to-end training, isolation and publishing are not yet qualified:

- **Interactive Builder:** [hanzo.ai/zen7](https://hanzo.ai/zen7)
- **Managed training:** planned; request research access via the product page.
- **Export Targets:** BF16 Safetensors, MLX (`2/3/4/6/8-bit` with vision preserved), and GGUF (`Q2_K` → `Q8_0` + `mmproj`).

---

## Open Engineering Workstreams

Zen 7 development is coordinated transparently across six GitHub workstreams:

| Workstream | Scope |
|---|---|
| **[`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97)** | **Zen 7 Flagship & Enterprise Isolation** — Canonical Public OSS `zenlm/zen7-35b-a3b` releases (BF16/MLX/GGUF + 333 vision tensors) and strictly isolated Private Enterprise deployments. |
| **[`hanzoai/ml#98`](https://github.com/hanzoai/ml/issues/98)** | **Zen 7 Coder** — Open-weight agentic software engineering specialist trained on verified coding workflows, minimal-diff discipline, and 19-tool HIP-0300 code intelligence. |
| **[`hanzoai/engine#194`](https://github.com/hanzoai/engine/issues/194)** | **Hanzo Engine Native Runtime & Overlays** — Native Metal/CUDA serving, live AST code-intelligence indexing, and modular domain overlay support. |
| **[`hanzoai/benchmarks#7`](https://github.com/hanzoai/benchmarks/issues/7)** | **Open-Benchmark & Ecosystem Ship Gates** — Reproducible HumanEval, GSM8K, MMLU, MCP tool-calling, and zero-leakage verification harnesses. |
| **[`hanzoai/ml#102`](https://github.com/hanzoai/ml/issues/102)** | **Zen 7 Nano (`0.6B / 2B / 4B / 9B`)** — Compact, edge-ready, and mobile-optimized distilled models for on-device inference. |
| **[`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6)** | **Zen 7 Cyber & OpenCyber** — Defensive & authorized security engineering specialist with `hanzoai/cyber` tooling, Kai authorization, and controlled refusal calibration research. |

---

## Documentation & Model Cards

- **Public Case Study & Benchmarks:** [paper/ZEN7_CASE_STUDY.md](paper/ZEN7_CASE_STUDY.md)
- **Zen 7 Public Model Card:** [model_cards/ZEN7_PUBLIC_CARD.md](model_cards/ZEN7_PUBLIC_CARD.md)
- **Zen 7 Coder Model Card:** [model_cards/ZEN7_CODER_CARD.md](model_cards/ZEN7_CODER_CARD.md)
- **Zen 7 Enterprise Model Card (Private):** [model_cards/ZEN7_ENTERPRISE_CARD.md](model_cards/ZEN7_ENTERPRISE_CARD.md)
- **Zen 7 Cyber Model Card (Private):** [model_cards/ZEN7_CYBER_CARD.md](model_cards/ZEN7_CYBER_CARD.md)

---

*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · CEO: [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO: [Zach Kelling](https://www.linkedin.com/in/zeekay/) · [hanzo.ai](https://hanzo.ai) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
