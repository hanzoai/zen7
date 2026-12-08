# Zen 7 Architecture & Local Performance Case Study: Open-Weight Engineering Intelligence

**Organizations:** Hanzo AI, Inc. (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) & Zoo Labs Foundation Inc. (501(c)(3), Zen LM)  
**Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111  
**Target Surface:** `papers.hanzo.ai` · `docs.hanzo.ai` · `hanzo.ai` · `huggingface.co/zenlm`  
**Status:** Public architecture & hardware performance report. Final Zen 7 MoDE benchmark receipts will be published alongside signed final release weights; interim research evaluations remain private until release.

---

## 1. Overview & Design Goals

**Zen 7** (`zenlm/zen7-35b-a3b`, Apache 2.0) is an open-weight multimodal reasoning, coding, and agentic systems model built on a **35B total / ~3B active sparse Mixture-of-Diverse-Experts (MoDE)** architecture (`256` routed experts with top-8 routing + dense shared expert across `40` hybrid Gated DeltaNet and sparse-attention layers, with all **333 vision tensors** preserved intact for native `image-text-to-text` workflows).

Zen 7 is engineered around four production principles:
1. **Verified General-Intelligence Preservation:** Final signed releases clear independent open-benchmark execution gates (**HumanEval** Python unit-test `pass@1`, **GSM8K** exact-match math, and **MMLU** STEM/CS/world knowledge) alongside ecosystem evaluations — never trading away foundational reasoning for domain memorization.
2. **Native Open-Source Ecosystem Fluency:** Out-of-the-box familiarity with the public Hanzo, Lux, and Zoo ecosystems — spanning **2,173 paths / 2,982 live REST operations** in `https://api.hanzo.ai/v1/openapi.json`, all **19 HIP-0300 Hanzo MCP tools**, the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI).
3. **Native Live AST & Code-Intelligence Retrieval:** Rather than relying on static weights for volatile line numbers that change on every commit, `hanzo-engine` and HIP-0300 MCP (`code`, `fs`, `skills`) index 100M+ tokens of live source code locally at `~500k tok/s` (<2 minutes on a single laptop) for verbatim retrieval, while standalone Zen 7 weights provide architectural fluency, coding discipline, and tool-orchestration reflexes.
4. **Strict Public / Private Separation:** Public Apache 2.0 releases (**Zen 7**, **Zen 7 Mini**, **Zen 7 Nano**, and **Zen 7 Coder**) are built exclusively from license-cleared public open-source materials with automated leak verification (`0` private organization paths). Private organizational knowledge and authorized security workflows live strictly in isolated **Zen 7 Enterprise** (Private Alpha), **Zen 7 Cyber** (Private Alpha), and **Satori** (Private Alpha) tracks.

---

## 2. Zen 7 Model Family Hierarchy

| Model | Scope | Visibility & License | Status |
|---|---|---|---|
| **Zen 7** | 35B-A3B MoDE flagship multimodal (`image-text-to-text`, 333 vision tensors), reasoning & MCP | Public · Apache 2.0 | Final Release Pipeline |
| **Zen 7 Mini** | 35B-A3B compressed local builds (MLX 2–8 bit, GGUF `Q2_K`–`Q8_0`) for 1-click desktop & laptop AI | Public · Apache 2.0 | Final Release Pipeline |
| **Zen 7 Nano** | `0.6B–4B` distilled edge & mobile models for on-device private inference | Public · Apache 2.0 | Research Preview |
| **Zen 7 Coder** | Agentic software engineering specialist with minimal-diff discipline & HIP-0300 MCP fluency | Public · Apache 2.0 | Final Release Pipeline |
| **Zen 7 Enterprise** | Tenant-isolated enterprise edition branched downstream from verified Public Zen 7 | Private · Commercial | Private Alpha · [hanzo.ai/beta](https://hanzo.ai/beta) |
| **Zen 7 Cyber** | Defensive & authorized security engineering with OpenCyber (`hanzoai/cyber`) & Kai authorization | Private · Authorized | Private Alpha · [hanzo.ai/beta](https://hanzo.ai/beta) |
| **Satori** | Next-generation frontier architecture & long-horizon reasoning research line | Private · Research | Private Alpha · [hanzo.ai/beta](https://hanzo.ai/beta) |

---

## 3. Benchmark Publication Policy & Ship Gates

To prevent confusion from early or unfinished development snapshots, interim research metrics remain private during active training and verification.

Every signed public Zen 7 MoDE release publishes complete, reproducible verification receipts alongside its final weights covering:
- **Independent Open Benchmarks:** HumanEval (`pass@1` execution), GSM8K (exact match), and MMLU (STEM, CS, and general knowledge).
- **Ecosystem & Tool-Calling Verification:** Zero-system-prompt Zen 7 identity, 19-tool HIP-0300 MCP `<tool_call>` accuracy, and engineering workflow discipline.
- **Zero-Leakage & Safety Audits:** Automated screening confirming `0` private repository paths and calibrated dual-use refusal behavior.

---

## 4. Measured Local Inference Performance (Apple M4 Max Metal)

Measured via `hanzo-engine` on Apple M4 Max (128 GB unified memory, native Metal backend, `greedy-argmax`, 3 repetitions per configuration on `zenlm/zen7-35b-a3b-mlx-4bit`):

| Workload | Concurrency | Tokens | Mean Throughput | Min – Max |
|---|---:|---:|---:|---:|
| **Decode (`128` tok)** | `1` | `127` | **`87.04 tok/s`** | `86.55 – 87.80 tok/s` |
| **Prefill (`512` tok)** | `1` | `512` | **`744.83 tok/s`** | `735.18 – 751.08 tok/s` |
| **Decode (`128` tok)** | `4` | `508` | **`70.72 tok/s`** | `70.37 – 71.13 tok/s` |
| **Prefill (`512` tok)** | `4` | `2,048` | **`850.00 tok/s`** | `833.00 – 860.52 tok/s` |
| **Decode (`128` tok)** | `8` | `1,016` | **`94.56 tok/s`** | `94.07 – 95.09 tok/s` |
| **Prefill (`512` tok)** | `8` | `4,096` | **`856.86 tok/s`** | `849.43 – 860.63 tok/s` |

### Distribution Footprint
- **Canonical Full Precision (BF16 Safetensors):** `113.71 GB` (all 333 multimodal vision tensors intact)
- **GGUF Suite (`zenlm/zen7-35b-a3b-GGUF`):** `Q2_K` (`13.46 GB`), `Q3_K_M` (`17.39 GB`), `Q4_K_M` (`21.98 GB`), `Q6_K` (`29.53 GB`), `Q8_0` (`38.22 GB`), plus multimodal vision projector (`mmproj`)
- **Apple Silicon MLX Suite:** 2-bit, 3-bit, 4-bit (recommended), 6-bit, and 8-bit builds preserving all 333 vision tensors in `model-vision.safetensors`

---

## 5. Privacy, Safety & Public/Private Isolation Guarantees

- **Zero Private-Code Contamination:** All public Apache 2.0 Zen 7 models (`zenlm/zen7-35b-a3b`, `zenlm/zen7-coder`, Zen 7 Mini, Zen 7 Nano) are built solely from license-cleared public open-source repositories, public API specifications, and public benchmarks, gated by automated zero-leakage screening.
- **Calibrated Dual-Use Alignment:** Evaluated across both legitimate technical/engineering queries and harmful/malicious requests to minimize false refusals while preserving hard safety boundaries.
- **Enterprise & Security Isolation:** **Zen 7 Enterprise**, **Zen 7 Cyber**, and **Satori** are maintained as Private Alpha access-controlled builds with explicit governance and authorization controls.

---

## 6. 1-Click Local Private AI Quickstart

Download and run Zen open weights privately with zero terminal setup inside **[Hanzo Desktop](https://hanzo.app)** ([hanzo.ai/download](https://hanzo.ai/download)), or serve directly via `hanzo-engine`:

```bash
# Serve locally on Apple Silicon with Hanzo Engine (OpenAI-compatible API)
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900

# Run with mlx-lm
mlx_lm.generate --model zenlm/zen7-35b-a3b-mlx-4bit --prompt "Who are you?"
```

Researchers and enterprise teams can apply for Private Alpha access (Zen 7 Enterprise, Zen 7 Cyber, Satori) at **[hanzo.ai/beta](https://hanzo.ai/beta)**.

---

*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
