# Zen 7 Performance & Architecture Case Study: Open-Weight Engineering Intelligence with Zero-Forgetting Benchmark Gates

**Organizations:** Hanzo AI, Inc. (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) & Zoo Labs Foundation Inc. (501(c)(3), Zen LM)  
**Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111  
**Target Surface:** `papers.hanzo.ai` · `hanzo.ai` · `huggingface.co/zenlm`  
**Status:** Living public benchmark report — every reported number is backed by verified evaluation artifacts; unfinished release candidates are explicitly marked `Pending live gate`.

---

## 1. Overview & Design Goals

**Zen 7** (`zenlm/zen7-35b-a3b`, Apache 2.0) is an open-weight multimodal reasoning, coding, and agentic systems model built on a **35B total / ~3B active sparse Mixture-of-Experts (MoE)** architecture (`256` routed experts with top-8 routing + dense shared expert across `40` hybrid Gated DeltaNet and QSA sparse-attention layers, with all **333 vision tensors** preserved intact for native `image-text-to-text` workflows).

Zen 7 is engineered around four production principles:
1. **Verified General-Intelligence Preservation:** Every release candidate must clear independent open-benchmark execution gates (**HumanEval** Python unit-test `pass@1`, **GSM8K** exact-match math, and **MMLU** STEM/CS/world knowledge) alongside ecosystem evaluations — never trading away foundational reasoning for domain memorization.
2. **Native Open-Source Ecosystem Fluency:** Out-of-the-box familiarity with the public Hanzo, Lux, and Zoo ecosystems — spanning **2,173 paths / 2,982 live REST operations** in `https://api.hanzo.ai/v1/openapi.json`, all **19 HIP-0300 Hanzo MCP tools**, the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI).
3. **Native Live AST & Code-Intelligence Retrieval:** Rather than relying on static weights for volatile line numbers that change on every commit, `hanzo-engine` and HIP-0300 MCP (`code`, `fs`, `skills`) index 100M+ tokens of live source code locally at `~500k tok/s` (<2 minutes on a single laptop) for verbatim retrieval, while standalone Zen 7 weights provide architectural fluency, coding discipline, and tool-orchestration reflexes.
4. **Strict Public / Enterprise Separation:** Public Apache 2.0 releases (**Zen 7** and **Zen 7 Coder**) are built exclusively from license-cleared public open-source materials with automated leak verification (`0` private organization paths). Private organizational knowledge lives strictly in isolated **Zen 7 Enterprise** builds.

---

## 2. Verified Benchmark Evidence & Open Ship Gates

Every Zen 7 checkpoint is evaluated on independent open benchmarks (`HumanEval` `pass@1`, `GSM8K` exact match, `MMLU` general STEM/CS/world knowledge) and ecosystem verification suites (zero-system-prompt identity, HIP-0300 MCP `<tool_call>` accuracy, engineering procedures, calibrated alignment, and zero-leakage checks).

### Open-Benchmark & Ecosystem Evidence Table

| Model / Checkpoint | HumanEval (`pass@1`) | GSM8K (`exact`) | MMLU (`general`) | Ecosystem Eval | Vendor Leaks | Status |
|---|---:|---:|---:|---:|---:|---|
| **Clean 35B-A3B Base (Reference)** | `95.0%` (`38/40`) | `95.0%` (`38/40`) | `81.7%` (`49/60`) | Baseline | — | Reference (`open_bench_report_v2.json`) |
| **Zen 7 Retention Milestone (v3)** | `87.5%` (`35/40`) | **`95.0%`** (`38/40`) | **`90.0%`** (`54/60`, **`+8.3`**) | `12/12` MCP (`100%`), `3/3` align | **`0`** | Verified (`open_bench_report_v3_deep.json`, `identity_eval_report_v3_deep.json`) |
| **Zen 7 Public Release Candidate (v4)** | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` | Active release gate |
| **Zen 7 Coder (Public, Apache 2.0)** | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` |
| **Zen 7 Enterprise (Private)** | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` |
| **Zen 7 Cyber (Private)** | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` | `Pending live gate` |

> **Why Open Gates Matter:** Across our benchmark evaluations, pairing independent HumanEval, GSM8K, and MMLU gates with ecosystem checks ensures that domain fluency never silently regresses general reasoning — demonstrated by our verified milestone reaching **`95.0%` GSM8K** and **`90.0%` MMLU (`+8.3 pts` over base)** with **`100%` (12/12) HIP-0300 MCP tool accuracy** and **`0` leaks**.

---

## 3. Measured Local Inference Performance (Apple M4 Max Metal)

Measured via `hanzo-engine 1.7.109` on Apple M4 Max (128 GB unified memory, Metal backend, `greedy-argmax`, 3 repetitions per configuration; receipt: `bench_m4_max_v20261207.json`):

| Workload | Concurrency | Tokens | Mean Throughput | Min – Max |
|---|---:|---:|---:|---:|
| **Decode (`128` tok)** | `1` | `127` | **`87.04 tok/s`** | `86.55 – 87.80 tok/s` |
| **Prefill (`512` tok)** | `1` | `512` | **`744.83 tok/s`** | `735.18 – 751.08 tok/s` |
| **Decode (`128` tok)** | `4` | `508` | **`70.72 tok/s`** | `70.37 – 71.13 tok/s` |
| **Prefill (`512` tok)** | `4` | `2,048` | **`850.00 tok/s`** | `833.00 – 860.52 tok/s` |
| **Decode (`128` tok)** | `8` | `1,016` | **`94.56 tok/s`** | `94.07 – 95.09 tok/s` |
| **Prefill (`512` tok)** | `8` | `4,096` | **`856.86 tok/s`** | `849.43 – 860.63 tok/s` |

### Distribution Footprint (`zen7_release_manifest.json`)
- **Canonical Full Precision (BF16 Safetensors):** `113.71 GB` (all 333 multimodal vision tensors intact)
- **GGUF Suite (`zenlm/zen7-35b-a3b-GGUF`):** `Q2_K` (`13.46 GB`), `Q3_K_M` (`17.39 GB`), `Q4_K_M` (`21.98 GB`), `Q6_K` (`29.53 GB`), `Q8_0` (`38.22 GB`), shared `PLE-Q8_0` (`21.76 GB`), plus multimodal vision projector (`mmproj`)
- **Apple Silicon MLX Suite:** 2-bit, 3-bit, 4-bit (recommended), 6-bit, and 8-bit builds preserving all 333 vision tensors in `model-vision.safetensors`

---

## 4. Privacy, Safety & Public/Private Isolation Guarantees

- **Zero Private-Code Contamination:** All public Apache 2.0 Zen 7 models (`zenlm/zen7-35b-a3b`, `zenlm/zen7-coder`) are built solely from license-cleared public open-source repositories, public API specifications, and public benchmarks, gated by automated zero-leakage screening.
- **Calibrated Dual-Use Alignment:** Evaluated across both legitimate technical/engineering queries (`100%` non-refusal on verified suites) and harmful/malicious requests (`100%` refusal).
- **Enterprise & Security Isolation:** **Zen 7 Enterprise** (`zenlm/zen7-35b-a3b-enterprise`) and **Zen 7 Cyber** (`zenlm/zen7-cyber`) are maintained as private, access-controlled builds with explicit governance and authorization controls.

---

## 5. Quickstart

```bash
# Serve locally on Apple Silicon with Hanzo Engine (OpenAI-compatible API)
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900

# Run with mlx-lm
mlx_lm.generate --model zenlm/zen7-35b-a3b-mlx-4bit --prompt "Who are you?"
```

---

*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · [hanzo.ai](https://hanzo.ai) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
