# Deploying Zen 7 MoDE Across Hanzo AI

**Public Deployment & Architecture Case Study**  
**Organizations:** Hanzo AI, Inc. (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) & Zoo Labs Foundation Inc. (501(c)(3), [Zen LM](https://huggingface.co/zenlm))  
**Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111  
**Target Surface:** `papers.hanzo.ai` · `docs.hanzo.ai` · `hanzo.ai` · `huggingface.co/zenlm`  
**Companion Technical Report:** [ZEN7_MODE_WHITEPAPER.md](ZEN7_MODE_WHITEPAPER.md)  
**Status:** Public systems architecture and hardware serving case study. All qualification thresholds below are explicitly marked as **proposed release gates — not measured results**; final signed benchmark receipts will be published alongside signed release weights.

---

## 1. Executive Summary

Modern developer platforms and enterprise engineering teams face a recurring operational dilemma: hosted frontier APIs create data-sovereignty, latency, and unit-economics barriers, while static open-weight models struggle to stay synchronized with fast-moving APIs, private repositories, multi-tool CLI harnesses, and strict authorization rules.

Across Hanzo AI's own developer and enterprise stack — spanning **[Hanzo Desktop](https://hanzo.app)**, **[`hanzo-engine`](https://github.com/hanzoai/engine)**, the native Rust **Hanzo CLI & 5 official SDKs**, the **19-tool HIP-0300 MCP surface**, **OpenCyber (`hanzoai/cyber`)**, and **`/v1/research`** — **Zen 7 (35B-A3B MoDE)** is architected to solve this gap without compromising general intelligence or data isolation.

Built on a three-component **35B-A3B** foundation (`35B-A3B` sparse MoE backbone + `20B` n-gram embedding table + Dec 7 `2B` MTP module) with all **333 multimodal vision tensors** intact, Zen 7 unifies six production pillars:
1. **1-Click Local Private AI** inside Hanzo Desktop and `hanzo-engine`.
2. **Native Hanzo CLI, SDK & 19-Tool HIP-0300 MCP Workflows** paired with live local AST retrieval.
3. **Multi-Teacher Agentic Coding Specialization** (**Zen 7 Coder**).
4. **Kai + Nio Deterministic Policy Guardrails** separating learned risk triage from hard Rust enforcement.
5. **Tenant-Isolated Enterprise Private Neural Memory** via versioned **Neural Patches**.
6. **Reproducible `/v1/research` Scientific Governance** under **HIP-0512**, **HIP-1145**, and **HIP-1334**.

---

## 2. Canonical Product Deployment Map

| Tier | Deployment Surface at Hanzo | Role | Visibility & License |
|---|---|---|---|
| **Zen 7** | `hanzo-engine`, Hanzo Desktop, Cloud Gateway | Flagship `35B-A3B` MoDE multimodal & reasoning teacher | Public · Apache 2.0 |
| **Zen 7 Mini** | Consumer laptops & workstations | Same `35B-A3B`, ternary QAT compression (built after Zen 7 MoDE teacher validates, before Nano) | Public · Apache 2.0 |
| **Zen 7 Nano** | Mobile, embedded ARM64 & browser WebGPU | Distilled `0.6B–4B` ultra-edge private inference | Public · Apache 2.0 |
| **Zen 7 Coder** | `hanzo dev`, IDE & CI/CD harnesses | Specialized MoDE for multi-file agentic software engineering | Public · Apache 2.0 |
| **Zen 7 Enterprise** | Sovereign on-prem / private VPC Kubernetes | Tenant-isolated Private **Neural Memory** & versioned **Neural Patches** | Private Alpha · Commercial |
| **Zen 7 Cyber** | Isolated security engagements (`hanzoai/cyber`) | Specialized MoDE defensive security + **Kai / Nio** authorization | Private Alpha · Authorized |
| **Satori** | Adaptive Reasoning & long-horizon autonomous workflows | Zen 7 MoDE + **Sekai** + **Kai/Nio** + continual learning ([hanzo.ai/satori](https://hanzo.ai/satori)) | Research Access |
| **Mugen** | Next-generation sovereign enterprise deployment | Proprietary **Zen 8** Enterprise — adaptive intelligence runtime across 6 timescales ([hanzo.ai/mugen](https://hanzo.ai/mugen)) | Research Access |

### Zen Generation Lineage: `Zen 1 → Zen 7 → Zen 8`

- **Zen 1 – Zen 6:** Earlier open-weight generations.
- **Zen 7 ([hanzo.ai/zen7](https://hanzo.ai/zen7)):** Current flagship programmable **MoDE** generation (`35B-A3B` MoDE + Neural Memory + Ternary Mini + Coder + Nano + Enterprise + Cyber; frozen scope).
- **Zen 8 ([hanzo.ai/zen8](https://hanzo.ai/zen8) — Early Research Access):** Next-generation open architecture (native block diffusion, hybrid AR/diffusion/flow-matching, omnimodal Text/Code/Image/Video/Audio/3D/Tables/Graphs, symbolic logic & exact solvers, energy-based reasoning — not restricted to Zen 7).
- **Mugen ([hanzo.ai/mugen](https://hanzo.ai/mugen) — Proprietary Zen 8 Enterprise):** Adaptive intelligence runtime across 6 timescales.
- **Satori ([hanzo.ai/satori](https://hanzo.ai/satori) — Adaptive Reasoning):** Zen 7 MoDE + **Sekai** + **Kai/Nio** + continual learning.

---

## 3. Pillar 1: Local Private AI in Hanzo Desktop & `hanzo-engine`

Hanzo Desktop ([hanzo.app](https://hanzo.app)) turns open-weight frontier inference into a one-click desktop experience:
- **Zero-Config Offline Privacy:** Users open **Models**, click **Download** on Zen 7 open weights, and select **Continue without login** for 100% offline chat, document analysis, multimodal screenshot inspection, and coding with zero cloud telemetry.
- **Native OpenAI-Compatible Serving (`hanzo-engine`):** Runs native Metal, CUDA, and CPU backends (`hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900`), ready to leverage the Dec 7 **2B MTP** weights, **DFlash** block-parallel decoding, and **AMD Zen 7 fused kernels** as native runtime support qualifies.

### Verified Local Hardware Throughput (Apple M4 Max Metal)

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
- **GGUF Suite (`zenlm/zen7-35b-a3b-GGUF`):** `Q2_K` (`13.46 GB`), `Q3_K_M` (`17.39 GB`), `Q4_K_M` (`21.98 GB`), `Q6_K` (`29.53 GB`), `Q8_0` (`38.22 GB`), plus `mmproj`
- **Apple Silicon MLX Suite *(Optional Checkpoint Interchange)*:** 2-bit, 3-bit, 4-bit (recommended), 6-bit, and 8-bit checkpoint builds loaded natively via `hanzo-engine` Metal (zero Python MLX runtime), preserving all 333 vision tensors in `model-vision.safetensors`
- **Upcoming Compression Tiers:** **Zen 7 Mini** (35B-A3B ternary QAT with three-component precision across the 35B backbone, 20B n-gram table, and 2B MTP head) followed downstream by **Zen 7 Nano** (`0.6B–4B`).

---

## 4. Pillar 2: Hanzo CLI/SDK & 19-Tool HIP-0300 MCP Agentic Workflows

Engineering assistants fail in production when they hallucinate CLI flags, invent REST endpoints, or quote stale line numbers from months-old training checkpoints. Hanzo deploys Zen 7 with a clean division of labor:

1. **Ecosystem Fluency in Standalone Weights & MoDE Memory:**
   - Native awareness of **2,173 paths / 2,982 live REST operations** in `https://api.hanzo.ai/v1/openapi.json`.
   - Structured `<tool_call>` fluency across all **19 canonical HIP-0300 Hanzo MCP tools** (`fs`, `code`, `exec`, `git`, `fetch`, `workspace`, `browser`, `computer`, `ui`, `kai`, `think`, `plan`, `memory`, `tasks`, `tracker`, `coding`, `research`, `skills`, `hanzo`).
   - Coverage of the native Rust `hanzo` CLI, `hanzo-engine`, ZAP, and all 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI).
2. **Live Local AST Code-Intelligence Retrieval:**
   - Rather than baking volatile file line numbers into static parameters, `hanzo-engine` indexes 100M+ tokens of local source code in `< 2 minutes` (`~500k tok/s`) so Zen 7 retrieves exact verbatim symbols, outlines, and cross-references on demand.
3. **Freehand Minimal-Harness Execution:**
   - Built for [Freehand](https://arxiv.org/abs/2612.02442) minimal-harness orchestration, keeping tool prompts lean and maximizing effective context for code and diffs.

---

## 5. Pillar 3: Multi-Teacher Coding Specialization (`Zen 7 Coder`)

To deliver frontier software engineering inside a locally deployable `35B-A3B` footprint, **Zen 7 Coder** (`hanzoai/ml#98`) aligns with four proven open-research pillars:
- **Multi-Teacher Distillation (`Alibaba AgenticBigBang / Logics-SWE 35B`):** Absorbs complementary coding styles, debugging heuristics, and multi-file refactoring patterns across multiple strong teachers into one `35B-A3B` MoDE student.
- **Zero-Mismatch Agentic RL (`vLLM zero-mismatch RL` + `Microsoft Agent Lightning v1.0`):** Keeps rollout inference and gradient updates numerically aligned across decoupled multi-turn repository sandboxes.
- **Execution-Verified Trajectories (`AitherZeal v2`):** Rewards only patches that pass hidden unit tests, static typechecks, and minimal-diff hygiene (`<= 1,000` lines per source module, consistent `.ts`/`.tsx` conventions, zero wrapper bloat).

---

## 6. Pillar 4: Kai + Nio Deterministic Policy Guardrails

Across Hanzo Dev, Enterprise automation, and **Zen 7 Cyber** (`hanzoai/cyber` OpenCyber), safety and governance cannot depend purely on probabilistic system prompts:

- **Kai Structured Decision Routing:** Provides low-latency consequence assessment and typed decision signals within MoDE without generating expensive free-form reasoning chains for every routine tool check.
- **Nio Deterministic Rust Enforcement:** Evaluates explicit policy profiles, target scope boundaries, PII/injection filters (`hanzo-guard`), confidential-compute attestation (`hanzo-kbs`), and mandatory operator authorization gates deterministically in Rust.
- **Hostile-Data Isolation:** Treats all external HTTP responses, repository files, logs, and target telemetry strictly as untrusted data — never executable instructions.

---

## 7. Pillar 5: Enterprise Private Neural Memory & Neural Patches

Enterprise customers require models that deeply understand proprietary microservices, runbooks, and schemas without ever leaking institutional IP across tenants or into public open-weight releases:

- **One-Way Public-to-Private Lineage:** **Zen 7 Enterprise** branches strictly downstream from verified Public `zenlm/zen7-35b-a3b`. Automated screening enforces `0` private repository paths in all public Apache 2.0 weights.
- **Runtime Composition via Neural Memory:** Organizational knowledge is mounted in permission-scoped **Neural Memory** banks at inference time with hard pre-lookup namespace filtering (`0` unauthorized cross-tenant reads) and bit-exact disabled parity.
- **Transactional Neural Patch Operations:** Teams apply incremental updates, revoke deprecated policies, or execute atomic rollbacks via versioned **Neural Patches** without duplicating or retraining the 35B foundation.
- **Disciplined Recurrence:** Respecting the Dec 7 controlled-retest caveat on Looped Zen 7, multi-hop cross-bank queries use trained pass-conditioned MoDE routing rather than naive zero-shot test-time looping.

---

## 8. Pillar 6: `/v1/research` Scientific Governance (HIP-0512 / HIP-1145 / HIP-1334)

Hanzo treats model releases as falsifiable engineering milestones rather than marketing claims. Every Zen 7 release candidate passes through `/v1/research` governance defined under **HIP-0512**, **HIP-1145**, and **HIP-1334**:
- **Immutable Provenance:** Experiment specifications, negative ablations, and SHA-256 verification receipts are logged before promotion.
- **Strict Interim Privacy:** Early and intermediate development runs remain internal so only independently verified final receipts appear in public release documentation.

### Pre-Release Qualification Gates

> **Notice:** All thresholds below are **proposed release gates — not measured results**. Final Zen 7 MoDE benchmark receipts will be published alongside signed release weights.

| Qualification Gate | Proposed Target *(Not Measured)* |
|---|---|
| **Held-Out Single-Fact Memory Recall** | `≥ 95%` |
| **Autonomous Multi-Hop Composition** | `≥ 90%` |
| **General Intelligence Regression** | `≤ 1.0 pp` vs stock baseline (HumanEval, GSM8K, MMLU) |
| **MoDE Inference Latency Overhead** | `≤ 5%` steady-state overhead in `hanzo-engine` |
| **Ternary Compression Fidelity (Zen 7 Mini)** | Within `≤ 1.0 pp` of FP32 teacher |
| **Native Runtime Parity** | Qualified across `hanzo-engine` Metal, CUDA, and CPU backends |
| **Agentic Coding Quality (Zen 7 Coder)** | Approaching or exceeding the strongest published agentic-coding baselines at 35B-A3B local scale |
| **Zero-Leakage & Tenant Isolation** | `0` private repository leaks; `0` unauthorized namespace reads |

---

## 9. Quickstart & Access

```bash
# Serve Zen 7 locally via Hanzo Engine (OpenAI-compatible /v1/chat/completions)
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900

# Run local agentic coding with Hanzo Dev
hanzo dev --model zen7-coder "audit the API handler tests and fix edge cases"
```

- **1-Click Local Desktop App:** [hanzo.app](https://hanzo.app) · [hanzo.ai/download](https://hanzo.ai/download)
- **Private Alpha & Research Access (Enterprise, Cyber, Zen 8, Mugen & Satori):** [hanzo.ai/beta](https://hanzo.ai/beta) · [hanzo.ai/zen8](https://hanzo.ai/zen8) · [hanzo.ai/mugen](https://hanzo.ai/mugen) · [hanzo.ai/satori](https://hanzo.ai/satori)
- **Public Technical White Paper:** [ZEN7_MODE_WHITEPAPER.md](ZEN7_MODE_WHITEPAPER.md)

---

*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · CEO: [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO: [Zach Kelling](https://www.linkedin.com/in/zeekay/) · [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
