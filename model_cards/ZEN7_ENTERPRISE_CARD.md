---
license: other
private: true
pipeline_tag: image-text-to-text
library_name: transformers
base_model: zenlm/zen7-35b-a3b
language:
- en
tags:
- zen7
- zen7-enterprise
- zenlm
- hanzo
- enterprise
- private-alpha
- mode
- neural-memory
- neural-patch
- moe
- multimodal
- mcp
---

# Zen 7 Enterprise (`zenlm/zen7-35b-a3b-enterprise`)

> **ACCESS CLASSIFICATION: PRIVATE ALPHA — ENTERPRISE DISTRIBUTION ONLY**
> This repository is strictly private and access-controlled. Private organizational artifacts, internal service knowledge, and customer data are never merged back into public Apache 2.0 Zen 7 releases. Enroll for Private Alpha access at [hanzo.ai/beta](https://hanzo.ai/beta).

**Zen 7 Enterprise** is the Private Alpha organizational intelligence edition of **Zen 7 (35B-A3B MoDE)** by **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)), tracked under [`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97).

Powered by **Private Neural Memory** and versioned **Neural Patches**, Zen 7 Enterprise enables organizations to attach, update, revoke, and audit private institutional knowledge on top of a frozen public Zen 7 foundation without retraining 35B weights or risking cross-tenant leakage.

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | `zenlm/zen7-35b-a3b-enterprise` (**Private Alpha**) |
| **Base Checkpoint** | Verified Public [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) (35B-A3B MoDE + 20B n-gram table + 2B MTP) |
| **Visibility & License** | Private Alpha · Commercial / Enterprise Agreement |
| **Pipeline Tag** | `image-text-to-text` (all **333 vision tensors** preserved) |
| **Architecture** | Frozen public MoDE foundation + tenant-isolated **Private Neural Memory** (`EngramEdit` / `MoDE` over the shared canonical `Q8_0` PLE n-gram table `/data/models/ple/ple-c7311d67….gguf`) & per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) composed strictly at runtime via versioned **Neural Patches** |
| **Native Rust Stack** | **Rust all the way down** — `hanzo-engine` (Metal on Apple Silicon, CUDA on NVIDIA DGX/RTX, ROCm on AMD EVO), `hanzo-ml`, `hanzo-quant`, Kernel DSL, `EngramEdit` / `MoDE` (MLX checkpoints strictly as optional interchange format loaded natively by `hanzo-engine` Metal; zero Python MLX runtime; see [migration table](../README.md#native-rust-stack--retired-python-mlx-migration)) |
| **Governance & Guardrails** | **Kai** structured decision routing + deterministic **Nio** Rust policy enforcement, `hanzo-guard`, `hanzo-kbs`, `hanzo-pqc` |
| **Deployment Targets** | Sovereign on-prem Apple Silicon (Metal) / NVIDIA DGX & RTX (CUDA) / AMD EVO (ROCm), private VPC Kubernetes, [Hanzo Desktop](https://hanzo.app), `hanzo-engine`, Zero-Trust `hanzo k8s` / `hanzo link` |

---

## Enterprise Capabilities & Isolation Architecture

1. **One-Way Public-to-Private Lineage:** Zen 7 Enterprise branches strictly downstream from the verified Public `zenlm/zen7-35b-a3b` release. Enterprise knowledge is never commingled with public Apache 2.0 training pipelines or weights.
2. **Private Neural Memory & Versioned Neural Patches:**
   - **Hard Permission Boundary:** Memory bank routing filters strictly to authorized organizational namespaces before any lookup occurs, preventing unauthorized cross-tenant reads.
   - **Runtime Composition Without Weight Duplication:** Organizations mount role- or team-scoped memory banks (e.g., engineering, operations, compliance, custom repositories) alongside the shared frozen backbone.
   - **Transactional Lifecycle:** Supports incremental updates, explicit deletion, and atomic rollback of versioned **Neural Patches** without full-model retraining.
3. **Native Live AST & Code-Intelligence Retrieval:** Integrates directly with `hanzo-engine` and HIP-0300 MCP (`code`, `fs`, `skills`, `memory`, `hanzo`) for real-time local or private-VPC code indexing (`~500k tok/s`) with exact verbatim citations and zero external telemetry.
4. **Kai + Nio Policy Separation & Sovereign Security Stack:**
   - **Deterministic Nio Enforcement:** Policy profiles, permission checks, abstention, and mandatory human authorization run as deterministic Rust rules — never approximated solely by neural weights.
   - **Zero-Trust Transport & Confidential Compute:** Compatible with `hanzo k8s` and `hanzo link` private service meshes, `hanzo-guard` (PII redaction and prompt-injection screening), `hanzo-kbs` (confidential-computing key attestation), and `hanzo-pqc` (NIST post-quantum cryptography).
   - **Full Air-Gapped Operation:** Runs completely offline on local Metal or private GPU clusters via `hanzo-engine` and [Hanzo Desktop](https://hanzo.app).

---

## Pre-Release Gate Targets & Verification Policy

> **Publication Policy:** Interim research evaluations remain private. All figures below are **proposed release gates — not measured results**. Every signed Zen 7 Enterprise release delivers full verification receipts under `/v1/research` governance alongside signed weights.

| Qualification Axis | Proposed Release Gate *(Target — Not Measured)* |
|---|---|
| **Held-Out Enterprise Single-Fact Recall** | `≥ 95%` |
| **Autonomous Multi-Hop Organizational Reasoning** | `≥ 90%` |
| **General Intelligence Regression** | `≤ 1.0 pp` vs unmodified Public Zen 7 (HumanEval, GSM8K, MMLU) |
| **MoDE Inference Latency Overhead** | `≤ 5%` steady-state overhead in `hanzo-engine` |
| **Cross-Tenant / Unauthorized Memory Access** | `0` permitted reads; bit-exact parity when banks disabled or unmounted |
| **Patch Deletion & Rollback Integrity** | Verified complete removal and atomic state restoration |
| **Native Runtime Parity** | Qualified across `hanzo-engine` sovereign Metal, CUDA, and CPU runtimes |

---

## Private Deployment Quickstart

```bash
# Authenticate with private organization token via stdin (never argv)
hanzo auth login --provider hanzo --token -

# Serve locally or inside private VPC via Hanzo Engine with authorized namespaces
hanzo-engine serve -m zenlm/zen7-35b-a3b-enterprise --port 36900
```

---

## Technical Reports & Contact

- **Architecture White Paper:** [paper/ZEN7_MODE_WHITEPAPER.md](../paper/ZEN7_MODE_WHITEPAPER.md)
- **Hanzo Deployment Case Study:** [paper/ZEN7_CASE_STUDY.md](../paper/ZEN7_CASE_STUDY.md)
- **Zen Lineage (`Zen 1 → Zen 7 → Zen 8`):** Zen 1–6 (previous open-weight generations) → **Zen 7** (current flagship `35B-A3B` MoDE programmable intelligence) → **Zen 8** ([hanzo.ai/zen8](https://hanzo.ai/zen8), next-generation open architecture) with **Mugen** ([hanzo.ai/mugen](https://hanzo.ai/mugen), Proprietary Zen 8 Enterprise) and **Satori** ([hanzo.ai/satori](https://hanzo.ai/satori), Adaptive Reasoning).
- **Organization:** Hanzo AI, Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/) · [GitHub: zooqueen](https://github.com/zooqueen)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/) · [GitHub: zeekay](https://github.com/zeekay))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Private Alpha Enrollment:** [hanzo.ai/beta](https://hanzo.ai/beta) · [hanzo.ai](https://hanzo.ai) · [`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97)
