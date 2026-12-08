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
- private
- moe
- multimodal
- mcp
---

# Zen 7 Enterprise (`zenlm/zen7-35b-a3b-enterprise`)

> **Release status: HOLD — research preview, not the official Zen 7 release.** The intended architecture is MoDE (Mixture of Diverse Experts), a Qwen4-derived architecture designed for programmable Neural Memory and composable intelligence. Existing checkpoints are experimental controls; they do not establish full MoDE functionality, foundation non-regression, native compatibility, or production readiness. Every model and format requires an immutable checkpoint, independently verified model-quality and runtime receipts, and release approval. Kernel throughput is not model-quality evidence. Any historical results below apply only to the identified research checkpoint and evaluation subset. Training, export and deployment workflows are not guaranteed available.


> **ACCESS CLASSIFICATION: PRIVATE — ENTERPRISE DISTRIBUTION ONLY**
> This repository is strictly private and access-controlled. Private organizational artifacts, internal service knowledge, and customer data are never merged back into public Apache 2.0 Zen 7 releases.

**Zen 7 Enterprise** is the private, tenant-isolated enterprise edition of **Zen 7 (35B-A3B MoE)** by **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)), tracked under [`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97).

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | `zenlm/zen7-35b-a3b-enterprise` (**Private**) |
| **Base Checkpoint** | Verified Public [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) |
| **Visibility & License** | Private · Commercial / Enterprise Agreement |
| **Pipeline Tag** | `image-text-to-text` (all **333 vision tensors** preserved) |
| **Architecture** | 35B total / ~3B active sparse MoE (256 routed experts, top-8 routing + dense shared expert, 40 hybrid layers) |
| **Deployment Targets** | Sovereign on-prem Apple Silicon / NVIDIA GPUs, private VPC Kubernetes, `hanzo-engine`, Zero-Trust `hanzo k8s` / `hanzo link` |

---

## Enterprise Capabilities & Isolation Architecture

1. **One-Way Public-to-Private Lineage:** Zen 7 Enterprise branches strictly downstream from the verified Public `zenlm/zen7-35b-a3b` release. Enterprise knowledge is never commingled with public Apache 2.0 training pipelines or weights.
2. **Isolated Organizational Knowledge:** Adds internal platform architecture, private service APIs, operational runbooks, and domain workflows exclusively within the private enterprise checkpoint.
3. **Native Live AST & Code-Intelligence Retrieval:** Integrates directly with `hanzo-engine` and HIP-0300 MCP (`code`, `fs`, `skills`, `memory`, `hanzo`) for real-time local or private-VPC code indexing (`~500k tok/s`) with exact verbatim citations and zero external telemetry.
4. **Enterprise Security & Sovereign Infrastructure:**
   - **Zero-Trust Transport:** Compatible with `hanzo k8s` and `hanzo link` private service meshes
   - **Runtime Guardrails:** Pairs with `hanzo-guard` (PII redaction, prompt-injection screening), `hanzo-kbs` (confidential-computing key attestation), and `hanzo-pqc` (NIST post-quantum cryptography)
   - **Full Offline Operation:** Runs completely air-gapped on local Metal or private GPU clusters via `hanzo-engine`

---

## Verification & Ship Gates

Zen 7 Enterprise must clear the same independent open-benchmark retention gates as Public Zen 7 plus strict enterprise recall, confidentiality, and access-control verification before internal rollout.

| Checkpoint | HumanEval (`pass@1`) | GSM8K (`exact`) | MMLU (`general`) | Enterprise Suite | Cross-Tenant / Public Leak Check | Status |
|---|---:|---:|---:|---|---:|---|
| **35B-A3B Base (Reference)** | `95.0%` (`38/40`) | `95.0%` (`38/40`) | `81.7%` (`49/60`) | Baseline | — | Verified (`open_bench_report_v2.json`) |
| **Zen 7 Retention Milestone (v3)** | `87.5%` (`35/40`) | **`95.0%`** (`38/40`) | **`90.0%`** (`54/60`, **`+8.3`**) | Public baseline | **`0` leaks** | Verified (`open_bench_report_v3_deep.json`) |
| **Zen 7 Enterprise (Private Release)** | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` |

---

## Private Deployment Quickstart

```bash
# Authenticate with private organization token via stdin (never argv)
hanzo auth login --provider hanzo --token -

# Serve locally or inside private VPC via Hanzo Engine
hanzo-engine serve -m zenlm/zen7-35b-a3b-enterprise --port 36900
```

---

## Governance & Contact

- **Organization:** Hanzo AI, Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Enterprise Inquiries:** [hanzo.ai](https://hanzo.ai) · [`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97)
