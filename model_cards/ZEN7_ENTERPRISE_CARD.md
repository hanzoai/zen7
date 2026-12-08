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
- moe
- multimodal
- mcp
---

# Zen 7 Enterprise (`zenlm/zen7-35b-a3b-enterprise`)

> **ACCESS CLASSIFICATION: PRIVATE ALPHA — ENTERPRISE DISTRIBUTION ONLY**
> This repository is strictly private and access-controlled. Private organizational artifacts, internal service knowledge, and customer data are never merged back into public Apache 2.0 Zen 7 releases. Enroll for Private Alpha access at [hanzo.ai/beta](https://hanzo.ai/beta).

**Zen 7 Enterprise** is the Private Alpha, tenant-isolated enterprise edition of **Zen 7 (35B-A3B MoDE)** by **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)), tracked under [`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97).

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | `zenlm/zen7-35b-a3b-enterprise` (**Private Alpha**) |
| **Base Checkpoint** | Verified Public [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) |
| **Visibility & License** | Private Alpha · Commercial / Enterprise Agreement |
| **Pipeline Tag** | `image-text-to-text` (all **333 vision tensors** preserved) |
| **Architecture** | 35B total / ~3B active sparse MoDE (256 routed experts, top-8 routing + dense shared expert, 40 hybrid layers) |
| **Deployment Targets** | Sovereign on-prem Apple Silicon / NVIDIA GPUs, private VPC Kubernetes, Hanzo Desktop ([hanzo.app](https://hanzo.app)), `hanzo-engine`, Zero-Trust `hanzo k8s` / `hanzo link` |

---

## Enterprise Capabilities & Isolation Architecture

1. **One-Way Public-to-Private Lineage:** Zen 7 Enterprise branches strictly downstream from the verified Public `zenlm/zen7-35b-a3b` release. Enterprise knowledge is never commingled with public Apache 2.0 training pipelines or weights.
2. **Isolated Organizational Knowledge:** Adds internal platform architecture, private service APIs, operational runbooks, and domain workflows exclusively within the private enterprise checkpoint.
3. **Native Live AST & Code-Intelligence Retrieval:** Integrates directly with `hanzo-engine` and HIP-0300 MCP (`code`, `fs`, `skills`, `memory`, `hanzo`) for real-time local or private-VPC code indexing (`~500k tok/s`) with exact verbatim citations and zero external telemetry.
4. **Enterprise Security & Sovereign Infrastructure:**
   - **Zero-Trust Transport:** Compatible with `hanzo k8s` and `hanzo link` private service meshes
   - **Runtime Guardrails:** Pairs with `hanzo-guard` (PII redaction, prompt-injection screening), `hanzo-kbs` (confidential-computing key attestation), and `hanzo-pqc` (NIST post-quantum cryptography)
   - **Full Offline Operation:** Runs completely air-gapped on local Metal or private GPU clusters via `hanzo-engine` and [Hanzo Desktop](https://hanzo.app)

---

## Verification & Ship Gates

Interim research evaluations remain private. Every signed Zen 7 Enterprise release must clear the same independent open-benchmark retention gates as Public Zen 7 (**HumanEval**, **GSM8K**, **MMLU**) plus enterprise recall, confidentiality, and cross-tenant isolation audits prior to customer rollout. Final verification receipts are delivered alongside signed Enterprise release weights.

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
- **Private Alpha Enrollment:** [hanzo.ai/beta](https://hanzo.ai/beta) · [hanzo.ai](https://hanzo.ai) · [`hanzoai/ml#97`](https://github.com/hanzoai/ml/issues/97)
