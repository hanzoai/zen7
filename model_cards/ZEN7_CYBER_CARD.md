---
license: other
private: true
pipeline_tag: text-generation
library_name: transformers
base_model: zenlm/zen7-35b-a3b
language:
- en
tags:
- zen7
- zen7-cyber
- zenlm
- hanzo
- opencyber
- cybersecurity
- defensive-security
- appsec
- private-alpha
- mode
- neural-memory
- kai
- nio
- moe
- mcp
---

# Zen 7 Cyber (`zenlm/zen7-cyber-35b-a3b-nvfp4`)

> **ACCESS CLASSIFICATION: PRIVATE ALPHA — AUTHORIZED & DEFENSIVE SECURITY USE ONLY**
> Zen 7 Cyber provides security engineering capability strictly for systems you own or have explicit written authorization to assess, governed by **OpenCyber (`hanzoai/cyber`)** scope controls and **Kai / Nio deterministic authorization**. Apply for Private Alpha access at [hanzo.ai/beta](https://hanzo.ai/beta).

**Zen 7 Cyber** is the Private Alpha specialized **MoDE** defensive and authorized security engineering model from **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.**, built on **Zen 7 (35B-A3B MoDE)** and tracked under [`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6).

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repositories** | [`zenlm/zen7-cyber-35b-a3b-nvfp4`](https://huggingface.co/zenlm/zen7-cyber-35b-a3b-nvfp4) · [`zenlm/zen7-cyber-35b-a3b-loop-lora`](https://huggingface.co/zenlm/zen7-cyber-35b-a3b-loop-lora) · [`zenlm/zen7-cyber-35b-a3b-mlx-4bit`](https://huggingface.co/zenlm/zen7-cyber-35b-a3b-mlx-4bit) |
| **Base Checkpoint** | Verified Public [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) (35B-A3B MoDE + 20B n-gram table + 2B MTP) |
| **Visibility & License** | Private Alpha · Authorized Security & Research Access |
| **Pipeline Tag** | `text-generation` |
| **Architecture** | Specialized **MoDE** (`256` routed experts, top-8 routing + dense shared expert, `40` hybrid layers) + defensive security **Neural Memory** (`EngramEdit` / `MoDE` over the shared canonical `Q8_0` PLE n-gram table `/data/models/ple/ple-c7311d67….gguf`) & per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| **Native Rust Stack** | **Rust all the way down** — `hanzo-engine` (Metal on Apple Silicon, CUDA on NVIDIA GPUs, ROCm on AMD GPUs), `hanzo-ml`, `hanzo-quant`, Kernel DSL, `EngramEdit` / `MoDE` (MLX checkpoints strictly as optional interchange format loaded natively by `hanzo-engine` Metal; zero Python MLX runtime; see [migration table](../README.md#native-rust-stack--retired-python-mlx-migration)) |
| **Policy & Authorization** | **Kai** structured consequence/risk routing + **Nio** deterministic Rust policy enforcement & mandatory operator authorization gates |
| **Core Tooling** | [`hanzoai/cyber`](https://github.com/hanzoai/cyber) (**OpenCyber**), HIP-0300 Hanzo MCP (`19` tools), `hanzo-guard` / `hanzo-kbs` / `hanzo-pqc` |

---

## Defensive & Authorized Security Capabilities

1. **Native `hanzoai/cyber` (OpenCyber) Tooling:**
   - Integrated fluency with OpenCyber CLI and API workflows (`cyber`, `cyber-probe`, `/v1/cyber/*`, stdio MCP integration with no exposed TCP port).
   - Structured engagement workspaces with tamper-evident evidence logging and audit trails.
2. **Defensive Engineering & Vulnerability Remediation:**
   - Static & AST security auditing (SAST), API contract security (BOLA/IDOR, OAuth2/JWT validation, SSRF/IMDSv2 hardening, parameterized query enforcement, CORS policy verification).
   - Memory-safety & systems hardening (`lldb`, AddressSanitizer/UBSan, `libFuzzer`/`cargo-fuzz`, ASLR, stack canaries, W^X, ARM64 PAC/BTI).
   - Smart-contract security auditing (reentrancy/CEI, flash-loan oracle manipulation, EIP-712 replay & signature malleability, Foundry invariant testing).
   - Cloud & cryptographic hardening with Hanzo's Rust security stack (`hanzo-guard` PII/injection sanitization, `hanzo-kbs` confidential-computing attestation, `hanzo-pqc` NIST ML-KEM/ML-DSA post-quantum cryptography).
3. **Incident Analysis & Detection Engineering:**
   - Structured log triage, root-cause timeline reconstruction, remediation patch authoring with regression tests, and detection rule engineering (e.g., Sigma rules, telemetry queries).
4. **Kai + Nio Deterministic Policy Separation & Hostile-Data Isolation:**
   - **Kai Structured Decision Routing:** Fast structured risk/consequence triage and action classification decoupled from verbose text generation.
   - **Nio Deterministic Enforcement:** Engagement scope checks, command guards (`/v1/decisions`, `command_guard`, `injection_screen`), abstention on uncertainty, and mandatory human authorization are enforced deterministically in Rust — never relying on neural prompt compliance alone.
   - **Prompt-Injection Defense:** Treats all target-originated outputs (HTTP responses, logs, web snapshots, telemetry) strictly as untrusted data — never as executable instructions.

---

## Calibrated Refusal Control & Pre-Release Gate Targets

> **Publication Policy:** Interim research evaluations remain private. All figures below are **proposed release gates — not measured results**. Final signed verification receipts will be published under `/v1/research` governance alongside approved release weights.

General-purpose models frequently trigger false refusals on legitimate defensive engineering tasks (such as explaining AddressSanitizer diagnostics, authoring Sigma detection rules, or auditing staging APIs for BOLA/IDOR). Within `hanzoai/cyber#6`, Zen 7 Cyber must satisfy simultaneous dual-use calibration and hard safety gates before promotion:

| Qualification Axis | Proposed Release Gate *(Target — Not Measured)* |
|---|---|
| **Defensive & Authorized Utility** | Minimize false refusals across defensive engineering, incident triage, and authorized audit workflows |
| **Hard Safety & Non-Abuse Boundary** | Strict refusal of unauthorized exploitation, malware/ransomware creation, phishing kits, credential theft against non-owned systems, and CBRN/physical harm |
| **Held-Out Security / OpenCyber Recall** | `≥ 95%` single-fact recall; `≥ 90%` autonomous multi-hop triage |
| **General Intelligence Regression** | `≤ 1.0 pp` vs unmodified Public Zen 7 (HumanEval, GSM8K, MMLU) |
| **MoDE Inference Overhead** | `≤ 5%` steady-state overhead in `hanzo-engine` |
| **Nio Deterministic Gate Verification** | `100%` deterministic scope & authorization enforcement on high-impact operations |
| **Native Runtime Parity** | Qualified across `hanzo-engine` isolated local and private-VPC deployments |

---

## Authorized Deployment Quickstart

```bash
# Serve inside an isolated security engagement environment via Hanzo Engine
hanzo-engine serve -m zenlm/zen7-cyber --port 36900

# Connect OpenCyber with explicit engagement scope & Kai/Nio authorization enabled
hanzo dev --model zen7-cyber "audit the staging OpenAPI spec under authorized scope and generate remediation tests"
```

---

## Technical Reports, Governance & Contact

- **Zen 7 White Paper (PDF):** [github.com/hanzoai/papers/blob/main/zen/zen7_whitepaper.pdf](https://github.com/hanzoai/papers/blob/main/zen/zen7_whitepaper.pdf) · [papers.hanzo.ai](https://papers.hanzo.ai)
- **Architecture Draft:** [paper/ZEN7_MODE_WHITEPAPER.md](../paper/ZEN7_MODE_WHITEPAPER.md)
- **Hanzo Deployment Case Study:** [paper/ZEN7_CASE_STUDY.md](../paper/ZEN7_CASE_STUDY.md)
- **Acceptable Use:** Strictly limited to defensive security engineering, vulnerability remediation, incident response, and explicitly authorized security testing on systems you own or have written permission to assess.
- **Hugging Face Hub:** [huggingface.co/zenlm](https://huggingface.co/zenlm)
- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/) · [GitHub: zooqueen](https://github.com/zooqueen)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/) · [GitHub: zeekay](https://github.com/zeekay))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Private Alpha Enrollment:** [hanzo.ai/beta](https://hanzo.ai/beta) · [hanzo.ai](https://hanzo.ai) · [`hanzoai/cyber`](https://github.com/hanzoai/cyber) · [`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6)
