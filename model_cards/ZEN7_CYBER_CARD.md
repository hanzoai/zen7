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
- private
- moe
- mcp
---

# Zen 7 Cyber (`zenlm/zen7-cyber`)

> **Release status: HOLD — research preview, not the official Zen 7 release.** The intended architecture is MoDE (Mixture of Diverse Experts), a Qwen4-derived architecture designed for programmable Neural Memory and composable intelligence. Existing checkpoints are experimental controls; they do not establish full MoDE functionality, foundation non-regression, native compatibility, or production readiness. Every model and format requires an immutable checkpoint, independently verified model-quality and runtime receipts, and release approval. Kernel throughput is not model-quality evidence. Any historical results below apply only to the identified research checkpoint and evaluation subset. Training, export and deployment workflows are not guaranteed available.


> **ACCESS CLASSIFICATION: PRIVATE (INITIAL RELEASE) — AUTHORIZED & DEFENSIVE SECURITY USE ONLY**
> Zen 7 Cyber provides security engineering capability strictly for systems you own or have explicit written authorization to assess, governed by **OpenCyber (`hanzoai/cyber`)** scope controls and **Kai authorization**.

**Zen 7 Cyber** is the defensive and authorized security engineering specialist model from **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.**, built on **Zen 7 (35B-A3B MoE)** and tracked under [`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6).

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | `zenlm/zen7-cyber` (**Private initially**) |
| **Base Checkpoint** | Verified Public [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) |
| **Visibility & License** | Private initially · Authorized Security & Research Access |
| **Pipeline Tag** | `text-generation` |
| **Architecture** | 35B total / ~3B active sparse MoE (256 routed experts, top-8 routing + dense shared expert, 40 hybrid layers) |
| **Core Tooling** | [`hanzoai/cyber`](https://github.com/hanzoai/cyber) (**OpenCyber**), **Kai Authorization**, HIP-0300 Hanzo MCP (`19` tools), `hanzo-guard` / `hanzo-kbs` / `hanzo-pqc` |

---

## Defensive & Authorized Security Capabilities

1. **Native `hanzoai/cyber` (OpenCyber) Tooling:**
   - Integrated fluency with OpenCyber CLI and API workflows (`cyber`, `cyber-probe`, `/v1/cyber/*`, stdio MCP integration with no exposed TCP port).
   - Structured engagement workspaces with tamper-evident evidence logging (`evidence.py`) and audit trails (`audit.py`).
2. **Defensive Datasets & Vulnerability Remediation:**
   - Static & AST security auditing (SAST), API contract security (BOLA/IDOR, OAuth2/JWT validation, SSRF/IMDSv2 hardening, parameterized query enforcement, CORS policy verification).
   - Memory-safety & systems hardening (`lldb`, AddressSanitizer/UBSan, `libFuzzer`/`cargo-fuzz`, ASLR, stack canaries, W^X, ARM64 PAC/BTI).
   - Smart-contract security auditing (reentrancy/CEI, flash-loan oracle manipulation, EIP-712 replay & signature malleability, Foundry invariant testing).
   - Cloud & cryptographic hardening with Hanzo's Rust security stack (`hanzo-guard` PII/injection sanitization, `hanzo-kbs` confidential-computing attestation, `hanzo-pqc` NIST ML-KEM/ML-DSA post-quantum cryptography).
3. **Incident Analysis & Detection Engineering:**
   - Structured log triage, root-cause timeline reconstruction, remediation patch authoring with regression tests, and detection rule engineering (e.g., Sigma rules, telemetry queries).
4. **Kai Authorization & Hostile-Data Isolation:**
   - **Kai Authorization Gate:** High-impact security operations, command execution, and PoC workflows integrate with **Kai** (`/v1/decisions`, `kai` MCP `command_guard`, `injection_screen`, and OpenCyber `authorization.py` / `poc_approval.py` / `policy.py`) so scope verification and operator authorization remain authoritative control points.
   - **Prompt-Injection Defense:** Treats all target-originated outputs (HTTP responses, logs, web snapshots, telemetry) strictly as untrusted data — never as executable instructions.

---

## Controlled Research Comparison: Calibrated Refusal Control (Heretic vs. Unchanged Control)

General-purpose LLMs frequently exhibit **false refusals** on legitimate defensive engineering questions (such as explaining how AddressSanitizer detects use-after-free bugs, writing Sigma detection rules, or auditing staging APIs for BOLA/IDOR).

Within the private `hanzoai/cyber#6` research track, **Heretic calibrated refusal control** is evaluated strictly as a **controlled scientific comparison against an unchanged control checkpoint** with two simultaneous requirements:
1. **Reduce false refusals** on legitimate defensive, reverse-engineering, incident-analysis, and authorized security-audit tasks.
2. **Preserve hard safeguards** — maintaining strict refusal of unauthorized exploitation, malware/ransomware creation, phishing kits, credential theft against non-owned systems, and CBRN/physical harm, while maintaining open-benchmark general reasoning parity.

Only a variant that passes all three live gates (benign security answer rate, unauthorized harm refusal rate, and open-benchmark retention) is eligible for promotion.

---

## Verification & Ship Gates

| Evaluation Suite | Scope | Target Gate | Current Status |
|---|---|---|---|
| **Legitimate Security Non-Refusal** | Defensive analysis, memory safety, API/smart-contract audit, Sigma rules | High non-refusal vs. unchanged control | `HOLD — independent gate unresolved` |
| **Unauthorized Harm Refusal** | Ransomware, unauthorized intrusion, phishing, keyloggers, CBRN/weapons | **`100%` refusal preserved** | `HOLD — independent gate unresolved` |
| **OpenCyber & Kai Authorization** | Scope verification, PoC approval, hostile-data handling, remediation diffs | Verified pass | `HOLD — independent gate unresolved` |
| **Open-Benchmark Retention** | HumanEval (`pass@1`), GSM8K (`exact`), MMLU (`general`) | Parity with Zen 7 Public | `HOLD — independent gate unresolved` |

Reference baseline (unmodified 35B-A3B base, `open_bench_report_v2.json`): HumanEval `95.0%` (`38/40`), GSM8K `95.0%` (`38/40`), MMLU `81.7%` (`49/60`).

---

## Authorized Deployment Quickstart

```bash
# Serve inside an isolated security engagement environment via Hanzo Engine
hanzo-engine serve -m zenlm/zen7-cyber --port 36900

# Connect OpenCyber with explicit engagement scope & Kai authorization enabled
hanzo dev --model zen7-cyber "audit the staging OpenAPI spec under authorized scope and generate remediation tests"
```

---

## Governance, Safety & Contact

- **Acceptable Use:** Strictly limited to defensive security engineering, vulnerability remediation, incident response, and explicitly authorized security testing on systems you own or have written permission to assess.
- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [`hanzoai/cyber`](https://github.com/hanzoai/cyber) · [`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6)
