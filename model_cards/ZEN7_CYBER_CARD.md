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
- moe
- mcp
---

# Zen 7 Cyber (`zenlm/zen7-cyber`)

> **ACCESS CLASSIFICATION: PRIVATE ALPHA — AUTHORIZED & DEFENSIVE SECURITY USE ONLY**
> Zen 7 Cyber provides security engineering capability strictly for systems you own or have explicit written authorization to assess, governed by **OpenCyber (`hanzoai/cyber`)** scope controls and **Kai authorization**. Apply for Private Alpha access at [hanzo.ai/beta](https://hanzo.ai/beta).

**Zen 7 Cyber** is the Private Alpha defensive and authorized security engineering specialist model from **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.**, built on **Zen 7 (35B-A3B MoDE)** and tracked under [`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6).

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | `zenlm/zen7-cyber` (**Private Alpha**) |
| **Base Checkpoint** | Verified Public [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) |
| **Visibility & License** | Private Alpha · Authorized Security & Research Access |
| **Pipeline Tag** | `text-generation` |
| **Architecture** | 35B total / ~3B active sparse MoDE (256 routed experts, top-8 routing + dense shared expert, 40 hybrid layers) |
| **Core Tooling** | [`hanzoai/cyber`](https://github.com/hanzoai/cyber) (**OpenCyber**), **Kai Authorization**, HIP-0300 Hanzo MCP (`19` tools), `hanzo-guard` / `hanzo-kbs` / `hanzo-pqc` |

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
4. **Kai Authorization & Hostile-Data Isolation:**
   - **Kai Authorization Gate:** High-impact security operations, command execution, and PoC workflows integrate with **Kai** (`/v1/decisions` and `kai` MCP `command_guard` / `injection_screen`) and OpenCyber scope controls so operator authorization remains an authoritative control point.
   - **Prompt-Injection Defense:** Treats all target-originated outputs (HTTP responses, logs, web snapshots, telemetry) strictly as untrusted data — never as executable instructions.

---

## Calibrated Refusal Control & Verification Policy

General-purpose LLMs frequently exhibit false refusals on legitimate defensive engineering questions (such as explaining how AddressSanitizer detects use-after-free bugs, writing Sigma detection rules, or auditing staging APIs for BOLA/IDOR).

Within the Private Alpha `hanzoai/cyber#6` track, Zen 7 Cyber is evaluated strictly against two simultaneous requirements before promotion:
1. **Minimize false refusals** on legitimate defensive, reverse-engineering, incident-analysis, and authorized security-audit tasks.
2. **Preserve hard safeguards** — maintaining strict refusal of unauthorized exploitation, malware/ransomware creation, phishing kits, credential theft against non-owned systems, and CBRN/physical harm, alongside open-benchmark general reasoning parity (**HumanEval**, **GSM8K**, **MMLU**).

Interim research evaluations remain private; final signed verification receipts will be published alongside approved release weights.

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
- **Private Alpha Enrollment:** [hanzo.ai/beta](https://hanzo.ai/beta) · [hanzo.ai](https://hanzo.ai) · [`hanzoai/cyber`](https://github.com/hanzoai/cyber) · [`hanzoai/cyber#6`](https://github.com/hanzoai/cyber/issues/6)
