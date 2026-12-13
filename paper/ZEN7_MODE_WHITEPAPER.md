# Zen 7 MoDE: Mixture of Diverse Experts, Neural Memory, and Local Private AI

**Technical Architecture Report (Public Edition)**  
**Organizations:** Hanzo AI, Inc. (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) & Zoo Labs Foundation Inc. (501(c)(3), [Zen LM](https://huggingface.co/zenlm))  
**Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111  
**Target Surface:** `papers.hanzo.ai` · `docs.hanzo.ai` · `github.com/hanzoai/zen7` · `huggingface.co/zenlm`  
**Status:** Public architecture specification and pre-release qualification framework. All acceptance thresholds in Section 9 are **proposed release gates — not measured results**. Signed final benchmark receipts will be published alongside signed release weights.

---

## Abstract

Deploying frontier-grade intelligence locally and inside sovereign enterprise environments exposes a fundamental tension in modern language models: encoding rapidly evolving organizational, API, and repository knowledge directly into dense backbone parameters degrades general reasoning, forces full-model retraining on every update, and prevents strict per-tenant isolation.

**Zen 7** addresses this tension through **MoDE (Mixture of Diverse Experts)** — an open architectural extension built on a three-component **35B-A3B** foundation (`35B` total / `~3B` active sparse MoE backbone, `20B` Per-Layer N-Gram Embedding table, and `2B` Multi-Token Prediction module). Rather than treating all model parameters uniformly, MoDE routes **Compute Experts**, permission-scoped **Neural Memory** banks, and **Modality Experts** through a unified mid-stack inference contract, while keeping the pretrained linguistic front-end frozen and separating learned decision routing (**Kai**) from deterministic policy enforcement (**Nio**).

This report specifies the public Zen 7 MoDE inference architecture, adaptive recurrence design (including controlled-retest caveats on naive test-time looping), three-component compression pipeline (**Zen 7 Mini** ternary QAT and **Zen 7 Nano** edge distillation), multi-teacher coding specialization roadmap (**Zen 7 Coder**), Local Private AI runtime architecture (**Engine**), and pre-release qualification gates governed under `/v1/research` (**HIP-0512**, **HIP-1145**, and **HIP-1334**).

---

## 1. Canonical Taxonomy & Product Hierarchy

Zen 7 uses a strict canonical terminology across architecture documents, runtime APIs, and model cards:

| Canonical Term | Scope & Definition |
|---|---|
| **Zen** | Open-weight and enterprise model family developed by Hanzo AI and Zoo Labs Foundation (`Zen 1–6`, `Zen 7`, `Zen 8`). |
| **MoDE** | **Mixture of Diverse Experts** — unified routing across compute experts, permission-scoped memory experts, decision experts, and modality experts. |
| **Neural Memory** | Expandable, sparse, namespace-isolated memory banks mounted at inference time without altering frozen foundation weights. |
| **Neural Patch** | Immutable, versioned memory artifact supporting scoped mounting, incremental updates, explicit deletion, and atomic rollback. |
| **Engine** | Native inference and code-intelligence runtime (`hanzo-engine`) executing local Metal, CUDA, and CPU workloads plus live AST indexing. |
| **Kai** | Native structured decision and consequence-routing layer within MoDE for low-latency typed decisions and risk triage. |
| **Nio** | Deterministic Rust policy enforcement, scope verification, abstention, and mandatory human-authorization layer. |
| **Sekai** | World-model and execution-outcome simulation layer for predicting code edits, tool side effects, and state transitions. |
| **Satori** | Adaptive Reasoning — Zen 7 MoDE + Sekai + Kai/Nio + continual learning ([hanzo.ai/satori](https://hanzo.ai/satori)). |
| **Mugen** | Proprietary **Zen 8** Enterprise — adaptive intelligence runtime across 6 timescales ([hanzo.ai/mugen](https://hanzo.ai/mugen)). |

### Canonical Product Hierarchy

| Product Tier | Architecture & Role | Visibility & License | Model Card |
|---|---|---|---|
| **Zen 7** | `35B-A3B` MoDE — Flagship multimodal reasoning, coding, and agentic intelligence (official MoDE teacher) | Public · Apache 2.0 | [ZEN7_PUBLIC_CARD.md](../model_cards/ZEN7_PUBLIC_CARD.md) |
| **Zen 7 Mini** | Same `35B-A3B`, ternary QAT — compresses validated Zen 7 intelligence; developed **after** official MoDE teacher validates, **before** Nano | Public · Apache 2.0 | [ZEN7_MINI_CARD.md](../model_cards/ZEN7_MINI_CARD.md) |
| **Zen 7 Nano** | Distilled `0.6B–4B` — mobile, embedded, and in-browser WebGPU private inference | Public · Apache 2.0 | [ZEN7_NANO_CARD.md](../model_cards/ZEN7_NANO_CARD.md) |
| **Zen 7 Coder** | Specialized MoDE — agentic software engineering via multi-teacher coding distillation and execution-grounded RL | Public · Apache 2.0 | [ZEN7_CODER_CARD.md](../model_cards/ZEN7_CODER_CARD.md) |
| **Zen 7 Enterprise** | Private **Neural Memory** — tenant-isolated organizational intelligence & versioned **Neural Patches** | Private Alpha · Commercial | [ZEN7_ENTERPRISE_CARD.md](../model_cards/ZEN7_ENTERPRISE_CARD.md) |
| **Zen 7 Cyber** | Specialized MoDE — defensive & authorized cybersecurity paired with OpenCyber and **Kai / Nio** enforcement | Private Alpha · Authorized | [ZEN7_CYBER_CARD.md](../model_cards/ZEN7_CYBER_CARD.md) |
| **Satori** | Adaptive Reasoning — Zen 7 MoDE + Sekai + Kai/Nio + continual learning | Research Access · [hanzo.ai/satori](https://hanzo.ai/satori) | [hanzo.ai/satori](https://hanzo.ai/satori) |
| **Mugen** | Proprietary **Zen 8** Enterprise — adaptive intelligence runtime across 6 timescales | Research Access · [hanzo.ai/mugen](https://hanzo.ai/mugen) | [hanzo.ai/mugen](https://hanzo.ai/mugen) |

---

## 2. Three-Component Zen 7 Foundation

Zen 7 is an architectural extension on top of a **35B-A3B** three-component foundation rather than an isolated dense transformer. Recognizing all three parameter pools is critical for both memory architecture and quantization design:

1. **Sparse Hybrid Backbone (`35B-A3B`, ~3B active per token):**
   - `40` hybrid layers combining **Gated DeltaNet** linear-time recurrence and sparse attention in a 3:1 schedule on a 4-stream Hyper-Connection residual highway.
   - `256` sparse routed compute experts (top-8 routing) plus a dense shared expert per MoE block.
   - All **333 multimodal vision tensors** preserved intact (`pipeline_tag: image-text-to-text`).
2. **Per-Layer N-Gram Embedding Table (`20B` sparse lookup parameters):**
   - High-capacity conditional n-gram memory table accessed in `O(1)` time per token.
   - Kept strictly frozen in Zen 7 MoDE so general linguistic syntax, multilingual fluency, and code tokenization are never corrupted by downstream domain adaptation.
3. **Multi-Token Prediction Module (`2B` MTP, official Dec 7 Zen 7 MTP weights):**
   - Native speculative draft head aligned with the Dec 7 release of official Zen 7 MTP weights.
   - Enables multi-token draft verification during local and server decode, integrating cleanly with block-parallel speculative frameworks such as **DFlash** and vendor-optimized **AMD Zen 7 fused kernels**.

---

## 3. MoDE & Neural Memory Inference Contract

### 3.1 Why Mid-Stack Diverse Routing Replaces Destructive Weight Edits

Directly modifying early embedding tables or applying unshielded dense fine-tuning to memorize rapidly changing enterprise facts introduces two structural failure modes:
- **Catastrophic general forgetting:** Updating broad parametric weights without strong capability preservation erodes general reasoning, math, and coding accuracy.
- **Early-layer collision amplification:** Mutating shared early n-gram tables causes common code and language sub-patterns to collide across dozens of downstream transformer layers.

MoDE avoids both failure modes by partitioning the `40`-layer backbone into three functional zones:

```text
Input Tokens + Multimodal Vision Tokens
                │
                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ ZONE 1: FROZEN LINGUISTIC & MULTIMODAL FRONT-END (Early Layers)         │
│  • Pretrained backbone front-end, 333 vision tensors, & 20B n-gram      │
│    table remain untouched — preserving base syntax, math, and code.     │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ ZONE 2: MID-STACK MoDE ROUTING & RECURRENT REASONING                    │
│  • Compute Experts: sparse top-8 routed + shared dense MoE computation  │
│  • Memory Experts (Neural Memory): permission-filtered sparse banks     │
│    mounted via versioned Neural Patches (residual additive contract)    │
│  • Decision Experts (Kai): fast typed routing & consequence signals     │
│  • Optional pass-conditioned recurrence with isolated per-pass cache    │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ ZONE 3: FINAL SYNTHESIS, MTP DRAFTING & DETERMINISTIC NIO GATE          │
│  • Final upper-layer synthesis → LM head + 2B MTP speculative head      │
│  • Externalized Nio Rust policy enforcement for consequential actions   │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Six Public Inference Invariants

Every runtime implementation of Zen 7 MoDE — including native `hanzo-engine` execution — enforces six verifiable contract invariants:

1. **Frozen Base Preservation:** The pretrained linguistic front-end, 333 vision tensors, and base 20B n-gram table remain intact and are never duplicated across domains or tenants.
2. **Bit-Exact Disabled / Empty-Auth Parity:** When **Neural Memory** is disabled, when no namespaces are authorized for a request, or when no verified memory key matches, the residual injection path bypasses completely — producing bit-exact logits identical to the unmodified base model.
3. **Hard Pre-Lookup Permission Boundary:** Routing filters strictly to `authorized_namespaces` **before** relevance scoring or lookup. Unauthorized banks (such as a private enterprise bank during a public session) are never scored and never read, enforcing zero cross-tenant leakage by construction.
4. **Verified Sparse Key Matching:** Memory lookups require verified namespace-scoped key matches; hash collisions with mismatched keys resolve to a clean miss rather than injecting noise into the residual stream.
5. **Runtime Residual Composition (Zero Weight Merging):** Memory banks compose dynamically in the residual stream at inference time:
   $$h' = h_{\mathrm{base}} + \sum_{i \in \operatorname{TopK}(r(h, p) \mid \mathcal{A})} g_i(h, m_i, p)\, P_i(m_i)$$
   where $\mathcal{A}$ is the authorized namespace set and $p$ indexes the reasoning pass. Mounting, updating, or revoking a domain bank requires zero permanent weight merging.
6. **Transactional Neural Patch Lifecycle:** Knowledge artifacts are distributed as immutable, versioned **Neural Patches** supporting isolated per-namespace updates, explicit conflict resolution, verifiable deletion, and atomic rollback.

---

## 4. Adaptive Recurrence & Controlled-Retest Discipline

Multi-hop queries spanning multiple independent memory banks (e.g., resolving an internal entity in Bank A and fetching its downstream dependency in Bank B) benefit from iterative latent reasoning across mid-stack layers.

However, Zen 7 explicitly incorporates the **Dec 7 controlled-retest caveat on Looped Zen 7**: independent controlled re-evaluation demonstrated that **naive zero-shot test-time looping** on an unmodified Zen 7 backbone does **not** reliably improve reasoning accuracy and can degrade calibration while multiplying latency.

Consequently, Zen 7 enforces three disciplined recurrence rules:
1. **No Naive Zero-Shot Looping:** Standard single-pass queries execute strictly in `P = 1` pass with zero extra layer depth.
2. **Explicit Pass-Conditioned Routing:** Multi-pass MoDE execution is trained and qualified with pass-specific routing signals and isolated per-pass cache keys `(pass_idx, authorized_namespaces)` so Pass 1 and Pass 2 attend to distinct memory hops without cache bleed.
3. **Budgeted Early Exit:** Adaptive depth activates selectively on multi-hop or high-uncertainty tasks under strict latency caps, keeping steady-state single-pass overhead within the `≤ 5%` pre-release gate.

---

## 5. Three-Component Compression: Zen 7 Mini & Zen 7 Nano

Compression in the Zen 7 family follows a strict **teacher-first sequence**:

1. **Validate Official Flagship Teacher (`Zen 7` 35B-A3B MoDE):** All MoDE routing, memory, and general intelligence gates must clear first.
2. **Compress Intelligence Without Shrinking Architecture (`Zen 7 Mini` 35B-A3B Ternary QAT):** Apply ternary quantization-aware training against the validated Zen 7 MoDE teacher using a **three-component precision budget**:
   - **35B-A3B Sparse Backbone:** Ternary QAT on linear expert projections while preserving higher precision for sensitive routing gates, norms, and attention projections.
   - **20B N-Gram Embedding Table:** Compact quantized / host-tiered storage decoupled from dense GPU VRAM so lookup capacity stays intact without bloating device memory.
   - **2B MTP Module:** Retained at compact high precision (BF16/FP8/INT8) to maximize draft acceptance under **DFlash** block-parallel speculative decoding and **AMD Zen 7 fused kernels**.
3. **Distill for Ultra-Edge Hardware (`Zen 7 Nano` `0.6B–4B`):** Only after Zen 7 Mini validates does edge distillation begin for smartphones, embedded ARM64 devices, and in-browser WebGPU runtimes (`hanzoai/ml#102`).

---

## 6. Multi-Teacher Coding Specialization Roadmap (`Zen 7 Coder`)

**Zen 7 Coder** (`hanzoai/ml#98`) specializes the 35B-A3B MoDE backbone for real-world, multi-file agentic software engineering. Its open training architecture synthesizes four complementary breakthroughs from recent open agentic research:

- **Multi-Teacher Coding Distillation (`Alibaba AgenticBigBang / Logics-SWE 35B`):** Distilling diverse verified software-engineering trajectories from multiple frontier coding teachers directly into a 35B-A3B MoE student rather than relying on single-teacher synthetic traces.
- **Zero-Mismatch Reinforcement Learning (`vLLM zero-mismatch RL`):** Eliminating numerical and kernel divergence between the rollout inference engine and the training backend so on-policy RL remains stable across long multi-turn coding sessions.
- **Decoupled Agent RL Orchestration (`Microsoft Agent Lightning v1.0`):** Separating sandboxed tool/repository execution environments from policy optimization so multi-turn HIP-0300 MCP and CLI workflows train cleanly at scale.
- **Verifiable Trajectory Synthesis (`AitherZeal v2`):** Filtering training and refinement traces strictly through executable unit tests, typechecks, and minimal-diff audits rather than heuristic preference labels.

Paired with **Freehand** minimal-harness execution and `hanzo-engine`'s local AST code-intelligence index (`~500k tok/s`), Zen 7 Coder targets coding quality **approaching or exceeding the strongest published agentic-coding baselines** at local 35B-A3B cost.

---

## 7. Kai & Nio: Separating Learned Judgment from Deterministic Policy

Conflating probabilistic language generation with hard security and compliance enforcement creates brittle guardrails. Zen 7 architecturally separates the two concerns:

| Layer | Responsibility | Implementation |
|---|---|---|
| **Zen (MoDE)** | General reasoning, multimodal synthesis, coding, and memory composition | 35B-A3B sparse MoDE + Neural Memory |
| **Kai** | Fast structured classification, consequence prediction, and risk/tool triage | Lightweight decision routing heads inside MoDE (avoiding unnecessary autoregressive tokens) |
| **Nio** | Policy profiles, engagement scope bounds, abstention on uncertainty, and mandatory human authorization | **Deterministic Rust enforcement** — never approximated via neural weights alone |
| **Sekai** | Predicted environmental state & outcome simulation before committing high-impact actions | Companion simulation layer (expanding into Satori & Zen 8 / Mugen) |

High-impact actions in **Zen 7 Enterprise** and **Zen 7 Cyber** (`hanzoai/cyber` OpenCyber) pass through Nio's deterministic verification boundary before execution, guaranteeing that operator authorization and scope limits hold even under adversarial prompt injection.

---

## 8. Local Private AI via `hanzo-engine` & Hanzo Desktop

Frontier intelligence is most valuable when users and organizations can run it privately on hardware they control:

- **1-Click Offline Deployment:** **[Hanzo Desktop](https://hanzo.app)** provides one-click installation and offline execution of Zen open weights on macOS, Windows, and Linux with zero account requirement and zero cloud egress.
- **Native OpenAI-Compatible Serving (`hanzo-engine`):** Serves GGUF, safetensors, and optional MLX checkpoint interchange builds locally over Metal, CUDA, ROCm, and CPU (zero Python MLX runtime) with built-in HIP-0300 MCP tool routing and local AST code indexing (`< 2 min` for 100M+ tokens).
- **Verified Local Hardware Throughput (Apple M4 Max Metal):** Measured via `hanzo-engine` on Apple M4 Max (128 GB unified memory, `zenlm/zen7-35b-a3b-mlx-4bit`, `greedy-argmax`):

| Concurrency | Decode (`128` tok) | Prefill (`512` tok) |
|---:|---:|---:|
| `c = 1` | **`87.04 tok/s`** | **`744.83 tok/s`** |
| `c = 4` | **`70.72 tok/s`** | **`850.00 tok/s`** |
| `c = 8` | **`94.56 tok/s`** | **`856.86 tok/s`** |

---

## 9. Pre-Release Acceptance Gates & Scientific Governance

> **Explicit Notice:** Every numerical threshold in the table below represents a **proposed release gate — not a measured result**. Interim experimental metrics remain private during active development to prevent premature claims. Final signed release weights will ship with complete, independently reproducible verification artifacts recorded via `/v1/research` under **HIP-0512**, **HIP-1145**, and **HIP-1334**.

| # | Qualification Gate | Proposed Release Target *(Not Measured)* | Verification Scope |
|---|---|---|---|
| **1** | **Held-Out Single-Fact Memory Recall** | **`≥ 95%`** | Unseen domain & enterprise facts mounted via Neural Memory |
| **2** | **Autonomous Multi-Hop Composition** | **`≥ 90%`** | Zero-oracle cross-bank multi-hop queries |
| **3** | **General Intelligence Retention** | **`≤ 1.0 pp` regression** | Paired HumanEval (`pass@1`), GSM8K, and MMLU vs stock baseline |
| **4** | **MoDE Inference Overhead** | **`≤ 5%`** | Matched steady-state latency overhead in `hanzo-engine` |
| **5** | **Ternary Compression Fidelity (Zen 7 Mini)** | **Within `≤ 1.0 pp` of FP32** | Open benchmarks + held-out memory recall parity |
| **6** | **Native Runtime Parity** | **Qualified** | Bit-exact disabled bypass & kernel parity across Metal, CUDA, CPU |
| **7** | **Coding Specialization (Zen 7 Coder)** | **Approaching / exceeding the strongest published agentic-coding baselines** | Executable SWE / repository repair & HIP-0300 agentic benchmarks |
| **8** | **Zero-Leakage & Tenant Isolation** | **`0` leaks / `0` unauthorized reads** | Automated public OSS leak audit + cross-namespace isolation checks |

---

## 10. Zen Generation Lineage: Zen 1 → Zen 7 → Zen 8

To deliver a rock-solid, reproducible open-weight release without architectural churn, the Zen family maintains a crisp generational boundary:

| Generation | Scope & Architectural Focus | Access |
|---|---|---|
| **Zen 1 – Zen 6** | Earlier open-weight generations establishing foundational dense, MoE, coding, and multimodal open weights. | Open Weights ([Zen LM](https://huggingface.co/zenlm)) |
| **Zen 7 *(Current Flagship)*** | Current flagship programmable **MoDE** generation (`35B-A3B` MoDE + Neural Memory + Ternary Mini + Coder + Nano + Enterprise + Cyber; frozen scope on the three-component Zen 7 `35B-A3B` + `20B` n-gram + `2B` MTP foundation and **Kai / Nio** separation). | [hanzo.ai/zen7](https://hanzo.ai/zen7) · Apache 2.0 & Private Alpha |
| **Zen 8 *(Early Research Access)*** | Next-generation open architecture — **native block diffusion, hybrid autoregressive / diffusion / flow-matching, omnimodal (Text/Code/Image/Video/Audio/3D/Tables/Graphs), symbolic logic & exact solvers, and energy-based reasoning** (not restricted to Zen 7). | [hanzo.ai/zen8](https://hanzo.ai/zen8) · Early Research Access |
| **Mugen *(Proprietary Zen 8 Enterprise)*** | Adaptive intelligence runtime across 6 timescales. | [hanzo.ai/mugen](https://hanzo.ai/mugen) · Research Access |
| **Satori *(Adaptive Reasoning)*** | **Zen 7 MoDE + Sekai + Kai/Nio + continual learning**. | [hanzo.ai/satori](https://hanzo.ai/satori) · Research Access |

---

## References & External Research Context

1. **35B-A3B & Dec 7 Official 2B MTP Weights** — Three-component hybrid Gated DeltaNet + sparse MoE + 20B n-gram embedding + 2B Multi-Token Prediction foundation.
2. **Looped Zen 7 Controlled Retest (Dec 7)** — Empirical re-evaluation demonstrating that naive zero-shot test-time looping does not reliably improve Zen 7 accuracy without trained pass-conditioned recurrence.
3. **Alibaba AgenticBigBang / Logics-SWE 35B** — Multi-teacher agentic software engineering distillation into 35B-A3B sparse MoE architectures.
4. **vLLM Zero-Mismatch RL** — Training-inference parity for stable long-horizon on-policy reinforcement learning.
5. **Microsoft Agent Lightning v1.0** — Decoupled agentic reinforcement learning framework for multi-turn tool-using environments.
6. **AitherZeal v2** — Execution-verified coding trajectory synthesis and refinement.
7. **DFlash & AMD Zen 7 Fused Kernels** — Block-parallel speculative decoding and fused MoE / linear-attention hardware acceleration.
8. **Freehand Minimal Harness (`arXiv:2612.02442`)** — Minimal-overhead agent execution harness design.
9. **Hanzo Improvement Proposals (`hips.hanzo.ai`)** — **HIP-0300** (19-tool canonical MCP surface), **HIP-0512**, **HIP-1145**, and **HIP-1334** (`/v1/research` reproducible scientific governance).

---

*Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111 · CEO: [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO: [Zach Kelling](https://www.linkedin.com/in/zeekay/) · [hanzo.ai](https://hanzo.ai) · [hanzo.app](https://hanzo.app) · [hanzo.ai/beta](https://hanzo.ai/beta) · [papers.hanzo.ai](https://papers.hanzo.ai) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)*
