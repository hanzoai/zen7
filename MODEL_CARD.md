---
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: hanzo-engine
language:
- en
tags:
- zen7
- zenlm
- hanzo
- zoo
- moe
- mode
- recurrent-loop
- neural-memory
- nvfp4
- ternary
- multimodal
- open-weights
- apache-2.0
metrics:
- accuracy
- tokens_per_second
model-index:
- name: zenlm/zen7-35b-a3b
  results:
  - task:
      type: text-generation
      name: Paired 48-Task Blackwell Recurrent Loop Eval (passes=1 vs passes=3)
    metrics:
    - type: accuracy
      value: 0.6250
      name: Pass@1 Accuracy (passes=1, 30/48 @ 21.17 tok/s)
    - type: accuracy
      value: 0.7292
      name: Pass@1 Accuracy (passes=3, 35/48 @ 10.19 tok/s; +10.42 pp, 0 regressions)
  - task:
      type: agentic-next-action
      name: Paired 20-Task Real-Trajectory Next-Action Eval (Baseline vs +Jin 2, temp=0)
    metrics:
    - type: accuracy
      value: 0.8500
      name: Baseline Accuracy (17/20)
    - type: accuracy
      value: 0.9500
      name: +Jin 2 Untrusted Prediction Evidence (19/20; +10.0 pp, 0 regressions on 6 wrong Jin 2 Top-1 hints)
---

# Zen 7: Open-Weight 35B-A3B MoE Family — Model Card

> **Open Weights · Apache 2.0 (Public Tiers) & Private Alpha (Enterprise / Cyber)**  
> **Zen 7** is the seventh-generation open-weight model family co-developed by **Zen LM / Hanzo AI, Inc.** and **Zoo Labs Foundation Inc. (501(c)(3))**.  
> **Weights:** [`huggingface.co/zenlm`](https://huggingface.co/zenlm) · **Hosted API:** [`https://api.hanzo.ai/v1/chat/completions`](https://api.hanzo.ai) · **Local Runtime:** `hanzo model run zen7` / [`hanzo-engine`](https://github.com/hanzoai/engine) / [Hanzo Desktop](https://hanzo.app).

---

## 1. Role in the Hanzo Cognitive Stack

Hanzo AI Research separates generative modeling, adaptive routing, typed judgment, predictive latent dynamics, and spatial world state into distinct models (**Enso 1**, **Zen 7**, **Kai 2**, **Jin 2**, and **Sekai 1**):

| Pillar | Role | Surface / Integration |
|---|---|---|
| **Zen 7** ([`huggingface.co/zenlm`](https://huggingface.co/zenlm) · [`hanzoai/zen7`](https://github.com/hanzoai/zen7)) | Open-weight generative reasoning, coding, multimodal & edge model (Apache 2.0, with Zoo Labs Foundation 501(c)(3)) | Local via `hanzo-engine` / Hanzo Desktop & hosted via `POST https://api.hanzo.ai/v1/chat/completions`; consumes `hanzo.jin.zen_evidence.v1` as bounded (`<= 16 KiB`) untrusted reference data |
| **Enso 1** ([`hanzoai/enso`](https://github.com/hanzoai/enso)) | Learned per-request adaptive routing & training-free fan-out synthesis | `POST https://api.hanzo.ai/v1/chat/completions` |
| **Kai 2** ([`hanzoai/kai`](https://github.com/hanzoai/kai)) | Calibrated typed decisions over explicit evidence (`choice`, `score`, `noul`, abstention; zero prose) | `POST https://api.hanzo.ai/v1/decisions` & embedded C ABI (`hanzod`); paired with deterministic Nio / IAM policy boundaries |
| **Jin 2** ([`hanzoai/jin`](https://github.com/hanzoai/jin)) | Bounded one-step predictive latent state/transition dynamics (successor to Jin 1 I-JEPA / Saccade-JEPA) | Supplies `hanzo.jin.zen_evidence.v1` (`evidence_kind: "unverified_prediction"`, never injected as a system prompt) |
| **Sekai 1** ([`hanzo.ai/satori`](https://hanzo.ai/satori)) | Spatial world-state runtime | Planned **Jin 2 → Sekai 1** spatial world-state integration (**roadmap**) |

---

## 2. Architecture & Distribution Formats

- **Backbone (`35B-A3B` Sparse MoE / MoDE):** `35B` total parameters / `~3B` active per token (`256` routed experts, top-8 routing + dense shared expert), `40` hybrid 3:1 Gated DeltaNet + sparse-attention layers on a 4-stream Hyper-Connection highway, `20B` Per-Layer N-Gram Embedding (PLE) table, `2B` Multi-Token Prediction (MTP) head, and **333 multimodal vision tensors** preserved intact (`image-text-to-text`).
- **Configurable Recurrent Latent Loop Depth:** Bundled loop adapter weights (`55` loop tensors) allow test-time latent refinement without changing model weights:
  - **`passes = 1..3`:** Qualified (verified paired accuracy lift with zero regressions below).
  - **`passes = 4..9`:** **Experimental** (not yet qualified for production defaults).
- **Dense-Only Alignment Preserving Routed Experts:** Alignment and neutrality fusion target dense BF16 projections (e.g., `76` dense BF16 `L24..39` tensors targeted by `v7.1-neutral` rank-32 adapter) while mutating **`0` NVFP4 routed experts**, preserving pretrained expert specialization.
- **Native Pure-Rust Stack & Quantized Releases (`huggingface.co/zenlm`):** Served natively by `hanzo-engine` across Apple Silicon (Metal), NVIDIA GPUs (CUDA), and AMD GPUs (ROCm) with zero Python ML runtime dependencies:
  - **BF16 Safetensors:** [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b)
  - **NVFP4 (Blackwell FP4 + BF16 dense + loop weights):** [`zenlm/zen7-35b-a3b-nvfp4`](https://huggingface.co/zenlm/zen7-35b-a3b-nvfp4), [`zenlm/zen7-coder-35b-a3b-nvfp4`](https://huggingface.co/zenlm/zen7-coder-35b-a3b-nvfp4), [`zenlm/zen7-cyber-35b-a3b-nvfp4`](https://huggingface.co/zenlm/zen7-cyber-35b-a3b-nvfp4)
  - **Recurrent Loop & Ternary LoRA Adapters:** [`zenlm/zen7-35b-a3b-ternary-loop-lora`](https://huggingface.co/zenlm/zen7-35b-a3b-ternary-loop-lora), [`zenlm/zen7-coder-35b-a3b-loop-lora`](https://huggingface.co/zenlm/zen7-coder-35b-a3b-loop-lora), [`zenlm/zen7-cyber-35b-a3b-loop-lora`](https://huggingface.co/zenlm/zen7-cyber-35b-a3b-loop-lora)
  - **GGUF (`Q2_K`–`Q8_0` + shared `Q8_0` PLE) & Ternary / 2-bit Mini (`PQ2_0`, `PTQ1_0-QAT`):** [`zenlm/zen7-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF), [`zenlm/zen7-mini-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-mini-35b-a3b-GGUF)
  - **3-bit / 4-bit / 6-bit / 8-bit MLX Interchange:** Optional checkpoint interchange format loaded natively by `hanzo-engine` Metal (zero Python MLX runtime)

---

## 3. Zen 7 Variant Index

| Variant | Hugging Face / Track | Visibility & License | Role | Detailed Card |
|---|---|---|---|---|
| **`Zen7-35B-A3B`** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) · [`zenlm/zen7-35b-a3b-nvfp4`](https://huggingface.co/zenlm/zen7-35b-a3b-nvfp4) · [`zenlm/zen7-35b-a3b-ternary-loop-lora`](https://huggingface.co/zenlm/zen7-35b-a3b-ternary-loop-lora) · [`GGUF`](https://huggingface.co/zenlm/zen7-35b-a3b-GGUF) | Public · Apache 2.0 | Flagship `35B-A3B` MoDE reasoning, multimodal (`333` vision tensors), & recurrent loop teacher | [`model_cards/ZEN7_PUBLIC_CARD.md`](./model_cards/ZEN7_PUBLIC_CARD.md) |
| **`Zen7-Coder-35B-A3B`** | [`zenlm/zen7-coder-35b-a3b-nvfp4`](https://huggingface.co/zenlm/zen7-coder-35b-a3b-nvfp4) · [`zenlm/zen7-coder-35b-a3b-loop-lora`](https://huggingface.co/zenlm/zen7-coder-35b-a3b-loop-lora) · [`MLX 4-bit`](https://huggingface.co/zenlm/zen7-coder-35b-a3b-mlx-4bit) | Public · Apache 2.0 | Agentic software engineering specialist (`v7.1-neutral + coder-r16`); strictly isolated from private repos and Cyber transforms | [`model_cards/ZEN7_CODER_CARD.md`](./model_cards/ZEN7_CODER_CARD.md) |
| **`Zen7-Cyber-35B-A3B`** | [`zenlm/zen7-cyber-35b-a3b-nvfp4`](https://huggingface.co/zenlm/zen7-cyber-35b-a3b-nvfp4) · [`zenlm/zen7-cyber-35b-a3b-loop-lora`](https://huggingface.co/zenlm/zen7-cyber-35b-a3b-loop-lora) · [`MLX 4-bit`](https://huggingface.co/zenlm/zen7-cyber-35b-a3b-mlx-4bit) | Authorized · Kai/Nio/IAM-gated | Defensive & authorized security engineering specialist (`v7.1-neutral + cyber-r4`) paired with OpenCyber & deterministic Kai/Nio boundaries | [`model_cards/ZEN7_CYBER_CARD.md`](./model_cards/ZEN7_CYBER_CARD.md) |
| **`Zen7-Mini-35B-A3B`** | [`zenlm/zen7-mini-35b-a3b-GGUF`](https://huggingface.co/zenlm/zen7-mini-35b-a3b-GGUF) (`PQ2_0`, `PTQ1_0-QAT`) · [`zenlm/zen7-35b-a3b-ternary-loop-lora`](https://huggingface.co/zenlm/zen7-35b-a3b-ternary-loop-lora) | Public · Apache 2.0 | Same `35B-A3B` architecture compressed via 2-bit / ternary QAT for consumer workstations and edge servers | [`model_cards/ZEN7_MINI_CARD.md`](./model_cards/ZEN7_MINI_CARD.md) |
| **`Zen7-Nano`** | `zenlm/zen7-nano-*` (`0.6B` / `2B` / `4B`, post-Mini roadmap) | Public · Apache 2.0 | Compact distilled models for mobile, embedded, and in-browser WebGPU private inference (`hanzoai/ml#102`) | [`model_cards/ZEN7_NANO_CARD.md`](./model_cards/ZEN7_NANO_CARD.md) |
| **`Zen7-Enterprise`** | `zenlm/zen7-35b-a3b-enterprise` | Private Alpha · Commercial | Frozen public Zen 7 foundation + tenant-isolated Private Neural Memory & versioned Neural Patches | [`model_cards/ZEN7_ENTERPRISE_CARD.md`](./model_cards/ZEN7_ENTERPRISE_CARD.md) |

---

## 4. Verified Measured Receipts

All figures below are **measured receipts** from paired evaluations—kept strictly separate from proposed pre-release gate targets in Section 5.

### 4.1 Paired 48-Task Blackwell Recurrent Loop Evaluation (`passes = 1` vs `passes = 3`)

Identical checkpoint and identical grading harness comparing single-pass decode (`passes = 1`) against 3-pass recurrent latent refinement (`passes = 3`):

| Configuration | Accuracy | Decode Throughput | Delta vs `passes = 1` | Qualification Status |
|---|---:|---:|---|---|
| **`passes = 1`** | `30 / 48` (**62.50%**) | `21.17 tok/s` | Baseline | **QUALIFIED** |
| **`passes = 3`** | `35 / 48` (**72.92%**) | `10.19 tok/s` | **+5 tasks (+10.42 pp), 0 regressions** | **QUALIFIED** |
| **`passes = 4..9`** | — | — | Not yet qualified | **EXPERIMENTAL** |

### 4.2 Paired 20-Task Real-Trajectory Next-Action Evaluation (`+Jin 2` Untrusted Evidence)

Measured at `temperature = 0` on held-out real agent trajectories, supplying **Jin 2** (`hanzo.jin.zen_evidence.v1`, bounded `<= 16 KiB`, `evidence_kind: "unverified_prediction"`) strictly as untrusted reference data:

| Arm | Accuracy | Outcome Breakdown | Robustness to Wrong Jin 2 Top-1 Hints |
|---|---:|---|---|
| **Baseline (Zen 7 only)** | `17 / 20` (**85.0%**) | Baseline | — |
| **`+Jin 2` (`hanzo.jin.zen_evidence.v1`)** | `19 / 20` (**95.0%**) | **+10.0 pp** (`2` wins / `0` losses / `18` ties) | **0 regressions across all 6 wrong Jin 2 Top-1 hints** |

### 4.3 Verified Local Apple M4 Max Metal Throughput (`hanzo-engine`)

Measured on Apple M4 Max (128 GB unified memory, native Metal backend, `greedy-argmax`, `zenlm/zen7-35b-a3b-mlx-4bit`):

| Concurrency | Decode (`128` tok) | Prefill (`512` tok) |
|---:|---:|---:|
| `1` | **`87.04 tok/s`** | **`744.83 tok/s`** |
| `4` | **`70.72 tok/s`** | **`850.00 tok/s`** |
| `8` | **`94.56 tok/s`** | **`856.86 tok/s`** |

---

## 5. Qualification, Provenance & Identity Gate Status

Zen 7 maintains explicit content-addressed provenance in [`manifests/canonical_references.json`](./manifests/canonical_references.json) (`zen7-canonical-references-v1`). Unverified artifacts and pending gates are explicitly flagged—never overclaimed or fabricated:

- **Frozen NVFP4 & Mini GGUF Releases:**
  - `zen7-v7.1-nvfp4` (`ab01af3565...`), `zen7-coder-nvfp4` (`29ca56a2b4...`), `zen7-cyber-nvfp4` (`fa5fa20992...`), and `zen7-original-nvfp4` (`d5d8a07683...`) have Hugging Face commit SHAs, `index_sha256`, `adapter_sha256` (`ea172eeacc...`), and `loop_weights_sha256` (`6b0c781f14...`) verified. Full per-shard payload digests (`shard_sha256s`, `artifact_manifest_sha256`) remain **pending verification** (`null` in the manifest).
  - `zen7-mini-pq2-0` (`12.27 GB`) and `zen7-mini-ptq1-0-qat` (`10.22 GB`) plus companion `Zen7-Mini-35B-A3B-PLE-Q4_0.gguf` (`11.52 GB`) have verified LFS SHA-256 digests from Hugging Face.
- **Pending BF16 Candidate & Identity / Neutrality Gates:**
  - `zen7-v7.1-bf16` remains status **`candidate`** pending blind rubric and neutrality/identity gate completion prior to full BF16 promotion.
  - External reference entries (such as `jason-zen7-nvfp4-external-ref`) remain **`pending_mirror`** with `null` digests until mirrored and SHA-256 verified.
- **Experimental vs. Qualified Loop Depth:** Only `passes = 1..3` are qualified; `passes = 4..9` remain **experimental**.
- **Proposed Release Gates (Not Yet Published Receipts):** General benchmark targets listed in [`README.md`](./README.md) (HumanEval, GSM8K, MMLU regression `<= 1.0 pp`, single-fact recall `>= 95%`, multi-hop composition `>= 90%`) are **proposed release gates**, not yet published full-suite receipts.
- **Roadmap Integrations:** Planned **Jin 2 → Sekai 1** spatial world-state integration and **Zen 7 Nano** (`0.6B–4B`) post-Mini distillation remain roadmap items.

---

## 6. Quickstart

### Local Private Inference (Native Rust `hanzo-engine`, Zero Cloud Egress)

```bash
npm i -g hanzo
hanzo model run zen7
```

Or serve directly via `hanzo-engine` (OpenAI-compatible `/v1/chat/completions`):

```bash
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900
```

### Hosted Hanzo API (`https://api.hanzo.ai`)

Authenticate with Hanzo IAM (`https://hanzo.id`) or a scoped API key (`HANZO_API_KEY`; no static admin tokens):

```bash
curl https://api.hanzo.ai/v1/chat/completions \
  -H "Authorization: Bearer $HANZO_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "zen7", "messages": [{"role": "user", "content": "Explain Mixture of Experts routing."}]}'
```

---

## 7. White Paper, Related Models & Links

- **Zen 7 White Paper & Reports:**
  - **Zen 7 White Paper (PDF):** [github.com/hanzoai/papers/blob/main/zen/zen7_whitepaper.pdf](https://github.com/hanzoai/papers/blob/main/zen/zen7_whitepaper.pdf) · [papers.hanzo.ai](https://papers.hanzo.ai)
  - **MoDE Architecture Draft:** [`paper/ZEN7_MODE_WHITEPAPER.md`](./paper/ZEN7_MODE_WHITEPAPER.md)
  - **Deployment Case Study:** [`paper/ZEN7_CASE_STUDY.md`](./paper/ZEN7_CASE_STUDY.md)
- **Provenance Manifest & Per-Variant Cards:** [`manifests/canonical_references.json`](./manifests/canonical_references.json) · [`model_cards/`](./model_cards/)
- **Weights & API:** [huggingface.co/zenlm](https://huggingface.co/zenlm) · [api.hanzo.ai](https://api.hanzo.ai) · [docs.hanzo.ai](https://docs.hanzo.ai)
- **Related Models:**
  - **Enso 1 (Adaptive Routing & Synthesis):** [`hanzoai/enso/MODEL_CARD.md`](https://github.com/hanzoai/enso/blob/main/MODEL_CARD.md)
  - **Kai 2 (Decision Intelligence):** [`hanzoai/kai/cards/kai-2.md`](https://github.com/hanzoai/kai/blob/main/cards/kai-2.md)
  - **Jin 2 (Predictive Latent Dynamics):** [`hanzoai/jin/MODEL_CARD.md`](https://github.com/hanzoai/jin/blob/main/MODEL_CARD.md)
- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc. (501(c)(3)) · [hanzo.ai](https://hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo)
