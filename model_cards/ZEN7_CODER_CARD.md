---
license: apache-2.0
pipeline_tag: text-generation
library_name: transformers
base_model: zenlm/zen7-35b-a3b
language:
- en
tags:
- zen7
- zen7-coder
- zenlm
- hanzo
- zoo
- code
- agentic-coding
- moe
- mcp
- mlx
- gguf
---

# Zen 7 Coder (`zenlm/zen7-coder`)

> **Release status: HOLD — research preview, not the official Zen 7 release.** The intended architecture is MoDE (Mixture of Diverse Experts), a Qwen4-derived architecture designed for programmable Neural Memory and composable intelligence. Existing checkpoints are experimental controls; they do not establish full MoDE functionality, foundation non-regression, native compatibility, or production readiness. Every model and format requires an immutable checkpoint, independently verified model-quality and runtime receipts, and release approval. Kernel throughput is not model-quality evidence. Any historical results below apply only to the identified research checkpoint and evaluation subset. Training, export and deployment workflows are not guaranteed available.


**Zen 7 Coder** is the open-weight agentic software engineering specialist from **Hanzo AI, Inc.** (CEO [Antje Worring](https://www.linkedin.com/in/antje-worring/) · Founding CTO [Zach Kelling](https://www.linkedin.com/in/zeekay/)) and **Zoo Labs Foundation Inc.** ([Zen LM](https://huggingface.co/zenlm)), built on the **Zen 7 (35B-A3B MoE)** foundation and tracked under [`hanzoai/ml#98`](https://github.com/hanzoai/ml/issues/98).

Released under **Apache 2.0**, Zen 7 Coder is trained exclusively on license-cleared public open-source software repositories, verified engineering workflows, and public benchmarks (`0` private internal repository paths).

---

## Model Overview

| Attribute | Specification |
|---|---|
| **Repository** | [`zenlm/zen7-coder`](https://huggingface.co/zenlm/zen7-coder) |
| **Base Model** | [`zenlm/zen7-35b-a3b`](https://huggingface.co/zenlm/zen7-35b-a3b) |
| **License** | Apache 2.0 (Open Weights) |
| **Pipeline Tag** | `text-generation` |
| **Parameters** | 35B total / ~3B active per token (sparse MoE: 256 routed experts, top-8 routing + dense shared expert) |
| **Languages** | TypeScript/TSX, Rust, Go, Python, SQL, Solidity, Shell, C/C++ |
| **Data Boundary** | Public OSS only — automated leak screening (`0` private internal repository paths) |

---

## Engineering Capabilities

1. **Minimal-Diff Senior Engineering Discipline:** Solves root causes with the smallest complete, readable diff — avoiding speculative abstractions, wrapper bloat, and dead code.
2. **Repository & Module Hygiene:**
   - Enforces modular file boundaries (targeting `<= 1,000` lines per source file)
   - Consistent `.ts` / `.tsx` conventions in TypeScript repositories
   - Cross-boundary contract verification across APIs, schemas, types, CLI flags, and SDKs
3. **Runtime-Proof Verification:** Prioritizes live typechecks, unit tests, builds, and concrete command outputs over unverified claims, surfacing residual risks clearly.
4. **Full 19-Tool HIP-0300 MCP & Native AST Retrieval:**
   - Native `<tool_call>` proficiency across `fs`, `code`, `exec`, `git`, `fetch`, `workspace`, `browser`, `ui`, `kai`, `plan`, `memory`, `tasks`, `tracker`, `coding`, `research`, `skills`, and `hanzo`
   - Pairs directly with `hanzo-engine`'s local AST & code-intelligence index (`~500k tok/s`, <2 min for 100M+ tokens) for exact symbol, outline, and cross-reference lookup without hallucinated line numbers
5. **Public Hanzo, Lux & Zoo OSS Coverage:** Fluency across public Hanzo CLI, `hanzo-engine`, ZAP, all 5 official SDKs (TypeScript, Python, Go, Rust, IAM/UI), and public Hanzo/Lux/Zoo repositories.

---

## Verified Benchmark Gates

Zen 7 Coder is gated on independent executable coding, math, and general reasoning benchmarks alongside multi-turn MCP tool accuracy and zero-leakage checks.

| Model / Checkpoint | HumanEval (`pass@1`) | GSM8K (`exact`) | MMLU (`general`) | MCP & Coding Eval | Leaks | Status |
|---|---:|---:|---:|---|---:|---|
| **35B-A3B Base (Reference)** | `95.0%` (`38/40`) | `95.0%` (`38/40`) | `81.7%` (`49/60`) | Baseline | — | Verified (`open_bench_report_v2.json`) |
| **Zen 7 Retention Milestone (v3)** | `87.5%` (`35/40`) | **`95.0%`** (`38/40`) | **`90.0%`** (`54/60`, **`+8.3`**) | `12/12` MCP (`100%`) | **`0`** | Verified (`open_bench_report_v3_deep.json`) |
| **Zen 7 Coder (Public Release)** | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` | `HOLD — independent gate unresolved` |

---

## Research preview quickstart (verify exact revision and backend)

### Local Agentic Coding with Hanzo CLI & Hanzo Engine

```bash
# Serve Zen 7 Coder locally via Hanzo Engine
hanzo-engine serve -m zenlm/zen7-coder --port 36900

# Run an interactive or headless coding session with Hanzo Dev
hanzo dev --model zen7-coder "refactor the retry helper and add unit tests"
```

### MLX-LM (Apple Silicon)

```bash
mlx_lm.generate \
  --model zenlm/zen7-coder \
  --prompt "Write a thread-safe Go bounded worker pool with context cancellation."
```

### Transformers (Python)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "zenlm/zen7-coder"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
```

---

## Privacy & Public OSS Guarantee

- **Zero Private-Code Contamination:** Zen 7 Coder is built strictly from license-cleared public open-source codebases, public documentation, and public benchmarks, verified at `0` private repository leaks before release.
- **No Unverified Claims:** All benchmark entries for unfinished builds remain explicitly marked `HOLD — independent gate unresolved` until verified receipts are produced.

---

## Citation & Contact

- **Organizations:** Hanzo AI, Inc. & Zoo Labs Foundation Inc.
- **Leadership:** **Antje Worring**, CEO ([LinkedIn](https://www.linkedin.com/in/antje-worring/)) · **Zach Kelling**, Founding CTO ([LinkedIn](https://www.linkedin.com/in/zeekay/))
- **Corporate HQ:** Hanzo AI, Inc. · 1 Ferry Building, Suite 201, San Francisco, CA 94111
- **Links:** [hanzo.ai](https://hanzo.ai) · [hips.hanzo.ai](https://hips.hanzo.ai) · [zips.zoo.ngo](https://zips.zoo.ngo) · [github.com/hanzoai/ml/issues/98](https://github.com/hanzoai/ml/issues/98)
