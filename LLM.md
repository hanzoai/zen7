# Zen 7 — Native Rust MoDE, Neural Memory & Per-Expert Adaptation on the 35B-A3B Architecture

## Model weights and evaluation

Hugging Face is the source of truth for all model weights. Resolve each repository and revision on the Hub. Treat every local directory as a cache. A dry run describes one invocation and cannot establish what the Hub contains.

Use `zen7-hf` in managed checks to compare current public heads with `manifests/huggingface.weights.json`. Use `--pinned` to reproduce a prior inventory. Use `--snapshot` to print a candidate inventory for review. All modes surface checksum conflicts. This verifies metadata and file sets. Validate the downloaded bytes against the pins before loading.

Keep new weights, adapters, loop and PLE files on the Hub with their intended visibility. Before promoting a candidate, check its target revision, tensor ownership, provenance, checksums and release gates. After upload, independently fetch the resulting commit and file hashes, record the immutable references in Science Ledger and update the lock by PR. Keep the previous revision available for rollback. Never change a checksum just to silence a mismatch.

See [matched Pareto comparisons](docs/pareto.md) for the evidence required before reporting quality or efficiency gains.

## Native Execution Stack: Rust All the Way Down

Zen 7 has **zero Python MLX runtime dependencies** across serving, inference testing, evaluation, quantization, memory programming, baking, and training. Every layer of the active Zen 7 stack is **Rust all the way down**:

- **Inference (`hanzo-engine`):** Native Rust serving across **Metal on Apple Silicon**, **CUDA on NVIDIA DGX/RTX**, and **ROCm on AMD EVO** (OpenAI-compatible `/v1/chat/completions`, HIP-0300 MCP, DFlash 2 / 2B MTP speculative decoding, LSA).
- **Training & Adaptation (`hanzo-ml`):** Native Rust training, distillation, and per-expert BF16-sourced adapters applied without dequantizing base weights:
  $$y_e = Q(W_e)x + s_e B_e (A_e x)$$
- **Quantization (`hanzo-quant`) & Kernel DSL:** Native Rust GGUF and ternary/low-bit quantization plus DSL-lowered Metal/CUDA/ROCm kernels.
- **Programmable Memory (`EngramEdit` / `MoDE`):** Sparse Mixture of Diverse Experts routing and versioned Neural Patches over a single **shared canonical `Q8_0` PLE n-gram table** (`/data/models/ple/ple-c7311d67….gguf`), avoiding per-variant duplication of the 20B PLE lookup table.
- **MLX Checkpoint Interchange Only:** MLX safetensors checkpoints (`zenlm/zen7-35b-a3b-mlx-*`) are strictly an **optional checkpoint interchange format** loaded natively by `hanzo-engine` on Apple Silicon Metal — never a Python MLX runtime dependency.

## Model Family Boundaries

- **Zen 7 (`zen7`):** Flagship `35B-A3B` MoDE public open-weight model (`Apache 2.0`).
- **Zen 7 Mini (`zen7-mini`):** Ternary QAT compression of the validated Zen 7 MoDE teacher.
- **Zen 7 Nano (`zen7-nano-*`):** Distilled `0.6B–4B` edge/mobile/browser models downstream of Mini.
- **Zen 7 Coder (`zen7-coder`):** Focused strictly on agentic software engineering + programmable OSS N-gram memory (strictly isolated from private repos; **does not** inherit Cyber refusal-removal transformations).
- **Zen 7 Enterprise (`zen7-enterprise`):** Private Alpha tenant-isolated Neural Memory & Neural Patches.
- **Zen 7 Cyber (`zen7-cyber`):** Private Alpha defensive & authorized security model paired with OpenCyber and deterministic **Kai / Nio** authorization.

## Repository Layout (100% Pure Rust Workspace)

- `Cargo.toml` — Root Rust workspace manifest (`crates/zen7-core`, plus sibling qualification/benchmark crates).
- `crates/zen7-core/` — Pure-Rust core library & CLI (`adaptive.rs`, `ternary.rs`, `memory_gate.rs`, `router.rs`, `dataset.rs`) with zero Python ML dependencies.
- `crates/zen7-core/tests/no_python_guard.rs` — Automated regression guard (`test_zero_python_ml_runtime`) failing if any `.py` file exists outside `_archive/` or any active file imports `torch`, `mlx`, `mlx_lm`, `transformers`, or `vllm`.
- `model_cards/ZEN7_*.md` & `paper/` — Model cards, MoDE white paper, and Hanzo deployment case study.
- `_archive/` — Retired Python MLX scripts and historical pilot report (preserved for reference only; never imported or executed).

## Archived Legacy Python Scripts → Native Rust Replacements

| Retired / Archived Python File | Retired Role | Canonical Native Rust Replacement |
|---|---|---|
| `zen7_adaptive.py`, `zen7_ternary.py`, `enso_router.py`, `zen7_align.py`, `dataset_zen7.py`, `dataset_zen7_identity.py`, `eval_zen7_identity.py`, `run_zen7_factorial_loop.py`, `test_zen7_unified.py`, `tests/test_no_python_mlx.py` | All root & test Python scripts (retired) | `crates/zen7-core/` (`cargo test --workspace`) + `test_zero_python_ml_runtime` |
| `_archive/zen7_runtime.py` | Python MLX Zen 7 recurrent serving runtime | `hanzo-engine` (Metal / CUDA / ROCm) + Kernel DSL + `MoDE` |
| `_archive/test_zen7_runtime.py` | Python MLX unit tests | `hanzo-engine` & `hanzo-ml` Rust test suite (`cargo test`) + `crates/zen7-core/tests/no_python_guard.rs` |
| `_archive/eval_zen7_validation.py` | Python MLX 4-arm inference harness | Native Rust evaluation harness against `hanzo-engine` (`/v1/chat/completions`) |
| `_archive/train_zen7_pass_bias.py` | Python MLX `pass_bias` trainer | `hanzo-ml` (`MoDE` / `EngramEdit` pass-conditioned routing) |
| `_archive/train_zen7_identity.py` | Python MLX LoRA trainer & AFQ fuser | `hanzo-ml` + per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| `_archive/bake_zen7_release.py` | Python MLX shard baker & refusal probe | `hanzo-ml` + `EngramEdit` / `MoDE` + `hanzo-quant` (shared `Q8_0` PLE `/data/models/ple/ple-c7311d67….gguf`) |
| `_archive/export_and_publish_zen7.py` | Python MLX quant exporter & publisher | `hanzo-quant` (GGUF + optional MLX checkpoint interchange) + `hf` CLI |
| `_archive/VALIDATION_REPORT.md` | Early Python MLX `pass_bias` pilot report | `/v1/research` Rust verification receipts (`HIP-0512`, `HIP-1145`, `HIP-1334`) |

## Running & Verification

```bash
# Run all pure-Rust unit, integration, and zero-Python regression guard tests
cargo test --workspace

# Run Clippy with warnings denied
cargo clippy --workspace --all-targets -- -D warnings

# Serve locally with native Rust hanzo-engine (Metal / CUDA / ROCm)
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900
```

## Instruction File Symlinks

`LLM.md` is canonical; `AGENTS.md`, `CLAUDE.md`, and `GEMINI.md` are symlinks to `LLM.md`.
