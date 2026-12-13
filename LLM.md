# Zen 7 — Native Rust MoDE, Neural Memory & Per-Expert Adaptation on Qwen4-35B-A3B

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

## Repository Layout

- `eval_zen7_identity.py` — HTTP evaluation harness querying native Rust `hanzo-engine` (`--endpoint http://127.0.0.1:36900/v1/chat/completions`, stdlib `urllib.request`, zero MLX) across `--model zen7|zen7-mini|zen7-coder|zen7-cyber`.
- `dataset_zen7.py` — Zero-leakage, programmatically verified Train / Val / Independent Eval suites.
- `dataset_zen7_identity.py` — Zero-leakage Zen 7 identity, all 19 canonical Hanzo MCP (HIP-0300) tools, Hanzo procedures, and agentic coding dataset builder.
- `zen7_ternary.py`, `zen7_adaptive.py`, `zen7_align.py`, `enso_router.py`, `run_zen7_factorial_loop.py` — Pure NumPy/stdlib research specifications, Enso routing policy, and Ed25519 closed-loop factorial runner.
- `tests/test_no_python_mlx.py` — Automated regression guard failing if any Python MLX runtime dependency is reintroduced outside `_archive/`.
- `test_zen7_unified.py` — Unit and integration test suite for the pure-NumPy/stdlib research modules.
- `model_cards/ZEN7_*.md` & `paper/` — Model cards, MoDE white paper, and Hanzo deployment case study.
- `_archive/` — Retired Python MLX scripts and historical pilot report (preserved for reference only; never imported or executed).

## Archived Python MLX Scripts → Native Rust Replacements

| Archived Python / MLX File | Retired Role | Canonical Native Rust Replacement |
|---|---|---|
| `_archive/zen7_qwen4.py` | Python MLX Qwen4 recurrent serving runtime | `hanzo-engine` (Metal / CUDA / ROCm) + Kernel DSL + `MoDE` |
| `_archive/test_zen7_qwen4.py` | Python MLX unit tests | `hanzo-engine` & `hanzo-ml` Rust test suite (`cargo test`) + `tests/test_no_python_mlx.py` |
| `_archive/eval_zen7_validation.py` | Python MLX 4-arm inference harness | HTTP eval against `hanzo-engine` (`/v1/chat/completions`) + `run_zen7_factorial_loop.py` |
| `_archive/train_zen7_pass_bias.py` | Python MLX `pass_bias` trainer | `hanzo-ml` (`MoDE` / `EngramEdit` pass-conditioned routing) |
| `_archive/train_zen7_identity.py` | Python MLX LoRA trainer & AFQ fuser | `hanzo-ml` + per-expert BF16-sourced adapters ($y_e = Q(W_e)x + s_e B_e (A_e x)$) |
| `_archive/bake_zen7_release.py` | Python MLX shard baker & refusal probe | `hanzo-ml` + `EngramEdit` / `MoDE` + `hanzo-quant` (shared `Q8_0` PLE `/data/models/ple/ple-c7311d67….gguf`) |
| `_archive/export_and_publish_zen7.py` | Python MLX quant exporter & publisher | `hanzo-quant` (GGUF + optional MLX checkpoint interchange) + `hf` CLI |
| `_archive/VALIDATION_REPORT.md` | Early Python MLX `pass_bias` pilot report | `/v1/research` Rust verification receipts (`HIP-0512`, `HIP-1145`, `HIP-1334`) |

## Running & Verification

```bash
# Serve locally with native Rust hanzo-engine (Metal / CUDA / ROCm)
hanzo-engine serve -m zenlm/zen7-35b-a3b-mlx-4bit --port 36900

# Run the HTTP evaluation harness against hanzo-engine (zero MLX dependency)
python3 eval_zen7_identity.py --endpoint http://127.0.0.1:36900/v1/chat/completions --model zen7

# Run the no-Python-MLX regression guard
python3 -m unittest tests/test_no_python_mlx.py
```

## Instruction File Symlinks

`LLM.md` is canonical; `AGENTS.md`, `CLAUDE.md`, and `GEMINI.md` are symlinks to `LLM.md`.
