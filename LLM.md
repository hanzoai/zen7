# Zen 7 — Recurrent Reasoning + Pass-Specific Expert Routing on Qwen4-35B-A3B

**Path:** `/Users/a/work/hanzo/hanzoai/zen7`
**Artifact Export:** `/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/`

## Architecture Overview

Zen 7 extends **Qwen4-35B-A3B** (`model_type: qwen4_moe`, 40 layers, 4-stream HyperConnection highway `4 × 2048 = 8192`, 256 MoE experts with top-8 routing + shared expert, 10.2B 3-gram PLE at `L2`) with two lightweight, base-weight-preserving recurrent mechanisms over the middle 16 layers (**Core `L12..27`**, 4 macro-blocks of `[3 GatedDeltaNet + 1 QSA]`):

1. **Open-Channel v4 Pure-Recurrence Adapter** (`loop_adapter_mlx.safetensors`, 54 tensors for `T=3`):
   - `HCWorkspaceEntry` at Core entry `L12` (`s_hat_mode="rms_match"`, `delta_rms_match=True`, grouped per-stream RMSNorm `(1 + w)`, rank-128 `[ns, na]` projection, bounded `gs_tanh` & `gm_tanh` gates).
   - 4 QSA boundary `HCCrossPassMixer` modules before layers `[15, 19, 23, 27]` (`mixer_source="core_exit"`, `delta_rms_match=True`, grouped RMSNorm `(1 + w)`, rank-128 projection, `one_plus_dkappa_tanh` & `gamma_tanh` gates).
2. **Zen 7 Pass-Specific Expert Routing Bias** (`zen7_pass_bias.safetensors`, **8,192 float32 parameters**):
   - Learnable `pass_bias` of shape `(T_max - 1, 16, 256)` for passes `p = 1..T-1` and Core layers `L12..27`.
   - Adds per-pass, per-layer, per-expert bias directly to MoE router logits before top-8 selection:
     `logits = router(x.astype(float32)) + pass_bias[pass_id - 1, layer_idx - 12]`
   - At `T=1` (Pass 0), `pass_bias` is inactive -> bit-identical to Stock Qwen4-35B-A3B.
3. **Independent Per-Pass KV & GDN Caches**:
   - Prelude `L0..11` (12 caches), Core `L12..27` (`T` independent 16-layer KV/QSA/GDN cache banks), Coda `L28..39` (12 caches).
4. **Optional LoopCD Contrastive Decoding**:
   - Supports both hidden-state extrapolation (`loop_cd_mode="hidden"`, per-stream RMS-matched before Coda) and logit-space contrastive decoding (`loop_cd_mode="logits"`, blending Pass `T` vs Pass `1` logits with weight `omega`).

## Repository Layout

- `zen7_qwen4.py` — Core MLX Metal GPU implementation of Zen 7 on Qwen4-35B-A3B.
- `test_zen7_qwen4.py` — Unit tests for bit-exact `T=1` parity, 54-tensor strict loading, cache/prefill parity, and Metal gradient flow.
- `dataset_zen7.py` — Zero-leakage, programmatically verified Train / Val / Independent Eval suites.
- `train_zen7_pass_bias.py` — Metal GPU trainer (`nn.value_and_grad` + AdamW) for the 8,192 `pass_bias` parameters + standalone ablation + checkpoint export.
- `eval_zen7_validation.py` — Paired 4-arm deterministic validation harness (NLL/PPL, expert routing Jaccard divergence, exact pass/fail accuracy, live tok/s).
- `VALIDATION_REPORT.md` — Full honest empirical validation report.
- `dataset_zen7_identity.py` — Zero-leakage Zen 7 identity, all 19 canonical Hanzo MCP (HIP-0300) tools, Hanzo procedures, agentic coding, and calibrated alignment dataset builder.
- `train_zen7_identity.py` — Fast Metal-GDN MLX LoRA trainer (`9.04M` params, assistant-only loss masking) + mixed-precision AFQ 8/3-bit weight fusion.
- `eval_zen7_identity.py` — Paired 33-prompt evaluation harness (zero-system-prompt identity, leadership, address, adversarial anti-leakage, HIP-0300 MCP `<tool_call>` XML, procedures, math/coding capability retention, benign dual-use non-refusal).
- `bake_zen7_release.py` — In-place shard-by-shard BF16 baker (zero external adapters) + unified `zen7_loop_weights.safetensors` bundler (`config.json["zen7_loop"]`).
- `export_and_publish_zen7.py` — Disk-safe multi-quant exporter & HF publisher (`zenlm/zen7-35b-a3b`, `-mlx-{2,3,4,6,8}bit`, `-GGUF`, plus `hanzoai/zen7`, `zooai/zen7`, `zenlm/zen-family` discovery cards).

## Running

Use the dedicated MLX Metal environment:

```bash
PYTHON=/Users/a/.hanzo/venvs/zen7-qwen4/bin/python3
$PYTHON test_zen7_qwen4.py
$PYTHON train_zen7_pass_bias.py
$PYTHON eval_zen7_validation.py
```

## Instruction File Symlinks

`LLM.md` is canonical; `AGENTS.md`, `CLAUDE.md`, and `GEMINI.md` are symlinks to `LLM.md`.
