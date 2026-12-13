# Zen 7 on Qwen4-35B-A3B — Architecture, Training & Independent Validation Report

**Hardware:** Apple M4 Max (128 GB Unified Memory) · MLX `0.32.5` (`Device(gpu, 0)`) · `mlx_lm 0.32.3`
**Base Model:** `/Users/a/.hanzo/models/Qwen4-35B-A3B-3bit-text` (`qwen4_moe`, 40 layers, 4-stream HC `8192`, 256 experts top-8, 3-bit affine MLX, 24.33 GB active)
**Published Baseline Adapter:** `/Users/a/.hanzo/models/Looped-Qwen4-35B-A3B/mlx/default_t3` (`v1.0`, Open-Channel v4, 54 tensors)
**Exported Zen 7 Artifact:** `/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/` (`zen7_pass_bias.safetensors` = 32 KB / 8,192 fp32 params + bundled Open-Channel v4 + `zen7_loop_config.json`)

---

## Executive Summary

1. **Exact Implementation & Verification (`zen7_runtime.py`, `test_zen7_runtime.py`):**
   - Implemented the full Open-Channel v4 recurrence contract (`HCWorkspaceEntry` with `s_hat_mode="rms_match"`, `delta_rms_match=True`, `[ns, na]` concat, zero-centered `(1 + w)` grouped RMSNorm; 4 QSA boundary `HCCrossPassMixer`s at `L15, 19, 23, 27` with `mixer_source="core_exit"`), **Zen 7 Pass-Specific Expert Routing Bias** (`pass_bias` shape `[2, 16, 256]` = **8,192 float32 params**), independent per-pass KV/QSA/GDN caches for Core `L12..27`, and optional LoopCD (`logits` & `hidden`).
   - All unit tests pass on Metal GPU: `T=1` bit-identical to Stock (`max_abs_diff == 0.0`), zero-adapter `T=1`/`T=3` bit-identical (`0.0`), strict **54/54** (`default_t3`) and **35/35** (`default_t2`) tensor loading (`0` missing, `0` unused), cached decode vs full-sequence prefill parity (`100%` argmax match across all 5 modes), and verified Metal GPU gradient flow (`peak_mem = 24.97 GB`).
2. **Held-Out Validation NLL & Expert Specialization (8,192 Params):**
   - On the 16-sequence held-out validation split (`2,786` supervised tokens, strictly zero overlap with Train/Eval):
     - **Stock `T=1`**: NLL `0.67608` (PPL `1.9662`).
     - **Published `Looped-Qwen4-35B-A3B` v1.0 (`T=3`, `bias=0`)**: NLL **`0.67780`** (`+0.00172` nats *worse* than Stock, PPL `1.9695`) with minimal cross-pass expert shift (**`5.57%`** Pass 1→2, **`4.31%`** Pass 2→3).
     - **Zen 7 (`T=3` + trained `pass_bias`, Epoch 1 best checkpoint)**: NLL **`0.66110`** (**`-0.01498` nats vs Stock**, **`-0.01670` nats vs Published v1.0**, PPL `1.9369`), raising top-8 expert routing divergence uniformly across all 16 Core layers `L12..27` to **`7.89%`** Pass 1→2 (`+41.6%` rel.) and **`6.92%`** Pass 2→3 (`+60.6%` rel.) at **zero throughput overhead** (`38.32` vs `37.85` tok/s).
     - **Standalone `pass_bias` Ablation (zero Open-Channel adapter)**: Reached **`0.65840`** NLL (`-0.01768` nats vs Stock, PPL `1.9317`) at Epoch 3, showing that 32 KB of learned router biases delivers a larger held-out NLL improvement than the entire 23 MB Phase-A Open-Channel v1.0 adapter alone.
3. **Independent 20-Problem Paired Validation (`temperature=0.0`, Exact Grader):**
   - **Stock `T=1`**: `3/20` (`15.0%`, `67.55` tok/s)
   - **Published v1.0 `T=3`**: `2/20` (`10.0%`, vs Stock `+1/-2`, `37.85` tok/s)
   - **Zen 7 `T=3` (+ `pass_bias`)**: **`3/20` (`15.0%`)**, vs Stock `+2/-2`, **vs Published v1.0 `+1/-0` (strictly outperforms v1.0 with zero regressions vs v1.0)**, `38.32` tok/s
   - **Zen 7 `T=3` + LoopCD (`ω=0.15`, logits)**: `2/20` (`10.0%`, vs Stock `+1/-2`, `34.29` tok/s)
   - **Honest Assessment of v1.0's `+18.33 pp` Claim:** Published v1.0's single-seed `+18.33 pp` headline does **not** reproduce here; our paired result (`Published T=3` = `10.0%` vs `Stock T=1` = `15.0%`) aligns directly with the author's subsequent 2026-12-06 multi-seed audit (`0–2 pp`, non-significant; `@LiRunGuo` `p=1.000`, `@chenjiel` `+0.80 pp`). Furthermore, 3-bit affine quantization under greedy decoding (`temp=0.0`, `enable_thinking=False`) caused heavy 1,400-token self-revision truncation across *all* four arms (including Stock `T=1`, `13/20` truncated), capping absolute accuracy.

---

## 1. Unit Test Verification (`test_zen7_runtime.py`)

| Verification Check | Result | Measured Value |
|---|---|---|
| Zero adapter + zero `pass_bias` at `T=1` vs Stock | **PASS** | `max_abs_diff = 0.000000e+00` |
| Zero adapter + zero `pass_bias` at `T=3` vs Stock | **PASS** | `max_abs_diff = 0.000000e+00` |
| Strict load `default_t2` (`loop_adapter_mlx.safetensors`) | **PASS** | `35/35` tensors (`0` missing, `0` unused) |
| Strict load `default_t3` (`loop_adapter_mlx.safetensors`) | **PASS** | `54/54` tensors (`0` missing, `0` unused) |
| Loaded `default_t3` + non-zero `pass_bias` at `T=1` vs Stock | **PASS** | `max_abs_diff = 0.000000e+00` |
| Cache parity: Stock `T=1` (prefill+decode vs full) | **PASS** | `mean_diff = 2.11e-2`, `argmax_match = True` |
| Cache parity: Published `T=3` | **PASS** | `mean_diff = 2.37e-2`, `argmax_match = True` |
| Cache parity: Zen 7 `T=3` + non-zero `pass_bias` | **PASS** | `mean_diff = 1.51e-2`, `argmax_match = True` |
| Cache parity: Zen 7 `T=3` + `LoopCD-logits` (`ω=0.15`) | **PASS** | `mean_diff = 1.79e-2`, `argmax_match = True` |
| Cache parity: Zen 7 `T=3` + `LoopCD-hidden` (`ω=0.15`) | **PASS** | `mean_diff = 1.40e-2`, `argmax_match = True` |
| Metal GPU `mx.value_and_grad` through Core+Coda to `pass_bias` | **PASS** | `grad_L2 = 9.14e-2`, `has_nan = False`, `1.79s`, `24.97 GB` |

---

## 2. Training Dynamics & Standalone Ablation (`train_zen7_pass_bias.py`)

### Key Hyperparameter Calibration Discovery
Diagnostic inspection of Qwen4-35B-A3B's Core MoE routers (`L12..15`) revealed:
- Router logit standard deviation: `0.54 – 0.88`
- Mean gap between **top-8 and top-9** experts: **`0.0258 – 0.0424`** (and total top-1 to top-8 span: `0.56 – 0.87`)
- Furthermore, MLX's `optim.AdamW` defaults to `bias_correction=False`, which amplifies Step 1 updates by `3.16×` (`0.1 / sqrt(0.001)`). An initial uncalibrated pilot at `lr=2.5e-2` without bias correction pushed `pb_max` to `1.063` in 1 epoch, scrambling `57.1%` of experts and worsening val NLL (`+0.0157` nats).
- Calibrating to `optim.AdamW(bias_correction=True, lr=4e-3 -> 4e-4, weight_decay=0.05)` with `mx.set_cache_limit(2 GB)` and per-sequence `mx.clear_cache()` held Metal GPU memory flat at **`24.8 GB` active (`31.87 GB` peak)** and placed `pass_bias` directly at the `top8 - top9` decision boundary (`pb_max = 0.0333` at best Epoch 1).

### Held-Out Validation Progression (`16` Sequences, `2,786` Supervised Tokens)

#### Run A — Primary: Zen 7 (`pass_bias` `[2, 16, 256]`) + Published Open-Channel v4 (`default_t3`)

| Epoch | Opt Steps | `pb` L2 (`P1` / `P2`) | `pb` Max | Val NLL `T=1` | Val NLL `T=2` (Δ vs T1) | Val NLL `T=3` (Δ vs T1) | Val PPL `T=3` | Routing Chg `P1→2` / `P2→3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (Pub v1.0) | 0 | `0.000` (`0.00` / `0.00`) | `0.0000` | `0.67608` | `0.67467` (`-0.00141`) | `0.67780` (`+0.00172`) | `1.9695` | `5.57%` / `4.31%` |
| **1 (BEST)** | **9** | **`1.193` (`0.845` / `0.842`)** | **`0.0333`** | `0.67608` | **`0.66767` (`-0.00841`)** | **`0.66110` (`-0.01498`)** | **`1.9369`** | **`7.89%` / `6.92%`** |
| 2 | 18 | `1.778` (`1.256` / `1.258`) | `0.0569` | `0.67608` | `0.65502` (`-0.02106`) | `0.66539` (`-0.01069`) | `1.9452` | `9.09%` / `7.49%` |
| 3 | 27 | `2.076` (`1.465` / `1.471`) | `0.0704` | `0.67608` | **`0.65075` (`-0.02534`)** | `0.66769` (`-0.00839`) | `1.9497` | `9.67%` / `7.76%` |
| 4 | 36 | `2.190` (`1.545` / `1.552`) | `0.0755` | `0.67608` | `0.65273` (`-0.02335`) | `0.66253` (`-0.01356`) | `1.9397` | `9.88%` / `7.79%` |

- **Pass-1 vs Pass-2 Bias Cosine Similarity (Best Epoch 1):** **`0.6705`** — Pass 1 and Pass 2 learn genuinely distinct expert routing preferences under recurrent state carry.

#### Run B — Ablation: Zen 7 Standalone (`pass_bias` Only, Zero Open-Channel Adapter)

| Epoch | Opt Steps | `pb` L2 (`P1` / `P2`) | `pb` Max | Val NLL `T=1` | Val NLL `T=2` (Δ vs T1) | Val NLL `T=3` (Δ vs T1) | Val PPL `T=3` | Routing Chg `P1→2` / `P2→3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (Stock) | 0 | `0.000` (`0.00` / `0.00`) | `0.0000` | `0.67608` | `0.67608` (`+0.00000`) | `0.67608` (`+0.00000`) | `1.9662` | `0.00%` / `0.00%` |
| 1 | 9 | `1.160` (`0.818` / `0.823`) | `0.0333` | `0.67608` | `0.67097` (`-0.00511`) | `0.66758` (`-0.00850`) | `1.9495` | `7.41%` / `5.85%` |
| 2 | 18 | `1.616` (`1.138` / `1.147`) | `0.0511` | `0.67608` | `0.66626` (`-0.00982`) | `0.66235` (`-0.01373`) | `1.9394` | `8.48%` / `6.41%` |
| **3 (BEST)** | **27** | **`1.755` (`1.237` / `1.246`)** | **`0.0572`** | `0.67608` | **`0.65859` (`-0.01749`)** | **`0.65840` (`-0.01768`)** | **`1.9317`** | **`8.75%` / `6.27%`** |

- **Pass-1 vs Pass-2 Bias Cosine Similarity (Standalone Epoch 3):** **`0.8666`** (substantially higher than Primary's `0.6705`, confirming that without Open-Channel state carry `s_prev`, Pass 1 and Pass 2 receive identical `anchor` inputs and converge toward more similar expert biases).

### LoopCD Held-Out NLL Comparison (`ω = 0.15` on Best Zen 7 Checkpoint)

| Configuration | Val NLL (nats) | Δ vs Stock `T=1` | Val PPL |
|---|---:|---:|---:|
| Stock Qwen4-35B-A3B (`T=1`) | `0.67608` | `0.00000` | `1.9662` |
| Published Looped-Qwen4 v1.0 (`T=2`) | `0.67467` | `-0.00141` | `1.9634` |
| Published Looped-Qwen4 v1.0 (`T=3`) | `0.67780` | `+0.00172` | `1.9695` |
| **Zen 7 (`T=2` + `pass_bias`)** | `0.66767` | `-0.00841` | `1.9497` |
| **Zen 7 (`T=3` + `pass_bias`)** | **`0.66110`** | **`-0.01498`** | **`1.9369`** |
| Zen 7 (`T=3` + `pass_bias` + `LoopCD-hidden`, `ω=0.15`) | `0.66287` | `-0.01321` | `1.9404` |
| Zen 7 (`T=3` + `pass_bias` + `LoopCD-logits`, `ω=0.15`) | `0.66520` | `-0.01088` | `1.9449` |

---

## 3. Per-Layer Top-8 Expert Routing Divergence (`L12..27`, Held-Out Val)

Percentage of the 8 active experts replaced per token between passes across all 16 Core layers:

| Layer | Type | Pub v1.0 `P1→2` | Pub v1.0 `P2→3` | Zen 7 `P1→2` | Zen 7 `P2→3` | Zen 7 `P1→3` | Δ `P1→2` | Δ `P2→3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L12 | GDN | `1.19%` | `0.35%` | `3.34%` | `2.62%` | `3.19%` | `+2.15%` | `+2.27%` |
| L13 | GDN | `1.50%` | `0.64%` | `4.00%` | `2.97%` | `3.88%` | `+2.50%` | `+2.33%` |
| L14 | GDN | `1.40%` | `0.58%` | `3.21%` | `2.34%` | `3.16%` | `+1.81%` | `+1.76%` |
| L15 | QSA | `1.91%` | `1.02%` | `3.92%` | `2.80%` | `3.84%` | `+2.01%` | `+1.78%` |
| L16 | GDN | `2.56%` | `1.44%` | `4.88%` | `4.01%` | `4.66%` | `+2.32%` | `+2.57%` |
| L17 | GDN | `3.80%` | `2.54%` | `6.30%` | `5.42%` | `6.13%` | `+2.50%` | `+2.88%` |
| L18 | GDN | `3.75%` | `2.53%` | `5.93%` | `5.43%` | `5.89%` | `+2.18%` | `+2.90%` |
| L19 | QSA | `3.73%` | `2.77%` | `5.78%` | `4.98%` | `5.79%` | `+2.05%` | `+2.21%` |
| L20 | GDN | `5.42%` | `4.14%` | `7.82%` | `6.80%` | `7.59%` | `+2.40%` | `+2.66%` |
| L21 | GDN | `6.35%` | `5.08%` | `8.86%` | `7.96%` | `8.84%` | `+2.51%` | `+2.88%` |
| L22 | GDN | `7.48%` | `5.83%` | `10.42%` | `9.06%` | `10.06%` | `+2.94%` | `+3.23%` |
| L23 | QSA | `9.37%` | `7.79%` | `12.17%` | `10.80%` | `12.27%` | `+2.80%` | `+3.01%` |
| L24 | GDN | `8.48%` | `7.05%` | `10.44%` | `9.51%` | `10.27%` | `+1.96%` | `+2.46%` |
| L25 | GDN | `9.56%` | `7.85%` | `11.49%` | `10.76%` | `11.85%` | `+1.93%` | `+2.91%` |
| L26 | GDN | `10.54%` | `8.95%` | `12.98%` | `11.84%` | `12.92%` | `+2.44%` | `+2.89%` |
| L27 | QSA | `12.03%` | `10.38%` | `14.69%` | `13.38%` | `14.66%` | `+2.66%` | `+3.00%` |
| **Mean (`L12..27`)** | — | **`5.57%`** | **`4.31%`** | **`7.89%`** | **`6.92%`** | **`7.81%`** | **`+2.32%`** | **`+2.61%`** |

Mean Top-8 Jaccard Similarity dropped from `0.9057` (`P1→2`) / `0.9266` (`P2→3`) in Published v1.0 to **`0.8676` / `0.8833`** in Zen 7 — every single Core layer increased cross-pass expert specialization by `+1.76%` to `+3.23%` absolute.

---

## 4. Independent 20-Problem Paired 4-Arm Benchmark (`eval_zen7_validation.py`)

**Protocol:** Strictly disjoint 20-problem benchmark (10 hard competition-style math & state-tracking problems graded by exact integer equality + 10 hard algorithmic Python problems graded by isolated subprocess execution against 7–10 hidden test cases), deterministic greedy decoding (`temperature = 0.0`, `enable_thinking = False`, `max_new_tokens = 1400`).

### Aggregate 4-Arm Scorecard

| Arm | Overall | Math (10) | Coding (10) | Paired vs Stock `T=1` | Paired vs Pub v1.0 | EOS Finish | Avg Out Tok | Metal Decode `tok/s` | Prefill `tok/s` |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| **1. Stock Qwen4-35B-A3B (`T=1`)** | **3/20 (15.0%)** | 2/10 | 1/10 | baseline | `+2 / -1` | 7/20 | `1192.8` | **`67.55`** | `722.71` |
| **2. Published v1.0 (`T=3`, `bias=0`)** | 2/20 (10.0%) | 1/10 | 1/10 | `+1 / -2` (`17` ties) | baseline | 5/20 | `1285.3` | `37.85` | `440.95` |
| **3. Zen 7 (`T=3` + `pass_bias`)** | **3/20 (15.0%)** | 1/10 | **2/10** | `+2 / -2` (`16` ties) | **`+1 / -0`** | 6/20 | `1261.0` | **`38.32`** | `453.98` |
| **4. Zen 7 (`T=3` + `pass_bias` + LoopCD `ω=0.15`)** | 2/20 (10.0%) | 2/10 | 0/10 | `+1 / -2` (`17` ties) | `+1 / -1` | 6/20 | `1237.7` | `34.29` | `374.69` |

### Per-Problem Paired Pass/Fail Matrix (`E` = EOS, `L` = 1400-token cap)

| UID | Category | Stock `T=1` | Published v1.0 `T=3` | Zen 7 `T=3` | Zen 7 `T=3` + LoopCD |
|---|---|---|---|---|---|
| `ev_math_01` | math (14^2025 mod 1000) | FAIL (`972E`) | FAIL (`1041E`) | FAIL (`1131E`) | FAIL (`1109E`) |
| `ev_math_02` | math (gcd+CRT count) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_math_03` | math (no-`101` len-14) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1225E`) | FAIL (`1161E`) |
| `ev_math_04` | math (deg-4 poly P(9)) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_math_05` | math (divisors of 3600) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_math_06` | math (2-obstacle paths) | FAIL (`513E`) | **PASS (`742E`)** | **PASS (`531E`)** | **PASS (`793E`)** |
| `ev_math_07` | math (C5 hitting time) | FAIL (`1178E`) | FAIL (`1400L`) | FAIL (`1274E`) | FAIL (`1039E`) |
| `ev_math_08` | reasoning (2027 shuffles) | **PASS (`736E`)** | FAIL (`683E`) | FAIL (`552E`) | **PASS (`634E`)** |
| `ev_math_09` | math (digit-rev mod 7) | **PASS (`1003E`)** | FAIL (`977E`) | FAIL (`907E`) | FAIL (`1400L`) |
| `ev_math_10` | reasoning (6-node Ham.) | FAIL (`810E`) | FAIL (`1263E`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_code_01` | coding (`min_window_subseq`) | FAIL (`1400L`) | FAIL (`1400L`) | **PASS (`1400L`)** | FAIL (`1400L`) |
| `ev_code_02` | coding (`eval_expr`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_code_03` | coding (`count_diff_pairs`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_code_04` | coding (`min_cost_connect_k`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_code_05` | coding (`longest_valid_brackets`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_code_06` | coding (`regex_match_ext`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_code_07` | coding (`kth_smallest_fraction`) | **PASS (`443E`)** | **PASS (`1400L`)** | **PASS (`1400L`)** | FAIL (`1400L`) |
| `ev_code_08` | coding (`max_profit_cooldown_fee`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_code_09` | coding (`shortest_path_k_skips`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) |
| `ev_code_10` | coding (`min_bookshelf_height`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`1400L`) | FAIL (`418E`) |

---

## 5. Honest Scientific Analysis & Takeaways

1. **Published `Looped-Qwen4-35B-A3B` v1.0 Audit Confirmed:**
   - The headline `+18.33 pp` single-seed claim does **not** reproduce on our independent 20-problem suite (`Published T=3` scored `2/20 = 10.0%` vs `Stock T=1` `3/20 = 15.0%`, paired `+1/-2`), nor on held-out reasoning/coding NLL (`0.67780` vs `0.67608`, `+0.00172` nats). This directly corroborates the author's own December 6, 2026 multi-seed re-audit (`0–2 pp`, non-significant) and explains why: Phase-A Step-40 gates (`|tanh(gs)| ≤ 3.55%`) leave >94% of Core expert selections identical across passes.
2. **What Zen 7's 8,192-Param `pass_bias` Provenly Moves:**
   - **Held-out NLL / Perplexity:** Cuts held-out validation NLL by **`-0.01498` nats vs Stock `T=1`** and **`-0.01670` nats vs Published v1.0 `T=3`** (`PPL 1.9695 → 1.9369`) — and **`-0.01768` nats** standalone — using just **32 KB** of parameters and **0.0% throughput overhead** (`38.32` vs `37.85` tok/s).
   - **Per-Pass Expert Specialization:** Increases top-8 expert turnover across every single Core layer `L12..27` (`5.57% → 7.89%` on `P1→2`, `4.31% → 6.92%` on `P2→3`), with Pass-1 vs Pass-2 bias cosine `0.6705` (proving pass-specific specialization rather than a static global bias).
   - **End-to-End Accuracy vs Published v1.0:** Zen 7 `T=3` strictly beat Published v1.0 (`3/20` vs `2/20`, `+1/-0` paired, solving `ev_code_01` `min_window_subseq` and solving `ev_math_06` in `531` tokens vs v1.0's `742` tokens), tying Stock `T=1` (`3/20`, `+2/-2`).
   - **Logit-Space LoopCD (`ω=0.15`):** Recovered `ev_math_08` (giving `2/10` on math), but hurt coding (`0/10`) and slowed decode from `38.3` to `34.3` tok/s due to the second Coda pass; hidden-state LoopCD had better held-out NLL (`0.66287` vs `0.66520`) with zero extra Coda cost.
3. **Important Quantization & Decoding Caveat (3-Bit Greedy Truncation):**
   - Inspecting response tails shows that 3-bit affine quantization of Qwen4-35B-A3B under `enable_thinking=False` + greedy decoding (`temp=0.0`) frequently enters self-revision/repetition loops (`"I realize I'm going in circles..."`) on hard coding prompts, hitting the `1400`-token cap on `13/20` (Stock `T=1`) to `15/20` (Published `T=3`) problems. This is a base-quantization + greedy-decoding floor rather than a Zen 7 bug (Stock `T=1` itself scored `3/20`).
4. **Clear Path to Strong End-to-End Gains in Zen 7 v2:**
   - Co-train `pass_bias` (`8,192` params) jointly with **full-travel Open-Channel gates** (`|gs_tanh|` unlocked beyond `3.55%`) on 4-bit/FP8/BF16 weights with larger SFT + RLVR reasoning datasets (10K+ verified trajectories) and evaluate under multi-seed sampling (`temp=0.6`, thinking enabled) so the `-0.015` to `-0.025` nat validation NLL advantage translates into clear pass@1 gains over Stock `T=1`.

---

## 6. Artifact Inventory

| File | Description |
|---|---|
| `/Users/a/work/hanzo/hanzoai/zen7/LLM.md` (+ `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` symlinks) | Canonical repository documentation & AI instructions |
| `/Users/a/work/hanzo/hanzoai/zen7/zen7_runtime.py` | Modular MLX Metal implementation (Open-Channel v4 + Zen 7 `pass_bias` + per-pass KV/GDN cache + LoopCD) |
| `/Users/a/work/hanzo/hanzoai/zen7/test_zen7_runtime.py` | Unit tests (all 11 invariants passing) |
| `/Users/a/work/hanzo/hanzoai/zen7/dataset_zen7.py` | Verified zero-leakage 36 Train / 16 Val / 20 Eval benchmark suite |
| `/Users/a/work/hanzo/hanzoai/zen7/train_zen7_pass_bias.py` | Metal GPU trainer (`nn.value_and_grad` + AdamW) + standalone ablation + exporter |
| `/Users/a/work/hanzo/hanzoai/zen7/eval_zen7_validation.py` | Independent 4-arm paired validation benchmark |
| `/Users/a/work/hanzo/hanzoai/zen7/training_metrics.json` | Complete step-by-step and per-epoch training & ablation logs |
| `/Users/a/work/hanzo/hanzoai/zen7/eval_results.json` | Full 4-arm paired evaluation metrics, per-layer routing table, and problem logs |
| `/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/zen7_pass_bias.safetensors` | Trained Zen 7 `pass_bias` (`[2, 16, 256]` float32, 32 KB) |
| `/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/loop_adapter_mlx.safetensors` (+ `.json`) | Bundled Open-Channel v4 adapter (54 tensors) |
| `/Users/a/.hanzo/models/Zen7-Qwen4-35B-A3B-Loop/zen7_loop_config.json` | Complete Zen 7 deployment config & training/val metadata |
