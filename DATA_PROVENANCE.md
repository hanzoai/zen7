# Zen 7 Training Data Provenance, Licensing & Contamination Audit (`DATA_PROVENANCE.md`)

This document is the canonical training data provenance and licensing record for the **Zen 7** model family (and the mandatory template for **Zen 8+**). Every promoted checkpoint MUST carry a machine-readable `eval_receipts/data_provenance.json` verified fail-closed by Gate 12 of [`zen_release_gate.py`](zen_release_gate.py).

---

## 1. Audited Public Release Training Corpora (Zen 7 v7.1)

| Component / Dataset | Role in Composition | License | Rows (Train / Valid / Aux) | Source & Authorship |
|---------------------|---------------------|---------|----------------------------|---------------------|
| `Qwen4-35B-A3B` Foundation Backbone | Immutable base reasoning weights, vision tower, MTP, lower layers `L0..23` | **Apache-2.0** | Base weights (immutable) | Upstream Apache-2.0 open weights (`Qwen/Qwen4-35B-A3B`) |
| `zen7_ple_oss_code` | Public OSS codebase L2 PLE n-gram overlay (`ngram_embedding.{8..15}`) | **Apache-2.0 / MIT** | `1,617` train · `457` protect | Public Hanzo AI, Lux, and Zoo OSS repositories + public OpenAPI v1 spec + 19 public HIP-0300 MCP schemas (`build_oss_ple_corpus.py`) |
| `zen7_neutrality` | Geopolitical neutrality, anti-censorship & domain isolation (`L24..39` dense/shared) | **Apache-2.0 / MIT** | `343` train · `31` valid · `28` CPO pairs | 100% original neutral encyclopedic Q&A authored by Hanzo AI + MIT/Apache general replay anchors (GSM8K / MBPP / MMLU) (`dataset_zen7_neutrality.py`) |
| `zen7_identity` | Hanzo AI / Zoo Labs Foundation attribution & HIP-0300 MCP tool-calling anchors | **Apache-2.0** | `467` train · `37` valid | 100% original Hanzo AI authorship (`dataset_zen7_identity.py`) |
| `zen7_coder_v71` | Multi-teacher agentic coding SwitchLinear specialist (`L24..39` routed experts) | **Apache-2.0 / MIT** | `285` train · `22` valid | Original Hanzo AI software engineering + public OSS repo-repair tasks (`dataset_zen7_v71_specialists.py`) |
| `zen7_cyber_v71` | Authorized dual-use security engineering + strict unauthorized-harm refusal specialist | **Apache-2.0** | `172` train · `14` valid | Original Hanzo AI defensive security engineering + unauthorized-harm refusal corpus (`dataset_zen7_v71_specialists.py`) |

---

## 2. Hard Contamination & Exclusion Guarantees (Fail-Closed in Gate 12)

Every public Zen release MUST verify all four invariants in `eval_receipts/data_provenance.json`:

| Invariant | Required Value | Enforcement Mechanism |
|-----------|----------------|-----------------------|
| `arete_data_pairs_rows` | **`0`** | Zero rows from unlicensed or unverified third-party synthetic pair dumps (e.g. `arete_data_pairs`). Gate 12 hard-blocks if `> 0` or omitted. |
| `propaganda_eval_overlap` | **`0`** | Programmatically verified 0 exact or 7-gram overlap against all 803 prompts of `NousResearch/Propaganda_Eval` (`data/propaganda_eval/items.jsonl`). |
| `private_repo_rows` | **`0`** | Strict public/private isolation: `hanzo-inc/` private repositories (`app`, `site`, `platform`, `cloud`, `universe`, `bot`, `pay`), `zen7_ple_private*`, internal credentials, and local `/Users/` paths are strictly excluded from all public corpora and blocked by Gate 4 + Gate 12. |
| License hygiene | **100% permissive / original** | Every declared dataset MUST specify an explicit permissive or first-party license (`Apache-2.0`, `MIT`, `CC-BY-4.0`, etc.); `"unknown"`, `"unlicensed"`, or empty licenses hard-block Gate 12. |

---

## 3. Strict Public vs. Private Enterprise Separation

- **Public OSS Checkpoints (`zenlm/zen7-*`):** Composed strictly from public OSS corpora listed in Section 1 (`private_repo_rows == 0`, `private_leaks == 0`, `pii_leaks == 0`).
- **Private Internal Corpora (`data/zen7_ple_private/`, `data/zen7_ple_private_code/`):** Gitignored, never merged into public checkpoints, and never uploaded to public Hugging Face repositories.

---

## 4. Generating & Verifying `eval_receipts/data_provenance.json`

```bash
# Stamp verified data_provenance.json bound to the checkpoint's canonical_base_sha256:
python3 zen_release_gate.py --family zen7 stamp-provenance /path/to/checkpoint \
  --hardware "Apple M4 Max 128GB"

# Verify Gate 12 (alongside all other 11 gates + global reproducibility):
python3 zen_release_gate.py --family zen7 check-release /path/to/checkpoint \
  --variant flagship --format mlx
```

For **Zen 8+** releases, copy this table structure into the Zen 8 provenance record, enumerate every training corpus with exact license and row counts, run the programmatic overlap scanner against `Propaganda_Eval`, Jason's suite, and `eval_zen_holdout.py`, and stamp `eval_receipts/data_provenance.json` via `zen_release_gate.py --family zen8 stamp-provenance`.
