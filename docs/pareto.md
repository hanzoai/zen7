# Compare Zen 7 with a matched control

Run `cargo run --locked -p zen7-qual --bin zen7-frontier -- trials.json` in the managed benchmark environment. The CLI reads a JSON array and writes one comparison per matched cohort. This example shows one row with placeholders for full lowercase hex digests.

```json
{
  "cohort": {
    "protocol_sha256": "<registered study digest>",
    "dataset_sha256": "<ordered held-out tasks and scoring rules>",
    "tokenizer_sha256": "<tokenizer and chat template>",
    "hardware_sha256": "<host, accelerator, software and load policy>",
    "decoding_sha256": "<sampling, batching and concurrency>",
    "budget_sha256": "<output, time and tool limits>",
    "engine_commit": "<40 hex>",
    "harness_commit": "<40 hex>",
    "total": 100
  },
  "arm": {
    "hf_repo": "zenlm/zen7-35b-a3b-nvfp4",
    "hf_commit": "<40 hex>",
    "variant_sha256": "<selected HF files, hashes and runtime options>"
  },
  "trial": 1,
  "receipt_sha256": "<unique source receipt>",
  "answered": 100,
  "correct": 72,
  "p95_ms": 1650,
  "tokens_per_second": 42.1,
  "peak_mib": 51200
}
```

Before aggregation, verify the fresh private Science Ledger receipts against the registered protocol and immutable Hugging Face revisions. Record each complete paired repetition under a distinct trial number shared across arms. Keep every designated task in the denominator. Include failures in the source evidence. Incomplete trials cannot qualify. The CLI validates identifiers and measurements offline. The producer must authenticate receipts, validate actual weight bytes and confirm the external model is independent.

Use at least two paired repetitions of Zen 7 and a control outside the ZenLM namespace. Freeze task order, seeds, timeout handling, measurement intervals, scoring and resource budgets in the protocol. A changed cohort field starts a separate comparison. The command lists excluded cohorts and exits unsuccessfully if no comparison qualifies.

Each point reports pooled accuracy, median across trial p95 request latencies, median aggregate generated tokens per second and the highest observed device memory use in MiB. A point dominates another if it achieves at least the same accuracy and throughput with no greater latency or memory use, improving at least one dimension. Ties survive. These measured tradeoffs describe only the tested arms. Quantify uncertainty from the paired item records and confirm on a fresh split before making performance claims.
