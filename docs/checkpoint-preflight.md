# Zen 7 NVFP4 converter preflight

Use `zen7-shards` on a complete, immutable local download of a single revision. It never infers shard membership from a sequence of filenames. Some valid downloads skip shard numbers.

```sh
cargo build --locked -p zen7-qual --bin zen7-shards
target/debug/zen7-shards "$SNAPSHOT"
```

Exit zero means strict layout. Each name has exactly one physical owner and one matching index entry. The checker validates header lengths, tensor extents, payload coverage and the declared total when present. An unindexed loop sidecar can yield `core_layout_ok=true` and `strict_layout_ok=false` with a nonzero exit status. This distinguishes a loader that follows the index from a converter that scans every file.

## Prepare a separate input directory

Use a trusted, reviewed pin file for the downloaded revision. Independently reconcile discrepancies in the publisher's checksums before treating an export as a release. The pin file is external to the download. It must identify the index and every weight, including the loop sidecar.

```json
{
  "repo": "zenlm/zen7-35b-a3b-nvfp4",
  "revision": "<full 40-hex commit>",
  "index_sha256": "<64-hex SHA-256 of model.safetensors.index.json>",
  "files": [
    {"name": "<shard>.safetensors", "bytes": 1234, "file_sha256": "<64-hex SHA-256>"}
  ]
}
```

Populate those values from a verified revision and independent hashes. Avoid minting pins from the files under review. The directory must contain the complete set. Files absent from the pin file, missing weights and mismatches stop the export.

```sh
target/debug/zen7-shards "$SNAPSHOT" --pins "$PINS" --stage "$NEW_OUTPUT"
target/debug/zen7-shards "$NEW_OUTPUT/model"
```

Use an absent output name under an existing directory outside the source. Point the converter only at `$NEW_OUTPUT/model`. Keep `auxiliary/` for the separate loop weights and `receipt.json` for the per-file hashes. The source files and the original index remain unchanged. The output contains static tokenizer and model configuration files when available, with no remote code. Run custom tokenizers separately in a trusted runtime.

The exporter copies weights by default. On Unix, add `--link` to link unchanged weights to immutable blobs in the local cache. Keep the cache in place, never write through these links and never distribute a linked view as a self-contained export. A shard with the redundant scale still needs space for the corrected copy.

The only automatic repair is for the published layer-1 PLE `ngram_embedding.weight_scale` duplicate. Both copies must have the same four bytes, dtype F32 and shape [1]. The exporter retains the indexed copy, preserves metadata and verifies the remaining payload byte stream. It rejects other duplicates, misplaced names, unknown extras and partially indexed sidecars. An independent converter load and output parity test still have to pass before release.

## Review headers without the weight payloads

```sh
target/debug/zen7-shards "$CAPTURE_DIRECTORY" --headers "$CAPTURE_MANIFEST"
```

Include the complete index and a range capture per shard containing the little-endian eight-byte length and exactly the JSON header bytes. Add `header` (capture filename) and `header_sha256` to each pin entry. The manifest must enumerate every shard at the revision. Header mode reports `full_payloads_verified=false` and cannot stage anything. Full verification covers the source index and weights. It does not authenticate the pin file or validate optional configuration files.
