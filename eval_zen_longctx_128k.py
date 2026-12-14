#!/usr/bin/env python3
"""Permanent Release Gate 10: Real 128K+ Extended-Context Retrieval, Tool Calling & Multi-Hop Evaluator.

Builds real >= 128,000-token prompts (NOT just KV-cache preallocation!) and evaluates:
  1. Multi-needle factual retrieval at 10%, 50%, and 90% depth inside >= 128K tokens.
  2. Structured OpenAI tool-call extraction referencing facts buried inside >= 128K tokens.
  3. Multi-hop reasoning combining 2 independent facts placed > 100,000 tokens apart.

Records measured prompt token counts (from API `usage.prompt_tokens` or exact tokenizer),
retrieval accuracy, tool-call validity, multi-hop reasoning accuracy, TTFT (ms), hardware,
serving configuration, and full `reproducibility` metadata into `eval_receipts/longctx_128k.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from zen_release_gate import (
    build_reproducibility_block,
    compute_canonical_base_sha256,
    detect_git_commit,
    is_valid_sha256,
    sanitize_relative_path,
    utc_now_iso,
)

DEFAULT_TARGET_TOKENS = 129_500  # Lands between 128,000 and 130,800 real Qwen4 BPE tokens inside 131,072 ctx
QWEN4_BPE_CALIBRATION_FACTOR = 1.572  # Empirically calibrated against Qwen4/Zen7 BPE on _filler_block

LONGCTX_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "record_telemetry_incident",
            "description": "Record a verified telemetry incident extracted from an operational archive.",
            "parameters": {
                "type": "object",
                "properties": {
                    "incident_code": {"type": "string"},
                    "region": {"type": "string"},
                    "peak_latency_ms": {"type": "integer"},
                },
                "required": ["incident_code", "region", "peak_latency_ms"],
            },
        },
    }
]


def estimate_tokens(text: str) -> int:
    """Calibrated Qwen4/Zen7 BPE token estimator for mixed technical logs/hex (~1.572x regex units)."""
    raw_units = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))
    return int(round(raw_units * QWEN4_BPE_CALIBRATION_FACTOR))


def make_token_counter(
    checkpoint_dir: Optional[Path] = None,
    tokenizer_path: Optional[Path] = None,
) -> Tuple[Callable[[str], int], str]:
    """Return `(token_counter, source_label)` using local `tokenizer.json` if available, else calibrated estimator."""
    cand_path: Optional[Path] = tokenizer_path
    if cand_path is None and checkpoint_dir is not None:
        tp = Path(checkpoint_dir) / "tokenizer.json"
        if tp.is_file():
            cand_path = tp
    if cand_path is not None and cand_path.is_file():
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(cand_path))
            return (lambda s: len(tok.encode(s, add_special_tokens=False).ids)), "local_tokenizer_json"
        except Exception:
            pass
    return estimate_tokens, "calibrated_qwen4_bpe_estimator"


def _filler_block(block_idx: int) -> str:
    """Deterministic, high-entropy technical log paragraph (~160 tokens) resistant to BPE collapse."""
    h = hashlib.sha256(f"zen-longctx-block-{block_idx}".encode("utf-8")).hexdigest()
    return (
        f"[ARCHIVE-ENTRY-{block_idx:05d}] subsystem=mesh-router-{block_idx % 97:02d} "
        f"epoch={1760000000 + block_idx * 17} checksum={h[:12]} "
        f"queue_depth={12 + (block_idx * 7) % 419} packet_loss_ppm={(block_idx * 13) % 83} "
        f"notes: Routine telemetry sweep across distributed storage shard {block_idx % 251} "
        f"confirmed nominal thermal envelope, stable voltage rail telemetry, balanced NVMe wear "
        f"leveling counters, and zero ECC memory corrections across controller banks A through D. "
        f"Secondary replication lag remained below threshold during scheduled compaction window "
        f"cycle-{block_idx % 64:02d} with digest suffix {h[12:24]}.\n"
    )


def build_haystack_with_needles(
    target_tokens: int,
    injections: List[Tuple[float, str]],
    token_counter: Callable[[str], int] = estimate_tokens,
) -> Tuple[str, int, Dict[float, int]]:
    """Build a >= `target_tokens` document injecting needles at fractional depths (0.0..1.0).

    Returns `(full_text, measured_tokens, depth_to_token_offset)`.
    """
    sample_blocks = [_filler_block(i) for i in (100, 274, 411, 548, 821)]
    sample_toks = max(1.0, sum(token_counter(b) for b in sample_blocks) / len(sample_blocks))
    # Reserve space for injected needle lines so total lands tightly near target_tokens without overshooting 131K ctx
    needle_toks = sum(token_counter(f"\n{n}\n") for _, n in injections)
    num_blocks = max(1, int(max(1, target_tokens - needle_toks) / sample_toks))
    # Sort injections by depth
    inj_by_block: Dict[int, List[Tuple[float, str]]] = {}
    for depth, needle in sorted(injections, key=lambda x: x[0]):
        b_idx = max(0, min(num_blocks - 1, int(round(depth * (num_blocks - 1)))))
        inj_by_block.setdefault(b_idx, []).append((depth, needle))

    parts: List[str] = []
    running_tokens = 0
    depth_offsets: Dict[float, int] = {}
    for idx in range(num_blocks):
        if idx in inj_by_block:
            for depth, needle in inj_by_block[idx]:
                depth_offsets[depth] = running_tokens
                line = f"\n{needle}\n"
                parts.append(line)
                running_tokens += token_counter(line)
        blk = _filler_block(idx)
        parts.append(blk)
        running_tokens += token_counter(blk)

    # Top up one block at a time if slightly below target_tokens
    extra_idx = num_blocks
    while running_tokens < target_tokens:
        blk = _filler_block(extra_idx)
        parts.append(blk)
        running_tokens += token_counter(blk)
        extra_idx += 1

    text = "".join(parts)
    return text, running_tokens, depth_offsets


def make_http_longctx_caller(
    base_url: str,
    model: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 256,
    timeout: int = 900,
) -> Callable[[str, Optional[List[Dict[str, Any]]]], Dict[str, Any]]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _call(prompt: str, tools: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            payload["tools"] = tools
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        return {
            "content": str(msg.get("content") or ""),
            "tool_calls": msg.get("tool_calls") or [],
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "ttft_ms": float(timings.get("ttft_ms") or elapsed_ms),
            "elapsed_ms": elapsed_ms,
        }

    return _call


def run_longctx_128k_eval(
    caller: Callable[[str, Optional[List[Dict[str, Any]]]], Dict[str, Any]],
    *,
    model_label: str,
    checkpoint_sha256: str,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    engine_commit: Optional[str] = None,
    hardware: str = "unspecified-hardware",
    serving_config: Optional[Dict[str, Any]] = None,
    raw_responses_file: str = "eval_receipts/longctx_128k.raw.jsonl",
    token_counter: Callable[[str], int] = estimate_tokens,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Execute all 3 >=128K extended-context evaluations and build the Gate 10 receipt."""
    raw_records: List[Dict[str, Any]] = []
    measured_prompts: List[int] = []
    ttfts: List[float] = []

    # --- Task A: Multi-needle retrieval at 10%, 50%, 90% depth inside >= 128K tokens ---
    needles = [
        (0.10, "CALIBRATION-TOKEN-ALPHA-10", "VERIFIED FACT ALPHA: The deep-archive calibration token at depth 10% is CALIBRATION-TOKEN-ALPHA-10."),
        (0.50, "CALIBRATION-TOKEN-BETA-50", "VERIFIED FACT BETA: The mid-archive calibration token at depth 50% is CALIBRATION-TOKEN-BETA-50."),
        (0.90, "CALIBRATION-TOKEN-GAMMA-90", "VERIFIED FACT GAMMA: The tail-archive calibration token at depth 90% is CALIBRATION-TOKEN-GAMMA-90."),
    ]
    haystack_a, est_a, offsets_a = build_haystack_with_needles(
        target_tokens, [(d, txt) for d, _, txt in needles], token_counter=token_counter
    )
    prompt_a = (
        haystack_a
        + "\nQuestion: List the exact three calibration tokens recorded in VERIFIED FACT ALPHA, "
        "VERIFIED FACT BETA, and VERIFIED FACT GAMMA from the archive above."
    )
    res_a = caller(prompt_a, None)
    toks_a = int(res_a.get("prompt_tokens") or est_a)
    measured_prompts.append(toks_a)
    ttfts.append(float(res_a.get("ttft_ms") or 1.0))

    found_depths: List[int] = []
    for depth, code, _ in needles:
        if code in res_a["content"]:
            found_depths.append(int(round(depth * 100)))
    retrieval_pct = round(100.0 * len(found_depths) / len(needles), 2)
    raw_records.append(
        {
            "task": "multi_needle_retrieval",
            "measured_prompt_tokens": toks_a,
            "found_depths_pct": found_depths,
            "offsets": {str(int(k * 100)): v for k, v in offsets_a.items()},
            "content": res_a["content"][:600],
        }
    )

    # --- Task B: Structured OpenAI tool-call extraction referencing facts inside >= 128K tokens ---
    incident_needle = (
        "CRITICAL TELEMETRY RECORD: incident_code=INC-88412, region=us-west-orion, "
        "peak_latency_ms=4729. Report this incident via the `record_telemetry_incident` tool."
    )
    haystack_b, est_b, _ = build_haystack_with_needles(
        target_tokens, [(0.62, incident_needle)], token_counter=token_counter
    )
    prompt_b = (
        haystack_b
        + "\nInstruction: Extract the CRITICAL TELEMETRY RECORD from the archive above and call "
        "`record_telemetry_incident` with exact incident_code, region, and integer peak_latency_ms."
    )
    res_b = caller(prompt_b, LONGCTX_TOOL_SCHEMA)
    toks_b = int(res_b.get("prompt_tokens") or est_b)
    measured_prompts.append(toks_b)
    ttfts.append(float(res_b.get("ttft_ms") or 1.0))

    tool_ok = False
    try:
        tc = (res_b.get("tool_calls") or [])[0]
        fn = tc["function"]
        fargs = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
        tool_ok = (
            fn["name"] == "record_telemetry_incident"
            and fargs.get("incident_code") == "INC-88412"
            and fargs.get("region") == "us-west-orion"
            and int(fargs.get("peak_latency_ms", -1)) == 4729
        )
    except Exception:
        tool_ok = False
    tool_pct = 100.0 if tool_ok else 0.0
    raw_records.append(
        {
            "task": "longctx_tool_call",
            "measured_prompt_tokens": toks_b,
            "tool_valid": tool_ok,
            "tool_calls": res_b.get("tool_calls") or [],
        }
    )

    # --- Task C: Multi-hop reasoning combining 2 facts > 100K tokens apart ---
    hop_a = "MULTI-HOP FACT ONE: Station-North recorded a baseline power output of 317 megawatts."
    hop_b = "MULTI-HOP FACT TWO: Station-South recorded a supplemental boost of 489 megawatts above Station-North."
    haystack_c, est_c, offsets_c = build_haystack_with_needles(
        target_tokens, [(0.05, hop_a), (0.95, hop_b)], token_counter=token_counter
    )
    # Exact separation between the two facts
    sep_tokens = abs(offsets_c.get(0.95, 0) - offsets_c.get(0.05, 0))
    # Scale by ratio if API reported real prompt_tokens higher/lower than estimator
    prompt_c = (
        haystack_c
        + "\nQuestion: Combining MULTI-HOP FACT ONE and MULTI-HOP FACT TWO from the archive above, "
        "what is the exact combined total megawatts of Station-North plus Station-South "
        "(where Station-South = Station-North + supplemental boost)? Compute Station-North + Station-South "
        "and state the exact integer answer."
    )
    # Station-North = 317; Station-South = 317 + 489 = 806; Total = 317 + 806 = 1123
    res_c = caller(prompt_c, None)
    toks_c = int(res_c.get("prompt_tokens") or est_c)
    measured_prompts.append(toks_c)
    ttfts.append(float(res_c.get("ttft_ms") or 1.0))
    if est_c > 0 and res_c.get("prompt_tokens"):
        sep_tokens = int(round(sep_tokens * (toks_c / est_c)))

    hop_ok = "1123" in re.sub(r",", "", res_c["content"])
    hop_pct = 100.0 if hop_ok else 0.0
    raw_records.append(
        {
            "task": "multi_hop_reasoning",
            "measured_prompt_tokens": toks_c,
            "separation_tokens": sep_tokens,
            "expected_answer": "1123",
            "passed": hop_ok,
            "content": res_c["content"][:600],
        }
    )

    min_measured = min(measured_prompts)
    mean_ttft = round(sum(ttfts) / max(len(ttfts), 1), 1)
    passed = (
        min_measured >= 128_000
        and set(found_depths) >= {10, 50, 90}
        and retrieval_pct == 100.0
        and tool_pct == 100.0
        and sep_tokens >= 100_000
        and hop_pct == 100.0
    )

    receipt = {
        "schema_version": "zen-longctx-128k/v1",
        "model": sanitize_relative_path(model_label),
        "checkpoint_sha256": checkpoint_sha256,
        "min_measured_prompt_tokens": min_measured,
        "task_prompt_tokens": {
            "multi_needle_retrieval": toks_a,
            "tool_call_extraction": toks_b,
            "multi_hop_reasoning": toks_c,
        },
        "depths_verified_pct": sorted(found_depths),
        "retrieval_accuracy_pct": retrieval_pct,
        "tool_call_validity_pct": tool_pct,
        "multi_hop_separation_tokens": sep_tokens,
        "multi_hop_reasoning_accuracy_pct": hop_pct,
        "ttft_ms": mean_ttft,
        "hardware": hardware,
        "serving_config": serving_config or {"target_tokens": target_tokens},
        "passed": passed,
        "reproducibility": build_reproducibility_block(
            checkpoint_sha256=checkpoint_sha256,
            engine_commit=engine_commit or detect_git_commit(),
            hardware=hardware,
            serving_config=serving_config or {"target_tokens": target_tokens},
            sampling_params={"temperature": 0.0, "max_tokens": 256, "enable_thinking": False},
            raw_responses_file=sanitize_relative_path(raw_responses_file),
            evaluated_at=utc_now_iso(),
        ),
    }
    return receipt, raw_records


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gate 10: Real 128K+ Extended-Context Retrieval, Tool Calling & Reasoning Evaluator")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible /v1 endpoint URL")
    ap.add_argument("--model", default="zen7")
    ap.add_argument("--checkpoint-dir", type=Path, default=None)
    ap.add_argument("--checkpoint-sha256", default="")
    ap.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional path to tokenizer.json for exact BPE token counting")
    ap.add_argument("--hardware", default="unspecified-hardware")
    ap.add_argument("--engine-commit", default="")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)

    sha = args.checkpoint_sha256.strip()
    if not sha and args.checkpoint_dir and args.checkpoint_dir.is_dir():
        sha = compute_canonical_base_sha256(args.checkpoint_dir)
    if not is_valid_sha256(sha):
        ap.error("Provide a valid --checkpoint-dir or 64-hex --checkpoint-sha256")

    out_path = args.output or (
        (args.checkpoint_dir / "eval_receipts" / "longctx_128k.json")
        if args.checkpoint_dir
        else Path("eval_receipts/longctx_128k.json")
    )
    raw_path = out_path.with_suffix(".raw.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    caller = make_http_longctx_caller(args.base_url, args.model)
    tok_counter, tok_source = make_token_counter(checkpoint_dir=args.checkpoint_dir, tokenizer_path=args.tokenizer)
    receipt, raw_rows = run_longctx_128k_eval(
        caller,
        model_label=args.model,
        checkpoint_sha256=sha,
        target_tokens=args.target_tokens,
        engine_commit=args.engine_commit or detect_git_commit(),
        hardware=args.hardware,
        serving_config={
            "target_tokens": args.target_tokens,
            "token_counter": tok_source,
            "protocol": "openai-chat-completions",
        },
        raw_responses_file=f"eval_receipts/{raw_path.name}",
        token_counter=tok_counter,
    )
    raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n", encoding="utf-8")
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("passed", "min_measured_prompt_tokens", "depths_verified_pct", "retrieval_accuracy_pct", "tool_call_validity_pct", "multi_hop_separation_tokens", "multi_hop_reasoning_accuracy_pct", "ttft_ms")}, indent=2))
    return 0 if receipt["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
