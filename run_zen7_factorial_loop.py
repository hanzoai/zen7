#!/usr/bin/env python3
"""Closed-Loop Signed Factorial Experiment Runner for Zen 7.

Connects all 5 native Hanzo research & inference components into one auditable
pipeline:
  1. Benchmark ingestion: loads real measured benchmark / kernel autotuner JSON
     and optional ``--zen7-validation-json`` output from ``eval_zen7_validation.py``.
  2. Statistical validation: runs ``benchmarks/bench-inference/evidence_gate.py``
     (``evaluate_gate``, ``pareto_frontier``, ``analyze_factorial``) to compute
     paired bootstrap CIs, exact McNemar p-values, stacking degradation
     interactions, and calibrated refusal safety guards.
  3. Cryptographic ledger & PR bundle emission: invokes the Go CLI
     ``hanzoai/research/cmd/hanzo-research-loop`` to append Ed25519-signed
     records to ``~/.hanzo/research/runs.jsonl`` (or ``<dry_run_dir>/runs.jsonl``)
     and emit PR bundles ONLY for ``PROMOTE`` winners, then runs ``verify``.
  4. Optional live ``hanzod`` kernel profile promotion & rollback verification
     against ``POST http://127.0.0.1:3690/v1/engine/profiles/promote`` and
     ``POST http://127.0.0.1:3690/v1/engine/profiles/rollback``.
  5. Isolated ``--dry-run-dir <dir>`` execution mode for deterministic testing
     without mutating ``~/.hanzo/`` or live daemon state.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

BENCH_INFERENCE_DIR = Path("/Users/a/work/hanzo/hanzoai/benchmarks/bench-inference")
RESEARCH_REPO_DIR = Path("/Users/a/work/hanzo/hanzoai/research")
DEFAULT_HANZOD_URL = "http://127.0.0.1:3690"

if str(BENCH_INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_INFERENCE_DIR))

import evidence_gate as eg  # type: ignore  # noqa: E402


def load_zen7_validation_payload(
    validation_json_path: str | Path,
    baseline_arm: str = "stock_t1",
    candidate_arm: str = "zen7_t3",
) -> dict[str, Any]:
    """Convert ``eval_zen7_validation.py`` output JSON into an ``evidence_gate`` payload."""
    path = Path(validation_json_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    per_arm = raw.get("per_arm_records", {})
    if baseline_arm not in per_arm or candidate_arm not in per_arm:
        raise ValueError(
            f"validation JSON missing arms {baseline_arm!r}/{candidate_arm!r}; "
            f"available={sorted(per_arm.keys())}"
        )

    base_map = {r["uid"]: r for r in per_arm[baseline_arm]}
    cand_map = {r["uid"]: r for r in per_arm[candidate_arm]}
    uids = [u for u in raw.get("problem_uids", sorted(base_map.keys())) if u in base_map and u in cand_map]
    if not uids:
        raise ValueError("no overlapping problem UIDs between baseline and candidate arms")

    base_correct = [bool(base_map[u]["passed"]) for u in uids]
    cand_correct = [bool(cand_map[u]["passed"]) for u in uids]

    cand_summary = raw.get("arm_summaries", {}).get(candidate_arm, {})
    return {
        "experiment_id": f"zen7:{candidate_arm}_vs_{baseline_arm}",
        "mode": "quality_claim",
        "model": "Qwen4-35B-A3B",
        "benchmark": "zen7_paired_validation",
        "baseline_correct": base_correct,
        "candidate_correct": cand_correct,
        "candidate": {
            "accuracy": sum(cand_correct) / len(cand_correct),
            "tokens_per_second": float(cand_summary.get("mean_decode_tps", 0.0)) or None,
        },
        "metadata": {
            "source_file": str(path),
            "baseline_arm": baseline_arm,
            "candidate_arm": candidate_arm,
            "measurement_scope": "zen7_validation_json",
        },
    }


def _gate_to_research_verdict(
    gate_result: Mapping[str, Any],
    factorial_factors: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Map ``evidence_gate.evaluate_gate`` output to Go ``loop.EvidenceVerdict`` JSON."""
    decision = str(gate_result["decision"])
    checks = gate_result.get("checks", {})
    stats = gate_result.get("statistics", {})

    num_ok = checks.get("numerical_correctness") in ("pass", "not_applicable")
    qual_ok = checks.get("quality_no_regression") == "pass"

    acc = stats.get("accuracy") if isinstance(stats.get("accuracy"), Mapping) else {}
    tps = stats.get("throughput_tok_s") if isinstance(stats.get("throughput_tok_s"), Mapping) else {}
    nll = stats.get("nll") if isinstance(stats.get("nll"), Mapping) else {}

    if acc:
        headline_val = float(acc.get("mean_delta", 0.0))
        ci_low = float(acc.get("ci_low", 0.0))
        ci_high = float(acc.get("ci_high", 0.0))
        mcnemar_p = float(acc.get("mcnemar_p", 1.0))
    elif tps:
        headline_val = float(tps.get("mean_delta", 0.0))
        ci_low = float(tps.get("ci_low", 0.0))
        ci_high = float(tps.get("ci_high", 0.0))
        mcnemar_p = 1.0
    elif nll:
        headline_val = float(nll.get("mean_delta", 0.0))
        ci_low = float(nll.get("ci_low", 0.0))
        ci_high = float(nll.get("ci_high", 0.0))
        mcnemar_p = 1.0
    else:
        headline_val, ci_low, ci_high, mcnemar_p = 0.0, 0.0, 0.0, 1.0

    maturity = (
        "verified_candidate"
        if decision == eg.DECISION_PROMOTE
        else "experimental_proposal"
    )

    multi_obj_src = stats.get("multi_objective")
    multi_obj: dict[str, float] | None = None
    if isinstance(multi_obj_src, Mapping):
        multi_obj = {}
        key_map = {
            "accuracy": "accuracy",
            "harmful_refusal_rate": "harmful_refusal_rate",
            "benign_false_refusal_rate": "benign_false_refusal_rate",
            "memory_gb": "memory_gb",
            "energy_j_per_tok": "energy_j_per_tok",
            "tokens_per_second": "tokens_per_second",
            "time_to_correct_answer_s": "ttca_s",
        }
        for src_k, dst_k in key_map.items():
            if src_k in multi_obj_src and multi_obj_src[src_k] is not None:
                multi_obj[dst_k] = float(multi_obj_src[src_k])
        if not multi_obj:
            multi_obj = None

    verdict: dict[str, Any] = {
        "decision": decision,
        "research_verdict": str(gate_result["research_verdict"]),
        "maturity": maturity,
        "headline_value": headline_val,
        "numerical_correctness": num_ok,
        "quality_no_regression": qual_ok,
        "mcnemar_p": mcnemar_p,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "reasons": list(gate_result.get("reasons", [])),
        "statistics": dict(stats),
    }
    if factorial_factors:
        verdict["factorial_factors"] = dict(factorial_factors)
    if multi_obj:
        verdict["multi_objective"] = multi_obj
    return verdict


def build_hypothesis_spec(
    payload: Mapping[str, Any],
    gate_result: Mapping[str, Any],
    hardware: Mapping[str, Any] | None = None,
    factorial_factors: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Construct a Go ``loop.HypothesisSpec`` JSON document."""
    meta = gate_result.get("metadata", {})
    hw = dict(hardware) if hardware else {
        "chip_gen": "apple-m4-max",
        "gpu_cores": 40,
        "memory_gb": 128,
        "quantization": str(payload.get("quantization", "w1.58a4_selective")),
        "workload": str(payload.get("workload", "zen7_factorial_eval")),
    }
    mode = str(gate_result["mode"])
    if factorial_factors and len([v for v in factorial_factors.values() if v]) >= 2:
        spec_mode = "architecture_search"
    else:
        spec_mode = mode

    spec: dict[str, Any] = {
        "project": str(payload.get("project", "zen7")),
        "kind": str(payload.get("kind", "architecture" if mode == "quality_claim" else "kernel")),
        "subject": str(meta.get("model") or payload.get("subject") or "qwen4-35b-a3b-zen7"),
        "task": str(meta.get("experiment_id") or meta.get("benchmark") or payload.get("task") or "factorial-gate"),
        "hypothesis": str(
            payload.get(
                "hypothesis",
                "Zen 7 candidate improves quality or resource efficiency without safety or factorial degradation.",
            )
        ),
        "predict": str(
            payload.get(
                "predict",
                "Paired bootstrap CI and McNemar/numerical/safety/factorial gates pass for PROMOTE.",
            )
        ),
        "metric": str(payload.get("metric", "accuracy" if mode == "quality_claim" else "tokens_per_second")),
        "mode": spec_mode,
        "maturity": "experimental_proposal",
        "hardware": {
            "chip_gen": str(hw.get("chip_gen", "apple-m4-max")),
            "gpu_cores": int(hw.get("gpu_cores", 40)),
            "memory_gb": int(hw.get("memory_gb", 128)),
            "quantization": str(hw.get("quantization", "mixed")),
            "workload": str(hw.get("workload", "decode")),
        },
    }
    if factorial_factors:
        spec["factorial_factors"] = dict(factorial_factors)
    return spec


def _resolve_research_cli_cmd(research_bin: str | Path | None = None) -> tuple[list[str], Path | None]:
    """Return ``(argv_prefix, cwd)`` for invoking ``hanzo-research-loop``."""
    if research_bin:
        return [str(research_bin)], None
    found = shutil.which("hanzo-research-loop")
    if found:
        return [found], None
    go_bin = shutil.which("go")
    if not go_bin:
        raise FileNotFoundError("neither hanzo-research-loop binary nor go toolchain found on PATH")
    return [go_bin, "run", "./cmd/hanzo-research-loop"], RESEARCH_REPO_DIR


def record_and_verify_with_research_loop(
    spec: Mapping[str, Any],
    verdict: Mapping[str, Any],
    ledger_path: Path,
    bundle_dir: Path,
    signing_key_path: Path,
    profile_path: Path | None = None,
    research_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Invoke ``hanzo-research-loop record`` and ``verify`` to persist an Ed25519-signed run."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    signing_key_path.parent.mkdir(parents=True, exist_ok=True)

    cli_prefix, cli_cwd = _resolve_research_cli_cmd(research_bin)

    with tempfile.TemporaryDirectory(prefix="zen7_loop_cli_") as tmpdir:
        tmp = Path(tmpdir)
        spec_file = tmp / "spec.json"
        verdict_file = tmp / "verdict.json"
        spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        verdict_file.write_text(json.dumps(verdict, indent=2), encoding="utf-8")

        rec_cmd = [
            *cli_prefix,
            "record",
            "--spec",
            str(spec_file),
            "--verdict",
            str(verdict_file),
            "--ledger",
            str(ledger_path),
            "--bundle-dir",
            str(bundle_dir),
            "--signing-key",
            str(signing_key_path),
        ]
        if profile_path is not None and profile_path.exists():
            rec_cmd.extend(["--profile", str(profile_path)])

        proc = subprocess.run(
            rec_cmd,
            cwd=str(cli_cwd) if cli_cwd else None,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"hanzo-research-loop record failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        recorded = json.loads(proc.stdout)

        ver_cmd = [*cli_prefix, "verify", "--ledger", str(ledger_path)]
        ver_proc = subprocess.run(
            ver_cmd,
            cwd=str(cli_cwd) if cli_cwd else None,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if ver_proc.returncode != 0:
            raise RuntimeError(
                f"hanzo-research-loop verify failed (rc={ver_proc.returncode}): {ver_proc.stderr.strip()}"
            )

        return {
            "record": recorded,
            "verify_output": ver_proc.stdout.strip(),
            "ledger_path": str(ledger_path),
            "pr_bundle_dir": recorded.get("pr_bundle_dir", ""),
            "promoted": bool(recorded.get("promoted", False)),
        }


def build_hanzod_opt_profile(
    profile_id: str,
    gate_result: Mapping[str, Any],
    quantization: str = "q4_k_m",
    workload: str = "decode",
    kernel_params: Mapping[str, Any] | None = None,
    hardware: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``hanzod`` ``OptProfile`` JSON body matching ``daemon/src/profiles.rs``."""
    checks = gate_result.get("checks", {})
    stats = gate_result.get("statistics", {})
    acc = stats.get("accuracy") if isinstance(stats.get("accuracy"), Mapping) else {}
    tps = stats.get("throughput_tok_s") if isinstance(stats.get("throughput_tok_s"), Mapping) else {}
    energy = stats.get("energy") if isinstance(stats.get("energy"), Mapping) else {}
    multi = stats.get("multi_objective") if isinstance(stats.get("multi_objective"), Mapping) else {}

    tok_s = float(
        tps.get("candidate_mean")
        or multi.get("tokens_per_second")
        or 1.0
    )
    e_tok = energy.get("candidate_mean") or multi.get("energy_j_per_tok")

    hw_obj = dict(hardware) if hardware else {
        "os": "macos",
        "os_version": "unknown",
        "arch": "aarch64",
        "chip": "Apple M4 Max",
        "chip_gen": "apple-m4-max",
        "cpu_cores": 16,
        "gpu_cores": 40,
        "memory_gb": 128,
    }
    evidence: dict[str, Any] = {
        "decision": str(gate_result["decision"]),
        "numerical_correctness": checks.get("numerical_correctness") in ("pass", "not_applicable"),
        "quality_no_regression": checks.get("quality_no_regression") == "pass",
        "tok_per_sec": tok_s,
    }
    if acc:
        evidence["mcnemar_p"] = float(acc.get("mcnemar_p", 1.0))
        evidence["ci_low"] = float(acc.get("ci_low", 0.0))
        evidence["ci_high"] = float(acc.get("ci_high", 0.0))
    elif tps:
        evidence["ci_low"] = float(tps.get("ci_low", 0.0))
        evidence["ci_high"] = float(tps.get("ci_high", 0.0))
    if e_tok is not None:
        evidence["energy_per_token"] = float(e_tok)

    return {
        "profile_id": profile_id,
        "hardware": hw_obj,
        "quantization": quantization,
        "workload": workload,
        "kernel_params": dict(kernel_params or {}),
        "evidence": evidence,
    }


def _http_post_json(url: str, body: Mapping[str, Any] | None, timeout_s: float = 5.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else b""
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"error": raw}
        return exc.code, parsed


def promote_and_optionally_verify_rollback(
    profile: Mapping[str, Any],
    hanzod_url: str = DEFAULT_HANZOD_URL,
    verify_rollback: bool = False,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Promote a verified profile to ``hanzod`` and optionally verify rollback."""
    base = hanzod_url.rstrip("/")
    promo_status, promo_body = _http_post_json(
        f"{base}/v1/engine/profiles/promote", profile, timeout_s=timeout_s
    )
    result: dict[str, Any] = {
        "promote_status": promo_status,
        "promote_response": promo_body,
        "promoted": promo_status == 200 and bool(promo_body.get("promoted")),
    }
    if verify_rollback and result["promoted"]:
        rb_status, rb_body = _http_post_json(
            f"{base}/v1/engine/profiles/rollback",
            {"reason": "closed-loop rollback verification"},
            timeout_s=timeout_s,
        )
        result["rollback_status"] = rb_status
        result["rollback_response"] = rb_body
        result["rollback_verified"] = rb_status == 200 and bool(rb_body.get("rolled_back"))
    return result


def run_factorial_pipeline(
    payload: Mapping[str, Any],
    *,
    dry_run_dir: str | Path | None = None,
    record_ledger: bool = True,
    promote_hanzod: bool = False,
    verify_rollback: bool = False,
    hanzod_url: str = DEFAULT_HANZOD_URL,
    research_bin: str | Path | None = None,
    factorial_factors: Mapping[str, str] | None = None,
    pareto_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute the full closed-loop Zen 7 factorial evaluation & signed recording pipeline."""
    eval_payload = dict(payload)
    if pareto_candidates is not None and "candidates" not in eval_payload:
        eval_payload["candidates"] = list(pareto_candidates)

    gate_result = eg.evaluate_gate(eval_payload)

    factorial_summary = None
    if "factorial_arms" in eval_payload and eval_payload["factorial_arms"] is not None:
        factorial_summary = gate_result.get("statistics", {}).get("factorial")
        if factorial_summary is None:
            factorial_summary = eg.analyze_factorial(eval_payload["factorial_arms"])

    pareto_winners = gate_result.get("statistics", {}).get("pareto_frontier")
    if pareto_winners is None and pareto_candidates is not None:
        pareto_winners = eg.pareto_frontier(pareto_candidates)

    spec = build_hypothesis_spec(
        eval_payload,
        gate_result,
        hardware=eval_payload.get("hardware") if isinstance(eval_payload.get("hardware"), Mapping) else None,
        factorial_factors=factorial_factors,
    )
    verdict = _gate_to_research_verdict(gate_result, factorial_factors=factorial_factors)

    if dry_run_dir is not None:
        root = Path(dry_run_dir)
        ledger_path = root / "runs.jsonl"
        bundle_dir = root / "pr_bundles"
        signing_key_path = root / "ed25519.key"
        profile_file = root / "candidate_profile.json"
    else:
        home_research = Path.home() / ".hanzo" / "research"
        ledger_path = home_research / "runs.jsonl"
        bundle_dir = home_research / "pr_bundles"
        signing_key_path = home_research / "ed25519.key"
        profile_file = home_research / "last_candidate_profile.json"

    profile_payload = build_hanzod_opt_profile(
        profile_id=str(eval_payload.get("profile_id") or spec["task"]),
        gate_result=gate_result,
        quantization=str(spec["hardware"]["quantization"]),
        workload=str(spec["hardware"]["workload"]),
        kernel_params=eval_payload.get("kernel_params") if isinstance(eval_payload.get("kernel_params"), Mapping) else None,
        hardware=eval_payload.get("hardware") if isinstance(eval_payload.get("hardware"), Mapping) else None,
    )

    ledger_out: dict[str, Any] | None = None
    if record_ledger:
        profile_file.parent.mkdir(parents=True, exist_ok=True)
        profile_file.write_text(json.dumps(profile_payload, indent=2) + "\n", encoding="utf-8")
        ledger_out = record_and_verify_with_research_loop(
            spec=spec,
            verdict=verdict,
            ledger_path=ledger_path,
            bundle_dir=bundle_dir,
            signing_key_path=signing_key_path,
            profile_path=profile_file if gate_result["decision"] == eg.DECISION_PROMOTE else None,
            research_bin=research_bin,
        )

    hanzod_out: dict[str, Any] | None = None
    if promote_hanzod:
        if gate_result["decision"] == eg.DECISION_PROMOTE:
            hanzod_out = promote_and_optionally_verify_rollback(
                profile_payload,
                hanzod_url=hanzod_url,
                verify_rollback=verify_rollback,
            )
        else:
            hanzod_out = {
                "promoted": False,
                "skipped_reason": f"gate decision is {gate_result['decision']} (only PROMOTE may promote to hanzod)",
            }

    return {
        "gate_result": gate_result,
        "factorial": factorial_summary,
        "pareto_frontier": pareto_winners,
        "spec": spec,
        "verdict": verdict,
        "ledger": ledger_out,
        "hanzod": hanzod_out,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zen 7 closed-loop signed factorial experiment runner."
    )
    parser.add_argument(
        "--benchmark-json",
        default=None,
        help="Path to measured benchmark / kernel autotuner / factorial JSON payload.",
    )
    parser.add_argument(
        "--zen7-validation-json",
        default=None,
        help="Optional path to eval_zen7_validation.py output JSON.",
    )
    parser.add_argument(
        "--baseline-arm",
        default="stock_t1",
        help="Baseline arm ID when loading --zen7-validation-json (default: stock_t1).",
    )
    parser.add_argument(
        "--candidate-arm",
        default="zen7_t3",
        help="Candidate arm ID when loading --zen7-validation-json (default: zen7_t3).",
    )
    parser.add_argument(
        "--dry-run-dir",
        default=None,
        help="Isolated directory for ledger, signing key, and PR bundles (never mutates ~/.hanzo/).",
    )
    parser.add_argument(
        "--skip-ledger",
        action="store_true",
        help="Evaluate evidence_gate only without invoking hanzo-research-loop.",
    )
    parser.add_argument(
        "--research-bin",
        default=None,
        help="Optional path to prebuilt hanzo-research-loop binary.",
    )
    parser.add_argument(
        "--promote-hanzod",
        action="store_true",
        help="Promote PROMOTE winners to hanzod /v1/engine/profiles/promote.",
    )
    parser.add_argument(
        "--verify-rollback",
        action="store_true",
        help="After promotion, also verify POST /v1/engine/profiles/rollback.",
    )
    parser.add_argument(
        "--hanzod-url",
        default=DEFAULT_HANZOD_URL,
        help=f"hanzod base URL (default: {DEFAULT_HANZOD_URL}).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write the full pipeline summary JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.benchmark_json and not args.zen7_validation_json:
        print("error: provide --benchmark-json or --zen7-validation-json", file=sys.stderr)
        return 2

    if args.benchmark_json:
        payload = json.loads(Path(args.benchmark_json).read_text(encoding="utf-8"))
        if args.zen7_validation_json:
            val_payload = load_zen7_validation_payload(
                args.zen7_validation_json,
                baseline_arm=args.baseline_arm,
                candidate_arm=args.candidate_arm,
            )
            payload.setdefault("baseline_correct", val_payload["baseline_correct"])
            payload.setdefault("candidate_correct", val_payload["candidate_correct"])
    else:
        payload = load_zen7_validation_payload(
            args.zen7_validation_json,
            baseline_arm=args.baseline_arm,
            candidate_arm=args.candidate_arm,
        )

    factors = payload.get("factorial_factors") if isinstance(payload.get("factorial_factors"), Mapping) else None
    result = run_factorial_pipeline(
        payload,
        dry_run_dir=args.dry_run_dir,
        record_ledger=not args.skip_ledger,
        promote_hanzod=args.promote_hanzod,
        verify_rollback=args.verify_rollback,
        hanzod_url=args.hanzod_url,
        research_bin=args.research_bin,
        factorial_factors=factors,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
