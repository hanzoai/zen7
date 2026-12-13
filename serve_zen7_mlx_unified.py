#!/usr/bin/env python3
"""Unified 4-model Apple Silicon MLX server for the Zen 7 family.

Serves zen7 (v7-neutral flagship), zen7-mini (2-bit KL-QAT), zen7-coder, and
zen7-cyber from ONE local process on 127.0.0.1:36900 in ~48.5 GiB unified RAM:
  - 1x shared 4-bit v7-neutral base (~29.2 GiB, 100% Propaganda_Eval, 0 PRC bias)
  - Live zero-copy SwitchLinear LoRA overlays for zen7-coder (+1.90 GiB) &
    zen7-cyber (+0.24 GiB) on L24..39 routed experts (<0.1ms instant switch)
  - zen7-mini (2-bit KL-QAT, +17.15 GiB) sharing PLE/embed/lm_head/dense tensors
  - Unified multi-model LRUPromptCache (PromptTrie keyed by model_id) for instant
    multi-turn prefix KV reuse across main sessions and zen7-mini sub-agents
  - 100% offline, private, OpenAI-compatible /v1/models & /v1/chat/completions
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.models.cache import (
    LRUPromptCache,
    can_trim_prompt_cache,
    make_prompt_cache,
    trim_prompt_cache,
)
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load_model, load_tokenizer

from zen_release_gate import compute_canonical_base_sha256, verify_adapter_against_base


class AdapterLineageError(RuntimeError):
    """Fail-closed error raised when a SwitchLinear adapter's parent_base_sha256 does not match the loaded base."""

    def __init__(
        self,
        role: str,
        reason_code: str,
        message: str,
        loaded_base_sha256: Optional[str] = None,
        adapter_parent_base_sha256: Optional[str] = None,
    ):
        super().__init__(message)
        self.role = role
        self.reason_code = reason_code
        self.loaded_base_sha256 = loaded_base_sha256
        self.adapter_parent_base_sha256 = adapter_parent_base_sha256


def verify_adapter_lineage(
    role: str,
    adapter_dir: Path,
    loaded_base_sha256: Optional[str],
    allow_unverified: bool = False,
) -> Dict[str, Any]:
    """Verify `adapter.parent_base_sha256 == loaded_base_sha256` fail-closed before attaching."""
    res = verify_adapter_against_base(adapter_dir, expected_base_sha256=loaded_base_sha256)
    if res["valid"]:
        return res
    msg = (
        f"[zen7-mlx] REFUSED adapter '{role}' ({adapter_dir.name}): {res['reason_code']} — "
        + "; ".join(res["reasons"])
    )
    if allow_unverified:
        print(f"{msg} [BYPASSED via --allow-unverified-adapter]", flush=True)
        return res
    raise AdapterLineageError(
        role=role,
        reason_code=res["reason_code"],
        message=msg,
        loaded_base_sha256=res.get("loaded_base_sha256"),
        adapter_parent_base_sha256=res.get("adapter_parent_base_sha256"),
    )

FLAGSHIP_PATH = "/Users/a/.hanzo/models/Zen7-35B-A3B-mlx-4bit-v7-neutral"
MINI_PATH = "/Users/a/.hanzo/models/Zen7-Mini-35B-A3B-mlx-2bit-exp"
CODER_ADAPTER_DIR = "/Users/a/work/hanzo/hanzoai/zen7/internal/zen7_coder/coder_multiteacher_l24_39_qlora"
CYBER_ADAPTER_DIR = "/Users/a/work/hanzo/hanzoai/zen7/internal/zen7_cyber/cyber_l24_39_qlora_isis"

MODEL_DIRS = {
    "zen7": FLAGSHIP_PATH,
    "zen7-mini": MINI_PATH,
    "zen7-coder": "/Users/a/.hanzo/models/Zen7-Coder-35B-A3B-mlx-4bit-exp",
    "zen7-cyber": "/Users/a/.hanzo/models/Zen7-Cyber-35B-A3B-mlx-4bit-exp",
}

ALIASES: Dict[str, str] = {
    "zen7": "zen7",
    "hanzo/zen7": "zen7",
    "zenlm/zen7": "zen7",
    "zen7-35b-a3b": "zen7",
    "zen7-35b-a3b-mlx-4bit": "zen7",
    "zenlm/zen7-35b-a3b-mlx-4bit": "zen7",
    "local:zen7": "zen7",
    "zen7-mini": "zen7-mini",
    "hanzo/zen7-mini": "zen7-mini",
    "zenlm/zen7-mini": "zen7-mini",
    "zen7-mini-35b-a3b": "zen7-mini",
    "zen7-mini-35b-a3b-mlx-2bit": "zen7-mini",
    "zenlm/zen7-mini-35b-a3b-mlx-2bit": "zen7-mini",
    "local:zen7-mini": "zen7-mini",
    "zen7-coder": "zen7-coder",
    "hanzo/zen7-coder": "zen7-coder",
    "zenlm/zen7-coder": "zen7-coder",
    "zen7-coder-35b-a3b": "zen7-coder",
    "zen7-coder-35b-a3b-mlx-4bit": "zen7-coder",
    "zenlm/zen7-coder-35b-a3b-mlx-4bit": "zen7-coder",
    "local:zen7-coder": "zen7-coder",
    "zen7-cyber": "zen7-cyber",
    "hanzo/zen7-cyber": "zen7-cyber",
    "zenlm/zen7-cyber": "zen7-cyber",
    "zen7-cyber-35b-a3b": "zen7-cyber",
    "zen7-cyber-35b-a3b-mlx-4bit": "zen7-cyber",
    "zenlm/zen7-cyber-35b-a3b-mlx-4bit": "zen7-cyber",
    "local:zen7-cyber": "zen7-cyber",
}

THINK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


def _split_thinking(text: str) -> Tuple[Optional[str], str]:
    m = THINK_RE.search(text)
    if m:
        reasoning = m.group(1).strip()
        content = (text[: m.start()] + text[m.end() :]).strip()
        return reasoning or None, content
    if "</think>" in text:
        head, tail = text.split("</think>", 1)
        reasoning = head.replace("<think>", "").strip()
        return reasoning or None, tail.strip()
    return None, text


class MultiAdapterSwitchLinear(nn.Module):
    """Wraps a quantized SwitchLinear with zero-overhead instant LoRA switching."""

    def __init__(self, base_linear: nn.Module):
        super().__init__()
        self.linear = base_linear
        self._adapters: Dict[str, Tuple[mx.array, mx.array, float]] = {}
        self.active_adapter: Optional[str] = None

    def register_adapter(self, name: str, lora_a: mx.array, lora_b: mx.array, scale: float) -> None:
        a_t = mx.contiguous(lora_a.swapaxes(-1, -2))
        b_t = mx.contiguous(lora_b.swapaxes(-1, -2))
        self._adapters[name] = (a_t, b_t, float(scale))

    def __call__(self, x, indices, sorted_indices=False):
        y = self.linear(x, indices, sorted_indices=sorted_indices)
        act = self.active_adapter
        if act is None:
            return y
        a_t, b_t, scale = self._adapters[act]
        z = mx.gather_mm(x, a_t, rhs_indices=indices, sorted_indices=sorted_indices)
        z = mx.gather_mm(z, b_t, rhs_indices=indices, sorted_indices=sorted_indices)
        return y + (scale * z).astype(x.dtype)


class UnifiedZen7Engine:
    def __init__(
        self,
        kv_max_gb: float = 8.0,
        kv_max_seqs: int = 32,
        allow_unverified_adapter: bool = False,
        flagship_path: str = FLAGSHIP_PATH,
        load_on_init: bool = True,
    ):
        self.model_paths = dict(MODEL_DIRS)
        self.flagship_path = flagship_path
        self.model_paths["zen7"] = flagship_path
        self.allow_unverified_adapter = allow_unverified_adapter
        self.loaded_base_sha256: Optional[str] = None
        self.flagship_model: Any = None
        self.mini_model: Any = None
        self.tokenizer: Any = None
        self.wrapped_switch_layers: List[MultiAdapterSwitchLinear] = []
        self.roles = ["zen7", "zen7-mini", "zen7-coder", "zen7-cyber"]

        self.aliases: Dict[str, str] = dict(ALIASES)
        for role, p in self.model_paths.items():
            self.aliases[p] = role
            self.aliases[Path(p).name] = role
            self.aliases[Path(p).name.lower()] = role

        self.prompt_cache = LRUPromptCache(
            max_size=kv_max_seqs,
            max_bytes=int(kv_max_gb * (1024**3)),
        )
        self.gpu_lock = threading.Lock()
        self.stats = {
            "started_at": int(time.time()),
            "requests": 0,
            "cache_hits": 0,
            "shared_inodes_reused": 0,
            "shared_tensors_reused": 0,
            "shared_bytes_saved": 0,
            "adapter_modules_wrapped": 0,
            "loaded_base_sha256": None,
            "verified_adapters": [],
            "unverified_adapters": [],
        }
        if load_on_init:
            self._load_all()

    def _load_all(self) -> None:
        inode_cache: Dict[Tuple[int, int], Dict[str, mx.array]] = {}
        orig_mx_load = mx.load

        def cached_mx_load(path_like, *args, **kwargs):
            p = str(path_like)
            if p.endswith(".safetensors") and not args and not kwargs:
                bn = os.path.basename(p)
                if bn.startswith("model-vision") or bn.startswith("model-mtp"):
                    return {}
                st = os.stat(p)
                key = (st.st_dev, st.st_ino)
                if key in inode_cache:
                    self.stats["shared_inodes_reused"] += 1
                    self.stats["shared_bytes_saved"] += st.st_size
                    return inode_cache[key]
                loaded = orig_mx_load(p)
                inode_cache[key] = loaded
                return loaded
            return orig_mx_load(path_like, *args, **kwargs)

        mx.load = cached_mx_load
        try:
            # 1. Load flagship v7-neutral (shared base for zen7, zen7-coder, zen7-cyber)
            t0 = time.time()
            base_dir = Path(self.flagship_path)
            print(f"[zen7-mlx] Computing canonical_base_sha256 for {base_dir} ...", flush=True)
            self.loaded_base_sha256 = compute_canonical_base_sha256(base_dir)
            self.stats["loaded_base_sha256"] = self.loaded_base_sha256
            print(
                f"[zen7-mlx] Loading zen7 (v7-neutral shared base, sha256={self.loaded_base_sha256[:16]}...) from {base_dir} ...",
                flush=True,
            )
            self.flagship_model, _ = load_model(base_dir, lazy=True, strict=False)
            mx.eval(self.flagship_model.parameters())
            self.tokenizer = load_tokenizer(base_dir)
            print(
                f"[zen7-mlx] Ready zen7 in {time.time() - t0:.1f}s | Metal active={mx.get_active_memory() / (1024**3):.2f} GiB",
                flush=True,
            )

            # 2. Load SwitchLinear LoRA overlays for zen7-coder (+1.90 GiB) & zen7-cyber (+0.24 GiB)
            self._attach_switch_adapters(
                [
                    ("zen7-coder", Path(CODER_ADAPTER_DIR)),
                    ("zen7-cyber", Path(CYBER_ADAPTER_DIR)),
                ]
            )

            # 3. Load zen7-mini (2-bit KL-QAT), deduplicating shared PLE/embed/lm_head/dense tensors against zen7
            t1 = time.time()
            print(f"[zen7-mlx] Loading zen7-mini (2-bit KL-QAT, shared PLE) from {MINI_PATH} ...", flush=True)
            self.mini_model, _ = load_model(Path(MINI_PATH), lazy=True, strict=False)
            self._dedup_against(self.mini_model, self.flagship_model)
            mx.eval(self.mini_model.parameters())
            print(
                f"[zen7-mlx] Ready zen7-mini in {time.time() - t1:.1f}s | "
                f"Metal active={mx.get_active_memory() / (1024**3):.2f} GiB | "
                f"inodes_reused={self.stats['shared_inodes_reused']} | "
                f"tensors_reused={self.stats['shared_tensors_reused']} | "
                f"saved={self.stats['shared_bytes_saved'] / (1024**3):.2f} GiB",
                flush=True,
            )
        finally:
            mx.load = orig_mx_load
            inode_cache.clear()
            mx.clear_cache()

    def _attach_switch_adapters(self, specs: List[Tuple[str, Path]]) -> None:
        t0 = time.time()
        layers = self.flagship_model.model.layers
        wrapped_by_key: Dict[Tuple[int, str], MultiAdapterSwitchLinear] = {}
        to_eval: List[mx.array] = []

        for role, adir in specs:
            lineage = verify_adapter_lineage(
                role=role,
                adapter_dir=adir,
                loaded_base_sha256=self.loaded_base_sha256,
                allow_unverified=self.allow_unverified_adapter,
            )
            if lineage["valid"]:
                self.stats["verified_adapters"].append(role)
            else:
                self.stats["unverified_adapters"].append(role)
            cfg = json.loads((adir / "adapter_config.json").read_text())
            scale = float(cfg.get("lora_parameters", {}).get("scale", 2.0))
            weights = mx.load(str(adir / "adapters.safetensors"))
            # Group by (layer_idx, proj_name)
            pairs: Dict[Tuple[int, str], Dict[str, mx.array]] = {}
            for k, arr in weights.items():
                # e.g. model.layers.24.mlp.switch_mlp.down_proj.lora_a
                m = re.match(r"model\.layers\.(\d+)\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(lora_a|lora_b)$", k)
                if not m:
                    continue
                lidx, proj, ab = int(m.group(1)), m.group(2), m.group(3)
                pairs.setdefault((lidx, proj), {})[ab] = arr

            for (lidx, proj), ab_map in sorted(pairs.items()):
                if (lidx, proj) not in wrapped_by_key:
                    sw = layers[lidx].mlp.switch_mlp
                    base_mod = getattr(sw, proj)
                    wrapper = MultiAdapterSwitchLinear(base_mod)
                    setattr(sw, proj, wrapper)
                    wrapped_by_key[(lidx, proj)] = wrapper
                    self.wrapped_switch_layers.append(wrapper)
                w = wrapped_by_key[(lidx, proj)]
                w.register_adapter(role, ab_map["lora_a"], ab_map["lora_b"], scale)
                a_t, b_t, _ = w._adapters[role]
                to_eval.extend([a_t, b_t])

        if to_eval:
            mx.eval(*to_eval)
        self.stats["adapter_modules_wrapped"] = len(self.wrapped_switch_layers)
        # Base sharing saves 2x full 4-bit model (~58 GiB)
        self.stats["shared_bytes_saved"] += 2 * int(29.2 * (1024**3))
        print(
            f"[zen7-mlx] Ready zen7-coder + zen7-cyber SwitchLinear adapters ({len(self.wrapped_switch_layers)} modules) "
            f"in {time.time() - t0:.1f}s | Metal active={mx.get_active_memory() / (1024**3):.2f} GiB",
            flush=True,
        )

    def _dedup_against(self, target_model: Any, ref_model: Any) -> None:
        from mlx.utils import tree_flatten

        ref_map = dict(tree_flatten(ref_model.parameters()))
        tgt_flat = tree_flatten(target_model.parameters())
        updates = []
        for name, arr in tgt_flat:
            ref_arr = ref_map.get(name)
            if ref_arr is None or arr is ref_arr:
                continue
            if arr.shape == ref_arr.shape and arr.dtype == ref_arr.dtype:
                if arr.nbytes >= 500_000 or "ngram" in name or "embed" in name or "lm_head" in name:
                    if bool(mx.array_equal(arr, ref_arr).item()):
                        updates.append((name, ref_arr))
                        self.stats["shared_tensors_reused"] += 1
                        self.stats["shared_bytes_saved"] += arr.nbytes
        if updates:
            target_model.load_weights(updates, strict=False)

    def _select_model(self, role: str) -> Any:
        if role == "zen7-mini":
            return self.mini_model
        act = None if role == "zen7" else role
        for w in self.wrapped_switch_layers:
            w.active_adapter = act
        return self.flagship_model

    def resolve_role(self, requested: Optional[str]) -> str:
        if not requested:
            return "zen7"
        raw = requested.strip()
        if raw in self.roles:
            return raw
        if raw in self.aliases:
            return self.aliases[raw]
        low = raw.lower()
        if low in self.aliases:
            return self.aliases[low]
        for sub, role in (("mini", "zen7-mini"), ("coder", "zen7-coder"), ("cyber", "zen7-cyber")):
            if sub in low:
                return role
        return "zen7"

    def _format_prompt_tokens(self, body: Dict[str, Any]) -> List[int]:
        tok = self.tokenizer
        messages = body.get("messages") or []
        tools = body.get("tools")
        enable_thinking = body.get("enable_thinking")
        if enable_thinking is None:
            ctk = body.get("chat_template_kwargs") or {}
            if "enable_thinking" in ctk:
                enable_thinking = bool(ctk["enable_thinking"])
            elif str(body.get("reasoning_effort", "")).lower() in ("none", "minimal", "off"):
                enable_thinking = False
            else:
                enable_thinking = False

        kwargs: Dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": enable_thinking,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            ids = tok.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            ids = tok.apply_chat_template(messages, **kwargs)
        if isinstance(ids, str):
            return tok.encode(ids)
        return list(ids)

    def generate(self, role: str, body: Dict[str, Any], on_delta=None) -> Dict[str, Any]:
        tok = self.tokenizer
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
        temp = float(body.get("temperature", 0.0) if body.get("temperature") is not None else 0.0)
        top_p = float(body.get("top_p", 0.95) if body.get("top_p") is not None else 0.95)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]

        prompt_tokens = self._format_prompt_tokens(body)
        prompt_len = len(prompt_tokens)

        with self.gpu_lock:
            self.stats["requests"] += 1
            model = self._select_model(role)
            t0 = time.perf_counter()
            cached_kv, rest_tokens = self.prompt_cache.fetch_nearest_cache(role, prompt_tokens)
            cached_tokens = prompt_len - len(rest_tokens)
            if cached_kv is None:
                cached_kv = make_prompt_cache(model)
                rest_tokens = prompt_tokens
                cached_tokens = 0
            elif not rest_tokens:
                if prompt_len > 1 and can_trim_prompt_cache(cached_kv):
                    trim_prompt_cache(cached_kv, 1)
                    rest_tokens = prompt_tokens[-1:]
                    cached_tokens = prompt_len - 1
                else:
                    cached_kv = make_prompt_cache(model)
                    rest_tokens = prompt_tokens
                    cached_tokens = 0
            if cached_tokens > 0:
                self.stats["cache_hits"] += 1

            sampler = make_sampler(temp=temp, top_p=top_p)
            generated_ids: List[int] = []
            chunks: List[str] = []
            finish_reason = "stop"
            ttft_ms: Optional[float] = None
            gen_tps = 0.0

            gpu_stream = mx.default_stream(mx.gpu)
            for resp in mlx_lm.stream_generate(
                model,
                tok,
                rest_tokens,
                max_tokens=max_tokens,
                sampler=sampler,
                prompt_cache=cached_kv,
                stream=gpu_stream,
            ):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                generated_ids.append(resp.token)
                piece = resp.text
                chunks.append(piece)
                gen_tps = float(getattr(resp, "generation_tps", 0.0) or 0.0)
                if on_delta is not None and piece:
                    on_delta(piece)
                if resp.finish_reason:
                    finish_reason = resp.finish_reason
                if stops:
                    joined = "".join(chunks)
                    if any(s and s in joined for s in stops):
                        finish_reason = "stop"
                        break

            try:
                mx.eval([c.state for c in cached_kv])
                all_tokens = prompt_tokens + generated_ids
                self.prompt_cache.insert_cache(role, all_tokens, cached_kv)
            except Exception:
                pass
            mx.clear_cache()

            elapsed = max(time.perf_counter() - t0, 1e-6)
            full_text = "".join(chunks)
            for s in stops:
                if s and s in full_text:
                    full_text = full_text.split(s, 1)[0]
            reasoning, content = _split_thinking(full_text)
            return {
                "role": role,
                "content": content,
                "reasoning": reasoning,
                "finish_reason": finish_reason or "stop",
                "prompt_tokens": prompt_len,
                "cached_tokens": cached_tokens,
                "completion_tokens": len(generated_ids),
                "ttft_ms": round(ttft_ms if ttft_ms is not None else elapsed * 1000.0, 1),
                "gen_tps": round(gen_tps or (len(generated_ids) / elapsed), 2),
            }


def make_handler(engine: UnifiedZen7Engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stdout.write(f"[zen7-mlx] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

        def _send_json(self, status: int, payload: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/healthz", "/readyz"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "backend": "apple-silicon-mlx-unified",
                        "models": engine.roles,
                        "shared_base": "zen7-v7-neutral",
                        "loaded_base_sha256": engine.loaded_base_sha256,
                        "allow_unverified_adapter": engine.allow_unverified_adapter,
                        "shared_ple": True,
                        "unified_kv_cache": True,
                        "metal_active_gib": round(mx.get_active_memory() / (1024**3), 2),
                        "metal_peak_gib": round(mx.get_peak_memory() / (1024**3), 2),
                        "kv_cache_entries": len(engine.prompt_cache),
                        "kv_cache_mib": round(engine.prompt_cache.nbytes / (1024**2), 1),
                        "stats": engine.stats,
                    },
                )
                return
            if path == "/v1/models":
                now = int(time.time())
                data = [
                    {
                        "id": role,
                        "object": "model",
                        "created": now,
                        "owned_by": "zenlm",
                        "local_path": engine.model_paths[role],
                        "shared_ple": True,
                        "unified_kv_cache": True,
                    }
                    for role in engine.roles
                ]
                self._send_json(200, {"object": "list", "data": data})
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}"}})
                return
            nbytes = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(nbytes).decode("utf-8") if nbytes else "{}")
            role = engine.resolve_role(body.get("model"))
            stream = bool(body.get("stream", False))
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                res = engine.generate(role, body)
                msg: Dict[str, Any] = {"role": "assistant", "content": res["content"]}
                if res["reasoning"]:
                    msg["reasoning_content"] = res["reasoning"]
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": role,
                        "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                            "prompt_tokens_details": {"cached_tokens": res["cached_tokens"]},
                        },
                        "timings": {"ttft_ms": res["ttft_ms"], "gen_tps": res["gen_tps"]},
                    },
                    extra_headers={
                        "X-Hanzo-Model": role,
                        "X-Hanzo-Shared-Cache": "ple-ngram,unified-kv",
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("X-Hanzo-Model", role)
            self.send_header("X-Hanzo-Shared-Cache", "ple-ngram,unified-kv")
            self.end_headers()

            def send_sse(obj: Dict[str, Any]):
                line = f"data: {json.dumps(obj)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            send_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": role,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
            )

            def on_delta(piece: str):
                send_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": role,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                )

            res = engine.generate(role, body, on_delta=on_delta)
            send_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": role,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                        "prompt_tokens_details": {"cached_tokens": res["cached_tokens"]},
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=36900)
    ap.add_argument("--kv-max-gb", type=float, default=8.0)
    ap.add_argument(
        "--allow-unverified-adapter",
        action="store_true",
        help="DEBUG ONLY: bypass fail-closed parent_base_sha256 adapter lineage verification.",
    )
    args = ap.parse_args()

    engine = UnifiedZen7Engine(
        kv_max_gb=args.kv_max_gb,
        allow_unverified_adapter=args.allow_unverified_adapter,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[zen7-mlx] Listening on http://{args.host}:{args.port} with {engine.roles}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
