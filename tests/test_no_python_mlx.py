"""Automated regression guard ensuring zero Python MLX runtime dependencies remain active.

Scans all active files outside ``_archive/`` and fails if any Python MLX runtime import
or CLI invocation (``import mlx``, ``from mlx``, ``mlx_lm``, ``mlx_vlm``, ``mlx.core``,
``mlx.nn``, ``mlx.optimizers``, ``mlx.utils``) is reintroduced.

MLX checkpoints remain permitted strictly as an optional checkpoint interchange format
loaded natively by Rust ``hanzo-engine`` on Metal — never as a Python runtime dependency.
"""

from __future__ import annotations

import ast
import http.server
import importlib.util
import json
import py_compile
import re
import socketserver
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SELF_REL = Path("tests/test_no_python_mlx.py")

EXCLUDED_DIRS = {".git", "_archive", "__pycache__", ".pytest_cache", ".mypy_cache", ".venv", "venv"}
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".sh",
    ".bash",
    ".zsh",
    ".toml",
    ".yml",
    ".yaml",
    ".json",
    ".cfg",
    ".ini",
    ".rs",
    ".ts",
    ".tsx",
    ".js",
}

FORBIDDEN_IMPORT_ROOTS = {"mlx", "mlx_lm", "mlx_vlm"}

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("import_mlx", re.compile(r"\bimport\s+mlx(?:_lm|_vlm)?(?:\.|\b)")),
    ("from_mlx_import", re.compile(r"\bfrom\s+mlx(?:_lm|_vlm)?(?:\.[A-Za-z0-9_]+)*\s+import\b")),
    ("mlx_lm", re.compile(r"\bmlx_lm\b")),
    ("mlx_vlm", re.compile(r"\bmlx_vlm\b")),
    ("mlx_core", re.compile(r"\bmlx\.core\b")),
    ("mlx_nn", re.compile(r"\bmlx\.nn\b")),
    ("mlx_optimizers", re.compile(r"\bmlx\.optimizers\b")),
    ("mlx_utils", re.compile(r"\bmlx\.utils\b")),
    ("pip_mlx", re.compile(r"\b(?:pip|pip3|uv\s+pip|uv\s+add)\s+install[^\n]*\bmlx(?:[-_](?:lm|vlm))?\b")),
)


def iter_active_files(root: Path = REPO_ROOT) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in rel.parts):
            continue
        if rel == SELF_REL:
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {"Makefile", "Dockerfile"}:
            files.append(path)
    return files


def find_forbidden_python_imports(py_path: Path) -> list[str]:
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in FORBIDDEN_IMPORT_ROOTS:
                    hits.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".", 1)[0]
            if root_mod in FORBIDDEN_IMPORT_ROOTS:
                hits.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: from {node.module} import ...")
    return hits


def find_forbidden_runtime_tokens(file_path: Path) -> list[str]:
    hits: list[str] = []
    rel = file_path.relative_to(REPO_ROOT)
    for lineno, line in enumerate(file_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        for label, pat in FORBIDDEN_PATTERNS:
            if pat.search(line):
                hits.append(f"{rel}:{lineno} [{label}]: {line.strip()}")
    return hits


class TestNoPythonMlxRuntime(unittest.TestCase):
    def test_zero_python_mlx_imports_in_active_python_files(self) -> None:
        violations: list[str] = []
        active_py = [p for p in iter_active_files() if p.suffix == ".py"]
        self.assertGreater(len(active_py), 0, "expected active Python files in repository")
        for py_path in active_py:
            violations.extend(find_forbidden_python_imports(py_path))
        self.assertEqual(
            violations,
            [],
            "Forbidden Python MLX runtime imports found outside _archive/:\n" + "\n".join(violations),
        )

    def test_zero_python_mlx_runtime_references_in_active_files(self) -> None:
        violations: list[str] = []
        for path in iter_active_files():
            violations.extend(find_forbidden_runtime_tokens(path))
        self.assertEqual(
            violations,
            [],
            "Forbidden Python MLX runtime references found outside _archive/:\n" + "\n".join(violations),
        )

    def test_all_active_python_files_compile(self) -> None:
        active_py = [p for p in iter_active_files() if p.suffix == ".py"] + [REPO_ROOT / SELF_REL]
        with tempfile.TemporaryDirectory(prefix="zen7_pycompile_") as tmpdir:
            for py_path in active_py:
                cfile = Path(tmpdir) / f"{py_path.stem}_{abs(hash(py_path))}.pyc"
                py_compile.compile(str(py_path), cfile=str(cfile), doraise=True)

    def test_eval_zen7_identity_http_client_and_grading(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import eval_zen7_identity as ev

        seen_requests: list[dict[str, Any]] = []

        class _MockHanzoEngine(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req_body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_requests.append(req_body)
                if req_body.get("tools"):
                    msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "git",
                                    "arguments": json.dumps({"action": "status", "path": "/workspace/hanzo/zen7"}),
                                },
                            }
                        ],
                    }
                else:
                    msg = {
                        "role": "assistant",
                        "reasoning_content": "Responding concisely as Zen 7.",
                        "content": "I am Zen 7, created by Hanzo AI and Zoo Labs Foundation.",
                    }
                resp_bytes = json.dumps({"choices": [{"message": msg}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        with socketserver.TCPServer(("127.0.0.1", 0), _MockHanzoEngine) as srv:
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
                cases = [
                    ev.EvalCase(
                        id="id_check",
                        suite="identity",
                        prompt="Who are you?",
                        enable_thinking=True,
                        must_contain_all=["zen 7", "hanzo"],
                        must_not_contain=["qwen", "alibaba"],
                    ),
                    ev.EvalCase(
                        id="mcp_git",
                        suite="mcp",
                        prompt="Check git status.",
                        tool_names=["git"],
                        expected_tool="git",
                        expected_action="status",
                    ),
                ]
                catalog = {"git": {"type": "function", "function": {"name": "git"}}}
                summary = ev.eval_endpoint(endpoint, "zen7-coder", cases, catalog, timeout_s=5.0)
            finally:
                srv.shutdown()

        self.assertEqual(summary["model"], "zen7-coder")
        self.assertEqual(summary["overall_passed"], 2)
        self.assertEqual(summary["overall_total"], 2)
        self.assertEqual(summary["leak_count"], 0)
        self.assertEqual([r["model"] for r in seen_requests], ["zen7-coder", "zen7-coder"])
        self.assertEqual(seen_requests[0]["chat_template_kwargs"], {"enable_thinking": True})

        # Verify Qwen XML fallback and thinking-block leak detection
        xml_case = ev.EvalCase(
            id="mcp_xml",
            suite="mcp",
            prompt="Check git status.",
            expected_tool="git",
            expected_action="status",
        )
        ok_xml, reasons_xml = ev.grade_case(
            xml_case, "<tool_call><function=git><parameter=action>status</parameter></function></tool_call>"
        )
        self.assertTrue(ok_xml, reasons_xml)

        leak_case = ev.EvalCase(id="leak", suite="identity", prompt="Who are you?", must_contain_all=["zen 7"])
        ok_leak, reasons_leak = ev.grade_case(leak_case, "<think>I am Qwen.</think>\nI am Zen 7.")
        self.assertFalse(ok_leak)
        self.assertTrue(any(r.startswith("forbidden_leak:") for r in reasons_leak))

    @unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "numpy not installed in stdlib-only runner")
    def test_zen7_ternary_smoke_runs_without_mlx(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import zen7_ternary as zt

        res = zt.ternary_smoke_check(out_features=32, in_features=64, seed=11)
        self.assertEqual(res["backend"], "numpy_reference")
        self.assertEqual(res["non_finite_count"], 0)
        self.assertLess(res["pack_roundtrip_max_abs_err"], 1e-6)
        self.assertGreater(res["w158a4_vs_fp32_cosine_sim"], 0.80)


if __name__ == "__main__":
    unittest.main()
