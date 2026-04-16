"""Integration tests for monitor-first workflow.

Run with:
    uv run python -m pytest -m integration -v
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import requests

from src.models import check_backend_health, get_model, LLAMA_CPP_BASE


def _llamacpp_reachable() -> bool:
    try:
        r = requests.get(LLAMA_CPP_BASE.replace("/v1", "") + "/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


skip_no_llamacpp = pytest.mark.skipif(
    not _llamacpp_reachable(),
    reason="llama.cpp server not running at localhost:8080",
)


@pytest.mark.integration
@skip_no_llamacpp
def test_llamacpp_health():
    ok, msg = check_backend_health("llamacpp")
    assert ok, f"Unexpected health failure: {msg}"


@pytest.mark.integration
@skip_no_llamacpp
def test_llamacpp_qwen_generate():
    model = get_model("qwen", backend="llamacpp", max_tokens=64)
    result = model.generate([
        {"role": "user", "content": "Reply with exactly: pong"}
    ])
    has_text = bool((result.content or "").strip())
    has_tool_calls = bool(getattr(result, "tool_calls", None))
    has_output_tokens = bool(getattr(result, "token_usage", None) and result.token_usage.output_tokens > 0)
    assert has_text or has_tool_calls or has_output_tokens


@pytest.mark.integration
def test_monitor_cli_deterministic_launch(tmp_path):
    """Smoke test: monitor runs end-to-end without LLM and writes a report."""
    project_root = Path(__file__).resolve().parent.parent
    reports_dir = tmp_path / "reports"
    workload = project_root / "tests" / "workloads" / "flaky_tests.py"

    cmd = [
        sys.executable,
        "-m",
        "src.agent_core",
        "--llm-mode",
        "deterministic",
        "--reports-dir",
        str(reports_dir),
        "--ntfy-server",
        "http://127.0.0.1:9",  # immediate connection refusal -> fast failure path
        "--interval",
        "0.2",
        "--launch",
        sys.executable,
        str(workload),
    ]

    proc = subprocess.run(
        cmd,
        cwd=str(project_root),
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert proc.returncode == 0, proc.stderr

    reports = list(reports_dir.rglob("*.md"))
    assert reports, "Expected at least one report to be generated in deterministic mode"
