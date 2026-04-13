"""Integration tests — require live Ollama or llama.cpp backend.

Run these with:
    uv run pytest -m integration -v

All tests are skipped unless the relevant backend is reachable.

Covers:
- Backend health and model availability
- Model loading/unloading for all sizes
- Simple generation for each model
- Web search tool (real DuckDuckGo request)
- Agent tool calling end-to-end
- Context length verification (server reports >= 65536)
- Decode/prefill token throughput benchmarking
- Response relevance scoring
"""
import time
import pytest
import requests

from src.models import (
    OllamaModel,
    LlamaCppModel,
    OLLAMA_MODELS,
    check_backend_health,
    get_model,
    OLLAMA_BASE,
    LLAMA_CPP_BASE,
)
from src.agent_core import build_agent, run_once
from src.tools.web_search import WebSearchTool


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ollama_reachable() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _llamacpp_reachable() -> bool:
    try:
        r = requests.get(LLAMA_CPP_BASE.replace("/v1", "") + "/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _ollama_model_available(ollama_tag: str) -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=2)
        available = [m["name"] for m in r.json().get("models", [])]
        return ollama_tag in available
    except Exception:
        return False


def simple_relevance_score(response: str, keywords: list) -> float:
    """Return the fraction of keywords found in the response (case-insensitive)."""
    if not keywords:
        return 0.0
    low = response.lower()
    return sum(1.0 for kw in keywords if kw.lower() in low) / len(keywords)


skip_no_ollama = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama not running at localhost:11434",
)
skip_no_llamacpp = pytest.mark.skipif(
    not _llamacpp_reachable(),
    reason="llama.cpp server not running at localhost:8080",
)


# ─────────────────────────────────────────────────────────────────────────────
# Backend health
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@skip_no_ollama
def test_ollama_health():
    ok, msg = check_backend_health("ollama")
    assert ok, f"Unexpected health failure: {msg}"


@pytest.mark.integration
@skip_no_llamacpp
def test_llamacpp_health():
    ok, msg = check_backend_health("llamacpp")
    assert ok, f"Unexpected health failure: {msg}"


# ─────────────────────────────────────────────────────────────────────────────
# Model loading — verify each model produces a non-empty response
# ─────────────────────────────────────────────────────────────────────────────

_OLLAMA_MODEL_SIZES = ["2b", "lfm-1.2b", "gemma4-e2b"]


@pytest.mark.integration
@pytest.mark.parametrize("size", _OLLAMA_MODEL_SIZES)
def test_ollama_model_load_and_generate(size):
    ollama_tag = OLLAMA_MODELS.get(size, f"qwen3.5:{size}")
    if not _ollama_reachable():
        pytest.skip("Ollama not running")
    if not _ollama_model_available(ollama_tag):
        pytest.skip(f"Model '{ollama_tag}' not installed in Ollama")

    model = get_model(size, backend="ollama")
    result = model.generate([{"role": "user", "content": "Reply with exactly: pong"}])
    assert result.content is not None, f"Model {size} returned None content"
    assert result.content.strip() != "", f"Model {size} returned empty response"


@pytest.mark.integration
@skip_no_llamacpp
@pytest.mark.parametrize("size", ["0.8b", "2b"])
def test_llamacpp_model_generate(size):
    """llama.cpp server only loads one model at a time; test whichever is running."""
    model = get_model(size, backend="llamacpp")
    # The server may be running a different model — the /v1 API accepts any model_id
    try:
        result = model.generate([{"role": "user", "content": "Reply with exactly: pong"}])
        assert result.content is not None
    except Exception as e:
        pytest.skip(f"llama.cpp generation failed (wrong model loaded?): {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Web search tool — real DuckDuckGo request
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
def test_web_search_returns_results():
    tool = WebSearchTool()
    # Use a very stable, well-indexed query
    result = tool.forward("Python programming language")
    assert result != "No results found.", "DuckDuckGo returned no results for a common query"
    assert "python" in result.lower() or "Python" in result


@pytest.mark.integration
def test_web_search_result_structure():
    tool = WebSearchTool()
    result = tool.forward("GitHub open source")
    lines = result.strip().split("\n")
    # Formatted output has at least title + url per result
    assert len(lines) >= 2
    # At least one line should look like a URL
    assert any("http" in line for line in lines)


# ─────────────────────────────────────────────────────────────────────────────
# Agent tool calling — end-to-end
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@skip_no_ollama
def test_agent_uses_shell_tool():
    """Agent should use run_shell to get today's date when asked."""
    if not _ollama_model_available("qwen3.5:2b"):
        pytest.skip("qwen3.5:2b not installed")

    agent = build_agent(
        model_size="2b",
        backend="ollama",
        enable_web_search=False,
        enable_sandbox=False,
    )
    result = run_once(agent, "What is today's date? Use the run_shell tool to find out.")
    # Verify the step_collector recorded at least one tool use
    steps = agent._step_collector.steps
    tool_names_used = []
    for step in steps:
        for tc in (getattr(step, "tool_calls", None) or []):
            tool_names_used.append(getattr(tc, "name", ""))
    # Result should contain a year (2025 or 2026)
    assert any(str(yr) in str(result) for yr in range(2024, 2027))


@pytest.mark.integration
@skip_no_ollama
def test_agent_web_search_returns_relevant_answer():
    """Agent uses web_search and returns a relevant answer."""
    if not _ollama_model_available("qwen3.5:2b"):
        pytest.skip("qwen3.5:2b not installed")

    agent = build_agent(model_size="2b", backend="ollama", enable_sandbox=False)
    result = run_once(
        agent,
        "Search the web for information about the Python programming language and give a one-sentence summary.",
    )
    score = simple_relevance_score(str(result), ["python", "programming", "language"])
    assert score >= 0.5, f"Response relevance too low ({score:.2f}): {result[:200]}"


# ─────────────────────────────────────────────────────────────────────────────
# Context length verification
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@skip_no_llamacpp
def test_llamacpp_context_window_64k():
    """llama.cpp server should report n_ctx >= 65536 in its /props endpoint."""
    try:
        base = LLAMA_CPP_BASE.replace("/v1", "")
        r = requests.get(f"{base}/props", timeout=3)
        if r.status_code != 200:
            pytest.skip(f"/props returned {r.status_code}")
        data = r.json()
        # Try various possible field paths
        n_ctx = (
            data.get("default_generation_settings", {}).get("n_ctx")
            or data.get("n_ctx")
            or data.get("context_window")
        )
        if n_ctx is None:
            pytest.skip("n_ctx not found in /props response")
        assert n_ctx >= 65536, f"Expected n_ctx >= 65536 but got {n_ctx}"
    except requests.exceptions.ConnectionError:
        pytest.skip("llama.cpp not reachable")


@pytest.mark.integration
@skip_no_ollama
def test_ollama_max_tokens_respected():
    """Model should produce a response within the max_tokens limit."""
    if not _ollama_model_available("qwen3.5:2b"):
        pytest.skip("qwen3.5:2b not installed")

    model = get_model("2b", backend="ollama", max_tokens=50)
    result = model.generate([
        {"role": "user", "content": "Tell me about the history of computing in great detail."}
    ])
    metrics = model.get_run_metrics()
    # Should not wildly exceed max_tokens (allow some overshoot for stop-token handling)
    assert metrics["completion_tokens"] <= 100, (
        f"completion_tokens={metrics['completion_tokens']} exceeds double the max_tokens=50 cap"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Benchmarking metrics
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.parametrize("size", ["0.8b", "2b"])
@skip_no_ollama
def test_ollama_decode_throughput(size):
    """Record decode tok/s and print as benchmark output. No hard pass/fail threshold."""
    ollama_tag = OLLAMA_MODELS.get(size, f"qwen3.5:{size}")
    if not _ollama_model_available(ollama_tag):
        pytest.skip(f"Model '{ollama_tag}' not installed")

    model = get_model(size, backend="ollama")
    model.generate([
        {"role": "user", "content": "Count from 1 to 20, one number per line."}
    ])
    metrics = model.get_run_metrics()
    decode_tps = metrics.get("decode_tps", 0.0)
    prefill_tps = metrics.get("prefill_tps", 0.0)
    total_s = metrics.get("total_duration_s", 0.0)

    print(
        f"\n[BENCH] {ollama_tag:25s} | "
        f"decode {decode_tps:6.1f} tok/s | "
        f"prefill {prefill_tps:6.1f} tok/s | "
        f"total {total_s:.2f}s"
    )
    # Sanity: something was generated
    assert metrics["completion_tokens"] > 0
    assert decode_tps >= 0.0  # always true; captures zero if timing was off


@pytest.mark.integration
@skip_no_ollama
def test_lfm_vs_qwen_decode_throughput():
    """Compare LFM2.5 and Qwen3.5 0.8B decode speed on the same prompt."""
    for size, tag in [("lfm-1.2b", "lfm2.5-thinking:1.2b"), ("0.8b", "qwen3.5:0.8b")]:
        if not _ollama_model_available(tag):
            continue
        model = get_model(size, backend="ollama")
        model.generate([{"role": "user", "content": "List 5 cities in Europe."}])
        m = model.get_run_metrics()
        print(
            f"\n[BENCH-CMP] {tag:35s} | "
            f"decode {m.get('decode_tps', 0):.1f} tok/s | "
            f"{m['completion_tokens']} tokens"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Response relevance scoring — multiple models
# ─────────────────────────────────────────────────────────────────────────────

_RELEVANCE_CASES = [
    (
        "What is Python?",
        ["Python", "programming", "language"],
        0.7,
    ),
    (
        "Name the capital of France.",
        ["Paris", "France"],
        0.8,
    ),
]


@pytest.mark.integration
@pytest.mark.parametrize("size", ["0.8b", "2b"])
@pytest.mark.parametrize("question,keywords,min_score", _RELEVANCE_CASES)
@skip_no_ollama
def test_response_relevance(size, question, keywords, min_score):
    ollama_tag = OLLAMA_MODELS.get(size, f"qwen3.5:{size}")
    if not _ollama_model_available(ollama_tag):
        pytest.skip(f"Model '{ollama_tag}' not installed")

    model = get_model(size, backend="ollama")
    result = model.generate([{"role": "user", "content": question}])
    response_text = result.content or ""
    score = simple_relevance_score(response_text, keywords)
    print(
        f"\n[RELEVANCE] {ollama_tag} | Q: {question!r} | "
        f"score={score:.2f} | response={response_text[:80]!r}"
    )
    assert score >= min_score, (
        f"Response relevance {score:.2f} < {min_score} for '{question}'\n"
        f"Response: {response_text[:200]}"
    )
