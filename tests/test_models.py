"""Unit tests for the new minimal src.models (no smolagents)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from src.models import (
    LlamaCppHandle,
    GeminiModel,
    _resolve_gemini_model,
    get_model,
    check_backend_health,
    LLAMA_CPP_BASE,
    DEFAULT_GEMINI_MODEL,
)


# ── LlamaCppHandle ────────────────────────────────────────────────────────────

class TestLlamaCppHandle:
    def test_init_strips_v1(self):
        h = LlamaCppHandle(model_id="test", llamacpp_base="http://localhost:8080/v1")
        assert h.llamacpp_base == "http://localhost:8080"

    def test_generate_text_success(self):
        h = LlamaCppHandle(model_id="m")
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": "hello world"}}]
        }
        fake_resp.raise_for_status.return_value = None

        with patch("src.models.requests.post", return_value=fake_resp) as mock_post:
            result = h.generate_text("sys prompt", "user msg")

        assert result == "hello world"
        call_json = mock_post.call_args.kwargs.get("json") or mock_post.call_args[1].get("json")
        assert call_json["messages"][0]["role"] == "system"
        assert call_json["messages"][1]["role"] == "user"

    def test_generate_text_connection_error_retries(self):
        h = LlamaCppHandle(model_id="m")
        fake_resp = MagicMock()
        fake_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        fake_resp.raise_for_status.return_value = None

        with patch(
            "src.models.requests.post",
            side_effect=[requests.exceptions.ConnectionError("down"), fake_resp],
        ):
            with patch("src.models.time.sleep"):
                result = h.generate_text("sys", "msg")
        assert result == "ok"


# ── GeminiModel ───────────────────────────────────────────────────────────────

class TestGeminiModel:
    def test_init_requires_api_key(self, monkeypatch):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="API_KEY"):
            GeminiModel()

    def test_retry_delay_returns_none_for_non_transient(self):
        assert GeminiModel._retry_delay(RuntimeError("bad input"), 1) is None

    def test_retry_delay_returns_float_for_429(self):
        delay = GeminiModel._retry_delay(RuntimeError("HTTP 429 rate limited"), 1)
        assert isinstance(delay, float)

    def test_retry_delay_parses_retryDelay(self):
        exc = RuntimeError("429 RESOURCE_EXHAUSTED 'retryDelay': '30s'")
        delay = GeminiModel._retry_delay(exc, 1)
        assert delay == 30.0


# ── _resolve_gemini_model ─────────────────────────────────────────────────────

class TestResolveGeminiModel:
    def test_default_returns_flash_lite(self, monkeypatch):
        monkeypatch.delenv("XPUAGENTS_GEMINI_MODEL", raising=False)
        assert _resolve_gemini_model(None) == DEFAULT_GEMINI_MODEL

    def test_flash_alias(self, monkeypatch):
        monkeypatch.delenv("XPUAGENTS_GEMINI_MODEL", raising=False)
        assert _resolve_gemini_model("flash") == "gemini-2.5-flash"

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("XPUAGENTS_GEMINI_MODEL", "gemini-custom")
        assert _resolve_gemini_model(None) == "gemini-custom"


# ── get_model factory ─────────────────────────────────────────────────────────

class TestGetModel:
    def test_llamacpp_returns_handle(self):
        with patch("src.models.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {"data": [{"id": "qwen3"}]}
            mock_get.return_value = mock_resp

            m = get_model("llamacpp")
        assert isinstance(m, LlamaCppHandle)
        assert m.model_id == "qwen3"

    def test_gemini_returns_model(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        with patch("google.genai.Client"):
            m = get_model("gemini")
        assert isinstance(m, GeminiModel)

    def test_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="Unsupported backend"):
            get_model("ollama")


# ── check_backend_health ──────────────────────────────────────────────────────

class TestCheckBackendHealth:
    def test_llamacpp_healthy(self):
        with patch("src.models.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_get.return_value = mock_resp
            ok, msg = check_backend_health("llamacpp")
        assert ok is True

    def test_llamacpp_down(self):
        with patch(
            "src.models.requests.get",
            side_effect=requests.exceptions.ConnectionError("refused"),
        ):
            ok, msg = check_backend_health("llamacpp")
        assert ok is False

    def test_gemini_with_key(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "x")
        ok, _ = check_backend_health("gemini")
        assert ok is True

    def test_gemini_without_key(self, monkeypatch):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        ok, _ = check_backend_health("gemini")
        assert ok is False