"""Unit tests for src.models in monitor-focused mode."""

from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

import pytest
import requests
from smolagents.models import ChatMessage

from src.models import (
    _detect_family,
    _parse_tool_calls_with_fallback,
    _resolve_gemini_model,
    get_model,
    LlamaCppModel,
    GeminiModel,
    QWEN_TOOL_PARAMS,
    LLAMACPP_GGUF_NAMES,
    check_backend_health,
)


class TestDetectFamily:
    def test_qwen_defaults(self):
        assert _detect_family("qwen") == "qwen3"
        assert _detect_family("Qwen3.5-2B-Q4_K_M.gguf") == "qwen3"

    def test_other_families_still_detect(self):
        assert _detect_family("lfm-1.2b") == "lfm2"
        assert _detect_family("gemma4-e2b") == "gemma4"


class TestLocalModelConfig:
    def test_qwen_max_tokens(self):
        assert QWEN_TOOL_PARAMS["max_tokens"] == 1024

    def test_llamacpp_aliases_present(self):
        for k in ("qwen", "2b", "qwen-2b"):
            assert k in LLAMACPP_GGUF_NAMES
            assert LLAMACPP_GGUF_NAMES[k].endswith(".gguf")


class TestGetModel:
    def test_llamacpp_default(self):
        m = get_model(backend="llamacpp")
        assert isinstance(m, LlamaCppModel)
        assert m.model_id == "Qwen3.5-2B-Q4_K_M.gguf"

    def test_llamacpp_non_qwen_local_size_forced_to_qwen(self):
        m = get_model(model_size="lfm", backend="llamacpp")
        assert isinstance(m, LlamaCppModel)
        assert m.model_id == "Qwen3.5-2B-Q4_K_M.gguf"

    def test_ollama_is_rejected(self):
        with pytest.raises(ValueError, match="Ollama backend has been removed"):
            get_model(model_size="qwen", backend="ollama")

    def test_unknown_backend_rejected(self):
        with pytest.raises(ValueError, match="Unsupported backend"):
            get_model(model_size="qwen", backend="unknown")

    def test_gemini_returns_gemini_model(self, monkeypatch):
        pytest.importorskip("google.genai", reason="google-genai not installed")
        monkeypatch.setenv("GOOGLE_API_KEY", "x")
        m = get_model(model_size="gemini-2.5-flash-lite", backend="gemini")
        assert isinstance(m, GeminiModel)

    def test_gemini_aliases_resolve(self):
        assert _resolve_gemini_model("gemini") == "gemini-2.5-flash-lite"
        assert _resolve_gemini_model("flash") == "gemini-2.5-flash"


class TestParseToolCallsFallback:
    def test_empty_message_content_becomes_final_answer(self):
        msg = ChatMessage.from_dict({"role": "assistant", "content": None, "tool_calls": None})
        out = _parse_tool_calls_with_fallback(msg, "name", "arguments")
        assert out.tool_calls is not None
        assert out.tool_calls[0].function.name == "final_answer"
        assert out.tool_calls[0].function.arguments.get("answer")


class TestGeminiResponseExtraction:
    class _FakeFunctionCall:
        def __init__(self, name, args):
            self.name = name
            self.args = args

    class _FakeResponse:
        def __init__(self):
            self.candidates = []
            self.function_calls = [TestGeminiResponseExtraction._FakeFunctionCall("write_report", {"status": "SUCCESS"})]
            self.text = None

    def test_extract_uses_response_level_function_calls(self):
        txt, tool_calls = GeminiModel._extract_response_content_and_tools(self._FakeResponse())
        assert txt is None
        assert tool_calls is not None
        assert tool_calls[0]["function"]["name"] == "write_report"


class TestLlamaCppXmlParser:
    def test_parse_single_tool_call(self):
        raw = (
            "<tool_call>\n"
            "<function=write_report>\n"
            "<parameter=status>SUCCESS</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        tool_calls, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is not None
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "write_report"
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["status"] == "SUCCESS"
        assert remaining == ""

    def test_non_tool_text_passthrough(self):
        raw = "All done successfully."
        tool_calls, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is None
        assert "All done" in remaining

    def test_parse_incomplete_xml_parameters(self):
        raw = (
            "<tool_call>\n"
            "<function=write_report>\n"
            "<parameter=process_name>\npython tests/workloads/clean_success.py\n"
            "<parameter=status>\nSUCCESS\n"
            "<parameter=title>\nTraining Run Completed Successfully\n"
            "<parameter=body>\nSummary body here"
        )
        tool_calls, _ = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is not None
        assert tool_calls[0]["function"]["name"] == "write_report"
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["process_name"] == "python tests/workloads/clean_success.py"
        assert args["status"] == "SUCCESS"
        assert args["title"] == "Training Run Completed Successfully"


class TestBackendHealth:
    def test_llamacpp_healthy(self):
        with patch("src.models.requests.get") as mock_get:
            mock_get.return_value.status_code = 200
            ok, msg = check_backend_health("llamacpp")
        assert ok is True
        assert "running" in msg

    def test_llamacpp_connection_error(self):
        with patch("src.models.requests.get", side_effect=requests.exceptions.ConnectionError("down")):
            ok, msg = check_backend_health("llamacpp")
        assert ok is False
        assert "not running" in msg.lower()

    def test_gemini_health_key_present(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "x")
        ok, _ = check_backend_health("gemini")
        assert ok is True

    def test_gemini_health_key_missing(self, monkeypatch):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        ok, _ = check_backend_health("gemini")
        assert ok is False

    def test_ollama_health_reports_unsupported(self):
        ok, msg = check_backend_health("ollama")
        assert ok is False
        assert "not supported" in msg.lower()
