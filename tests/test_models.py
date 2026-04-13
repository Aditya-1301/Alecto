"""Unit tests for model classes and utilities.

All tests use mocked HTTP — no live backend required.
"""
import json
import time
from unittest.mock import patch, MagicMock, PropertyMock

import pytest

from src.models import (
    _detect_family,
    get_model,
    OllamaModel,
    LlamaCppModel,
    QWEN_TOOL_PARAMS,
    LFM_TOOL_PARAMS,
    GEMMA4_TOOL_PARAMS,
    OLLAMA_MODELS,
    LLAMACPP_GGUF_NAMES,
    check_backend_health,
    try_restart_llamacpp_server,
)


# ─────────────────────────────────────────────────────────────────────────────
# _detect_family
# ─────────────────────────────────────────────────────────────────────────────

class TestDetectFamily:
    def test_numeric_size_is_qwen(self):
        assert _detect_family("2b") == "qwen3"

    def test_explicit_qwen_prefix_is_qwen(self):
        assert _detect_family("qwen-2b") == "qwen3"

    def test_lfm_id_is_lfm2(self):
        assert _detect_family("lfm-1.2b") == "lfm2"

    def test_lfm_gguf_filename_is_lfm2(self):
        assert _detect_family("LFM2.5-1.2B-Instruct-Q4_K_M.gguf") == "lfm2"

    def test_qwen_gguf_filename_is_qwen(self):
        assert _detect_family("Qwen3.5-2B-Q4_K_M.gguf") == "qwen3"

    def test_gemma_id_is_gemma4(self):
        assert _detect_family("gemma4-e2b") == "gemma4"

    def test_gemma_gguf_filename_is_gemma4(self):
        assert _detect_family("gemma-4-E2B-it-Q4_K_M.gguf") == "gemma4"


# ─────────────────────────────────────────────────────────────────────────────
# Param dicts
# ─────────────────────────────────────────────────────────────────────────────

class TestParamDicts:
    def test_max_tokens_is_1024_qwen(self):
        assert QWEN_TOOL_PARAMS["max_tokens"] == 1024

    def test_max_tokens_is_1024_lfm(self):
        assert LFM_TOOL_PARAMS["max_tokens"] == 1024

    def test_max_tokens_is_1024_gemma4(self):
        assert GEMMA4_TOOL_PARAMS["max_tokens"] == 1024

    def test_lfm_has_low_temperature(self):
        assert LFM_TOOL_PARAMS["temperature"] <= 0.2

    def test_qwen_has_presence_penalty(self):
        assert "presence_penalty" in QWEN_TOOL_PARAMS

    def test_lfm_has_repetition_penalty(self):
        assert "repetition_penalty" in LFM_TOOL_PARAMS


# ─────────────────────────────────────────────────────────────────────────────
# Model registry completeness
# ─────────────────────────────────────────────────────────────────────────────

class TestModelRegistries:
    def test_ollama_has_required_sizes(self):
        for key in ("2b", "lfm-1.2b", "gemma4-e2b"):
            assert key in OLLAMA_MODELS, f"OLLAMA_MODELS missing '{key}'"

    def test_gguf_has_required_sizes(self):
        for key in ("2b", "lfm-1.2b", "gemma4-e2b"):
            assert key in LLAMACPP_GGUF_NAMES, f"LLAMACPP_GGUF_NAMES missing '{key}'"

    def test_gguf_qwen_filename(self):
        assert LLAMACPP_GGUF_NAMES["2b"].endswith(".gguf")

    def test_gguf_lfm_filename(self):
        assert "LFM" in LLAMACPP_GGUF_NAMES["lfm-1.2b"]

    def test_gguf_gemma4_filename(self):
        assert "gemma" in LLAMACPP_GGUF_NAMES["gemma4-e2b"].lower()


# ─────────────────────────────────────────────────────────────────────────────
# get_model factory
# ─────────────────────────────────────────────────────────────────────────────

class TestGetModel:
    def test_ollama_qwen_2b(self):
        m = get_model("2b", backend="ollama")
        assert isinstance(m, OllamaModel)
        assert m.model_id == "qwen3.5:2b"

    def test_ollama_gemma4(self):
        m = get_model("gemma4-e2b", backend="ollama")
        assert isinstance(m, OllamaModel)
        assert m.model_id == "gemma4:e2b"

    def test_ollama_lfm(self):
        m = get_model("lfm-1.2b", backend="ollama")
        assert isinstance(m, OllamaModel)
        assert m.model_id == "lfm2.5-thinking:1.2b"

    def test_llamacpp_qwen_2b(self):
        m = get_model("2b", backend="llamacpp")
        assert isinstance(m, LlamaCppModel)
        assert m.model_id == "Qwen3.5-2B-Q4_K_M.gguf"
        assert m._family == "qwen3"

    def test_llamacpp_gemma4(self):
        import requests as req
        with patch("requests.get", side_effect=req.exceptions.ConnectionError("refused")):
            m = get_model("gemma4-e2b", backend="llamacpp")
        assert isinstance(m, LlamaCppModel)
        assert m.model_id == "gemma-4-E2B-it-Q4_K_M.gguf"
        assert m._family == "gemma4"

    def test_llamacpp_lfm(self):
        import requests as req
        # Simulate no server running so family falls back to model_id detection
        with patch("requests.get", side_effect=req.exceptions.ConnectionError("refused")):
            m = get_model("lfm-1.2b", backend="llamacpp")
        assert isinstance(m, LlamaCppModel)
        assert m.model_id == "LFM2.5-1.2B-Instruct-Q4_K_M.gguf"
        assert m._family == "lfm2"

    def test_default_is_2b(self):
        m = get_model(backend="ollama")
        assert "2b" in m.model_id.lower()


# ─────────────────────────────────────────────────────────────────────────────
# LlamaCppModel static helpers (no HTTP required)
# ─────────────────────────────────────────────────────────────────────────────

class TestLlamaCppParseXml:
    def test_basic_single_tool_call(self):
        raw = (
            "<think>\n\n</think>\n"
            "<tool_call>\n"
            "<function=web_search>\n"
            "<parameter=query>latest AI news</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        tool_calls, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is not None
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "web_search"
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["query"] == "latest AI news"
        assert remaining == ""

    def test_no_tool_call_returns_none(self):
        raw = "<think>\n\n</think>\nThis is a plain text answer."
        tool_calls, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is None
        assert remaining == "This is a plain text answer."

    def test_multi_parameter(self):
        raw = (
            "<tool_call>\n"
            "<function=sandbox_write>\n"
            "<parameter=filename>report.txt</parameter>\n"
            "<parameter=content>Hello World</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        tool_calls, _ = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is not None
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["filename"] == "report.txt"
        assert args["content"] == "Hello World"

    def test_think_block_stripped(self):
        raw = "<think>some deep thinking here</think>The actual answer."
        _, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert "think" not in remaining
        assert "The actual answer." in remaining

    def test_multi_tool_calls(self):
        raw = (
            "<tool_call><function=web_search><parameter=query>q1</parameter></function></tool_call>\n"
            "<tool_call><function=web_search><parameter=query>q2</parameter></function></tool_call>"
        )
        tool_calls, _ = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is not None
        assert len(tool_calls) == 2

    def test_tool_call_ids_are_unique(self):
        raw = (
            "<tool_call><function=web_search><parameter=query>a</parameter></function></tool_call>\n"
            "<tool_call><function=web_search><parameter=query>b</parameter></function></tool_call>"
        )
        tool_calls, _ = LlamaCppModel._parse_xml_tool_calls(raw)
        ids = [tc["id"] for tc in tool_calls]
        assert len(ids) == len(set(ids))

    # ── Fallback 1: bare <function=...> without <tool_call> wrapper ───────────

    def test_bare_function_tag_no_wrapper(self):
        """Model omits <tool_call> / </tool_call> but still uses <function=> tags."""
        raw = (
            "<function=web_search>\n"
            "<parameter=query>bird record</parameter>\n"
            "</function>"
        )
        tool_calls, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is not None
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "web_search"
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["query"] == "bird record"
        assert remaining == ""

    # ── Fallback 2: Action: {JSON} with stray </parameter></function> suffix ──

    def test_action_json_plain(self):
        """Model outputs smolagents-style Action: {JSON} for final_answer."""
        raw = (
            'Action:\n'
            '{\n'
            '  "name": "final_answer",\n'
            '  "arguments": {"answer": "The answer is 42."}\n'
            '}'
        )
        tool_calls, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is not None
        assert tool_calls[0]["function"]["name"] == "final_answer"
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["answer"] == "The answer is 42."

    def test_action_json_with_stray_xml_suffix(self):
        """The exact failure seen in production: Action:{JSON} followed by </parameter></function>."""
        raw = (
            'Action:\n'
            '{\n'
            '  "name": "final_answer",\n'
            '  "arguments": {"answer": "Fear and Hunger was made using RPGMaker by Miro Haverinen (orange online)."}\n'
            '}\n'
            '</parameter>\n'
            '</function>'
        )
        tool_calls, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is not None, "Should recover from stray XML closing tags"
        assert tool_calls[0]["function"]["name"] == "final_answer"
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert "RPGMaker" in args["answer"]
        assert remaining == ""

    def test_action_json_stray_tags_not_in_remaining(self):
        """Stray EOF XML tags must be stripped from remaining content too."""
        raw = "Some explanation text.\n</parameter>\n</function>"
        tool_calls, remaining = LlamaCppModel._parse_xml_tool_calls(raw)
        assert tool_calls is None
        assert "</parameter>" not in remaining
        assert "</function>" not in remaining
        assert "Some explanation text." in remaining


class TestLlamaCppFlattenContent:
    def test_plain_string_unchanged(self):
        msg = {"role": "user", "content": "hello"}
        result = LlamaCppModel._flatten_content(msg)
        assert result["content"] == "hello"

    def test_list_content_flattened(self):
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": "World"},
            ],
        }
        result = LlamaCppModel._flatten_content(msg)
        assert result["content"] == "Hello\nWorld"

    def test_none_content_unchanged(self):
        msg = {"role": "assistant", "content": None}
        result = LlamaCppModel._flatten_content(msg)
        assert result["content"] is None


# ─────────────────────────────────────────────────────────────────────────────
# OllamaModel.generate — mocked HTTP
# ─────────────────────────────────────────────────────────────────────────────

def _mock_ollama_response(content="Test response.", tool_calls=None) -> dict:
    return {
        "message": {
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
        },
        "prompt_eval_count": 10,
        "eval_count": 8,
        "eval_duration": 400_000_000,   # 400 ms in ns
        "prompt_eval_duration": 100_000_000,  # 100 ms in ns
        "total_duration": 500_000_000,
    }


class TestOllamaModelGenerate:
    def _get_model(self):
        return get_model("2b", backend="ollama")

    def _make_mock_resp(self, data: dict) -> MagicMock:
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = data
        return mock

    def test_plain_text_response(self):
        m = self._get_model()
        mock_resp = self._make_mock_resp(_mock_ollama_response("Hello, world!"))
        with patch("requests.post", return_value=mock_resp):
            result = m.generate([{"role": "user", "content": "say hello"}])
        assert result.content == "Hello, world!"
        # role may be a string or enum depending on smolagents version
        role = result.role
        role_str = role.value if hasattr(role, "value") else str(role)
        assert role_str == "assistant"

    def test_think_flag_is_false_in_body(self):
        m = self._get_model()
        mock_resp = self._make_mock_resp(_mock_ollama_response())
        with patch("requests.post", return_value=mock_resp) as mock_post:
            m.generate([{"role": "user", "content": "test"}])
        body = mock_post.call_args[1]["json"]
        assert body.get("think") is False

    def test_posts_to_api_chat(self):
        m = self._get_model()
        mock_resp = self._make_mock_resp(_mock_ollama_response())
        with patch("requests.post", return_value=mock_resp) as mock_post:
            m.generate([{"role": "user", "content": "test"}])
        url = mock_post.call_args[0][0]
        assert "/api/chat" in url

    def test_metrics_populated(self):
        m = self._get_model()
        mock_resp = self._make_mock_resp(_mock_ollama_response())
        with patch("requests.post", return_value=mock_resp):
            m.generate([{"role": "user", "content": "test"}])
        metrics = m.get_run_metrics()
        assert metrics["calls"] == 1
        assert metrics["prompt_tokens"] == 10
        assert metrics["completion_tokens"] == 8
        assert metrics["decode_tps"] > 0
        assert metrics["prefill_tps"] > 0

    def test_metrics_accumulate_across_calls(self):
        m = self._get_model()
        mock_resp = self._make_mock_resp(_mock_ollama_response())
        with patch("requests.post", return_value=mock_resp):
            m.generate([{"role": "user", "content": "call 1"}])
            m.generate([{"role": "user", "content": "call 2"}])
        metrics = m.get_run_metrics()
        assert metrics["calls"] == 2
        assert metrics["completion_tokens"] == 16  # 8 * 2

    def test_empty_model_metrics(self):
        m = self._get_model()
        assert m.get_run_metrics() == {}

    def test_ollama_tool_calls_converted_to_openai_format(self):
        m = self._get_model()
        ollama_tcs = [
            {"function": {"name": "web_search", "arguments": {"query": "test"}}},
        ]
        mock_resp = self._make_mock_resp(
            _mock_ollama_response(content="", tool_calls=ollama_tcs)
        )
        with patch("requests.post", return_value=mock_resp):
            result = m.generate([{"role": "user", "content": "search for test"}])
        assert result.tool_calls is not None
        assert len(result.tool_calls) > 0


# ─────────────────────────────────────────────────────────────────────────────
# LlamaCppModel.generate — mocked HTTP
# ─────────────────────────────────────────────────────────────────────────────

def _mock_llamacpp_response(content="Test.", tool_calls=None) -> dict:
    choice_msg: dict = {"role": "assistant", "content": content}
    if tool_calls:
        choice_msg["tool_calls"] = tool_calls
    return {
        "choices": [{"message": choice_msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 12},
    }


class TestLlamaCppModelGenerate:
    def _make_mock_resp(self, data: dict) -> MagicMock:
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = data
        return mock

    def test_qwen_family_does_not_send_tools_in_body(self):
        """Qwen3.5 XML path must NOT include tools in request body (grammar crash prevention)."""
        m = get_model("2b", backend="llamacpp")
        raw_xml = "<think>\n\n</think>\n<tool_call><function=web_search><parameter=query>test</parameter></function></tool_call>"
        mock_resp = self._make_mock_resp(_mock_llamacpp_response(content=raw_xml))
        with patch("requests.post", return_value=mock_resp) as mock_post:
            m.generate([{"role": "user", "content": "search"}])
        body = mock_post.call_args[1]["json"]
        assert "tools" not in body, "Qwen path must NOT send tools to avoid grammar crash"

    def test_server_family_overrides_client_model_id(self):
        """When server reports a Qwen model but user selected lfm-1.2b in TUI,
        the family must be qwen3 (not lfm2) to avoid the grammar crash."""
        import requests as req
        models_resp = MagicMock()
        models_resp.status_code = 200
        models_resp.json.return_value = {
            "data": [{"id": "Qwen3.5-2B-Q4_K_M.gguf"}]
        }
        with patch("requests.get", return_value=models_resp):
            m = get_model("lfm-1.2b", backend="llamacpp")
        assert m._family == "qwen3", "Server reported Qwen — must use Qwen XML path"

    def test_server_family_fallback_on_unreachable(self):
        """When the server is unreachable, fall back to family detection from model_id."""
        import requests as req
        with patch("requests.get", side_effect=req.exceptions.ConnectionError("refused")):
            m = get_model("lfm-1.2b", backend="llamacpp")
        assert m._family == "lfm2", "Should fall back to lfm2 from model_id"

    def test_qwen_xml_tool_calls_extracted(self):
        m = get_model("2b", backend="llamacpp")
        raw_xml = (
            "<think>\n\n</think>\n"
            "<tool_call>\n"
            "<function=web_search>\n"
            "<parameter=query>Intel Arc SYCL</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        mock_resp = self._make_mock_resp(_mock_llamacpp_response(content=raw_xml))
        with patch("requests.post", return_value=mock_resp):
            result = m.generate([{"role": "user", "content": "search"}])
        assert result.tool_calls is not None
        assert len(result.tool_calls) > 0

    def test_lfm_passes_tools_when_provided(self):
        """LFM2.5 native path should forward tools to the request body."""
        import requests as req
        # Isolate from a potentially running server so LFM family is used
        with patch("requests.get", side_effect=req.exceptions.ConnectionError("refused")):
            m = get_model("lfm-1.2b", backend="llamacpp")
        assert m._family == "lfm2"
        native_tcs = [
            {
                "id": "call_0", "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "test"}'},
            }
        ]
        mock_resp = self._make_mock_resp(
            _mock_llamacpp_response(content=None, tool_calls=native_tcs)
        )
        with patch("requests.post", return_value=mock_resp):
            result = m.generate([{"role": "user", "content": "search"}])
        # Native tool_calls in response are passed through
        assert result.tool_calls is not None

    def test_llamacpp_metrics_populated(self):
        m = get_model("2b", backend="llamacpp")
        mock_resp = self._make_mock_resp(_mock_llamacpp_response())
        with patch("requests.post", return_value=mock_resp):
            m.generate([{"role": "user", "content": "test"}])
        metrics = m.get_run_metrics()
        assert metrics["calls"] == 1
        assert metrics["prompt_tokens"] == 20
        assert metrics["completion_tokens"] == 12

    def test_llamacpp_retry_on_connection_error(self):
        """_post_with_retry should retry up to 2 times on ConnectionError."""
        import requests as req

        m = get_model("2b", backend="llamacpp")
        good_resp = self._make_mock_resp(_mock_llamacpp_response("ok"))
        call_count = 0

        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise req.exceptions.ConnectionError("refused")
            return good_resp

        with patch("requests.post", side_effect=side_effect):
            result = m.generate([{"role": "user", "content": "test"}])
        assert call_count == 2
        assert result.content == "ok"

    def test_llamacpp_raises_after_all_retries(self):
        """All retries exhausted → ConnectionError propagates."""
        import requests as req

        m = get_model("2b", backend="llamacpp")
        with patch("requests.post", side_effect=req.exceptions.ConnectionError("refused")):
            with pytest.raises(req.exceptions.ConnectionError):
                m.generate([{"role": "user", "content": "test"}])


# ─────────────────────────────────────────────────────────────────────────────
# check_backend_health
# ─────────────────────────────────────────────────────────────────────────────

class TestCheckBackendHealth:
    def _ok_get(self, data: dict) -> MagicMock:
        mock = MagicMock()
        mock.status_code = 200
        mock.json.return_value = data
        return mock

    def test_ollama_ok(self):
        mock_resp = self._ok_get({"models": [{"name": "qwen3.5:2b"}]})
        with patch("requests.get", return_value=mock_resp):
            ok, msg = check_backend_health("ollama")
        assert ok is True

    def test_ollama_model_present(self):
        mock_resp = self._ok_get({"models": [{"name": "qwen3.5:2b"}]})
        with patch("requests.get", return_value=mock_resp):
            ok, msg = check_backend_health("ollama", model_id="qwen3.5:2b")
        assert ok is True

    def test_ollama_model_missing(self):
        mock_resp = self._ok_get({"models": [{"name": "qwen3.5:0.8b"}]})
        with patch("requests.get", return_value=mock_resp):
            ok, msg = check_backend_health("ollama", model_id="qwen3.5:2b")
        assert ok is False
        assert "not installed" in msg.lower() or "ollama pull" in msg

    def test_ollama_down(self):
        import requests as req
        with patch("requests.get", side_effect=req.exceptions.ConnectionError):
            ok, msg = check_backend_health("ollama")
        assert ok is False

    def test_llamacpp_ok(self):
        mock_resp = self._ok_get({"status": "ok"})
        with patch("requests.get", return_value=mock_resp):
            ok, msg = check_backend_health("llamacpp")
        assert ok is True

    def test_llamacpp_down(self):
        import requests as req
        with patch("requests.get", side_effect=req.exceptions.ConnectionError):
            ok, msg = check_backend_health("llamacpp")
        assert ok is False
        assert "llamacpp" in msg.lower() or "not running" in msg.lower()


# ─────────────────────────────────────────────────────────────────────────────
# try_restart_llamacpp_server
# ─────────────────────────────────────────────────────────────────────────────

class TestTryRestartLlamacppServer:
    def test_returns_false_when_env_vars_absent(self, monkeypatch):
        """Without LLAMA_BIN / LLAMA_SERVER, restart reports env vars missing."""
        monkeypatch.delenv("LLAMA_BIN",     raising=False)
        monkeypatch.delenv("LLAMA_SERVER",  raising=False)
        monkeypatch.delenv("MODEL",         raising=False)
        ok, msg = try_restart_llamacpp_server()
        assert ok is False
        assert "not set" in msg.lower() or "cannot" in msg.lower()

    def test_returns_false_when_model_missing(self, monkeypatch, tmp_path):
        """Binary present but MODEL points to a non-existent file."""
        import sys
        if sys.platform == "win32":
            # Create a dummy exe so the binary check passes
            dummy_bin = tmp_path / "llama-server.exe"
            dummy_bin.write_text("fake")
            monkeypatch.setenv("LLAMA_BIN", str(tmp_path))
        else:
            dummy_bin = tmp_path / "llama-server"
            dummy_bin.write_text("fake")
            dummy_bin.chmod(0o755)
            monkeypatch.setenv("LLAMA_SERVER", str(dummy_bin))
        monkeypatch.setenv("MODEL", str(tmp_path / "nonexistent.gguf"))
        ok, msg = try_restart_llamacpp_server()
        assert ok is False
