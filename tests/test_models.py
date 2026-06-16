"""Unit tests for alecto_agent.models (LlamaCppHandle)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from alecto_agent.models import (
    DEFAULT_LLAMA_CPP_BASE,
    LLAMA_CPP_BASE,
    LlamaCppHandle,
    _normalize_llamacpp_base,
    check_backend_health,
    get_model,
)


class TestLlamaCppHandle:
    def test_init_strips_v1(self):
        handle = LlamaCppHandle(model_id="test", llamacpp_base="http://localhost:8080/v1")
        assert handle.llamacpp_base == "http://localhost:8080"

    def test_generate_text_success(self):
        handle = LlamaCppHandle(model_id="m")
        fake_resp = MagicMock()
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": "hello world"}}]
        }
        fake_resp.raise_for_status.return_value = None

        with patch("alecto_agent.models.requests.post", return_value=fake_resp) as mock_post:
            result = handle.generate_text("sys prompt", "user msg")

        assert result == "hello world"
        call_json = mock_post.call_args.kwargs.get("json") or mock_post.call_args[1].get("json")
        assert call_json["messages"][0]["role"] == "system"
        assert call_json["messages"][1]["role"] == "user"

    def test_generate_text_connection_error_retries(self):
        handle = LlamaCppHandle(model_id="m")
        fake_resp = MagicMock()
        fake_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        fake_resp.raise_for_status.return_value = None

        with patch(
            "alecto_agent.models.requests.post",
            side_effect=[requests.exceptions.ConnectionError("down"), fake_resp],
        ):
            with patch("alecto_agent.models.time.sleep"):
                result = handle.generate_text("sys", "msg")
        assert result == "ok"


class TestBaseUrl:
    def test_default_base_constant(self):
        assert LLAMA_CPP_BASE == DEFAULT_LLAMA_CPP_BASE

    def test_normalize_uses_env(self, monkeypatch):
        monkeypatch.setenv("LLAMA_CPP_BASE", "http://remote:9000/v1")
        assert _normalize_llamacpp_base() == "http://remote:9000"

    def test_normalize_strips_v1(self):
        assert _normalize_llamacpp_base("http://localhost:8080/v1") == "http://localhost:8080"


class TestGetModel:
    def test_llamacpp_returns_handle(self):
        with patch("alecto_agent.models.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {"data": [{"id": "qwen3"}]}
            mock_get.return_value = mock_resp

            model = get_model("llamacpp")
        assert isinstance(model, LlamaCppHandle)
        assert model.model_id == "qwen3"

    def test_none_returns_none(self):
        assert get_model("none") is None
        assert get_model("deterministic") is None

    def test_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="Unsupported backend"):
            get_model("gemini")


class TestCheckBackendHealth:
    def test_llamacpp_healthy(self):
        with patch("alecto_agent.models.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_get.return_value = mock_resp
            ok, _ = check_backend_health("llamacpp")
        assert ok is True

    def test_llamacpp_down(self):
        with patch(
            "alecto_agent.models.requests.get",
            side_effect=requests.exceptions.ConnectionError("refused"),
        ):
            ok, _ = check_backend_health("llamacpp")
        assert ok is False

    def test_none_disabled(self):
        ok, msg = check_backend_health("none")
        assert ok is False
        assert "disabled" in msg
