"""Minimal llama.cpp model handle for Alecto monitor.

The monitor uses direct HTTP text generation only. There is no agent framework,
tool calling, or cloud fallback in this module.
"""
from __future__ import annotations

import os
import time

import requests

DEFAULT_LLAMA_CPP_BASE = "http://localhost:8080/v1"
LLAMA_CPP_BASE = os.environ.get("LLAMA_CPP_BASE", DEFAULT_LLAMA_CPP_BASE)


def _normalize_llamacpp_base(base: str | None = None) -> str:
    """Return a llama.cpp server base URL without the trailing /v1."""
    value = (base or os.environ.get("LLAMA_CPP_BASE") or DEFAULT_LLAMA_CPP_BASE).rstrip("/")
    if value.endswith("/v1"):
        value = value[:-3]
    return value


class LlamaCppHandle:
    """Lightweight handle for llama.cpp server text generation."""

    def __init__(self, model_id: str = "default", llamacpp_base: str | None = None):
        self.model_id = model_id
        self.llamacpp_base = _normalize_llamacpp_base(llamacpp_base)

    def generate_text(self, system_prompt: str, user_message: str, **kwargs) -> str:
        """Single completion call via /v1/chat/completions."""
        body = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": kwargs.get("temperature", 0.2),
            "max_tokens": kwargs.get("max_tokens", 700),
            "stream": False,
        }
        data = _post_with_retry(f"{self.llamacpp_base}/v1/chat/completions", body)
        return (data["choices"][0]["message"]["content"] or "").strip()


def _post_with_retry(url: str, body: dict, timeout: int = 300) -> dict:
    """POST JSON with short connection retry."""
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.post(url, json=body, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.ConnectionError as exc:
            last_exc = exc
            if attempt == 2:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError("llama.cpp request failed") from last_exc


def get_model(backend: str | None = "llamacpp", **kwargs) -> LlamaCppHandle | None:
    """Create a model handle for text generation.

    Supported backends:
    - llamacpp: OpenAI-compatible llama.cpp server
    - none/deterministic: no model handle; caller should use deterministic fallback
    """
    backend_norm = (backend or "llamacpp").lower()
    if backend_norm in {"none", "deterministic", "off"}:
        return None

    if backend_norm != "llamacpp":
        raise ValueError(f"Unsupported backend '{backend}'. Use 'llamacpp' or 'none'.")

    base = kwargs.get("api_base") or os.environ.get("LLAMA_CPP_BASE") or DEFAULT_LLAMA_CPP_BASE
    base_stripped = _normalize_llamacpp_base(base)
    model_id = "default"
    try:
        r = requests.get(f"{base_stripped}/v1/models", timeout=2)
        if r.status_code == 200:
            models = r.json().get("data", [])
            if models:
                model_id = models[0].get("id", "default")
    except Exception:
        pass
    return LlamaCppHandle(model_id=model_id, llamacpp_base=base_stripped)


def check_backend_health(backend: str, model_id: str | None = None) -> tuple[bool, str]:
    """Ping the inference backend. Returns (ok, human-readable message)."""
    backend_norm = (backend or "llamacpp").lower()
    if backend_norm in {"none", "deterministic", "off"}:
        return False, "local LLM backend disabled"

    if backend_norm != "llamacpp":
        return False, f"Unknown backend '{backend}'"

    health_url = _normalize_llamacpp_base() + "/health"
    try:
        r = requests.get(health_url, timeout=3)
        if r.status_code == 200:
            return True, "llamacpp server is running"
        return False, f"llamacpp server returned HTTP {r.status_code}"
    except requests.exceptions.ConnectionError:
        return False, (
            "**llamacpp server is not running.**\n\n"
            "Start it first:\n```\nalecto server\n```\n"
            "Wait for `listening` to appear (first start has SYCL JIT compilation - 1-3 min)."
        )
    except Exception as exc:
        return False, f"llamacpp health check failed: {exc}"


