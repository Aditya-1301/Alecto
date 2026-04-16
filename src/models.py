"""Minimal model handles for XPU_Agents monitor.

Provides direct HTTP / SDK calls for text generation.
No agent framework, no tool calling, no multi-step loops.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

LLAMA_CPP_BASE = "http://localhost:8080/v1"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"


# ── llama.cpp direct HTTP ─────────────────────────────────────────────────────

class LlamaCppHandle:
    """Lightweight handle for llama.cpp server text generation."""

    def __init__(self, model_id: str = "default", llamacpp_base: str = LLAMA_CPP_BASE):
        self.model_id = model_id
        base = llamacpp_base.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        self.llamacpp_base = base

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


# ── Gemini SDK ────────────────────────────────────────────────────────────────

class GeminiModel:
    """Lightweight Gemini wrapper for text generation only."""

    def __init__(self, model_id: str = DEFAULT_GEMINI_MODEL):
        try:
            from google import genai
        except ImportError:
            raise ImportError(
                "google-genai required for Gemini. Install: pip install google-genai"
            )
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Set GOOGLE_API_KEY or GEMINI_API_KEY for Gemini backend")
        self.model_id = model_id
        self._client = genai.Client(api_key=api_key)

    @staticmethod
    def _retry_delay(exc: Exception, attempt: int) -> float | None:
        """Return retry delay in seconds for transient Gemini errors, else None."""
        import re

        text = str(exc)
        if not any(k in text for k in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
            return None
        m = re.search(r"'retryDelay':\s*'(?P<s>\d+)s'", text)
        if m:
            return float(m.group("s"))
        return min(20.0, float(2 ** attempt))

    def generate_text(self, system_prompt: str, user_message: str, **kwargs) -> str:
        """Single text generation call. Returns the generated text."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=kwargs.get("temperature", 0.2),
            max_output_tokens=kwargs.get("max_tokens", 700),
        )
        contents = [types.Content(role="user", parts=[types.Part(text=user_message)])]

        for attempt in range(3):
            try:
                response = self._client.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=config,
                )
                text = getattr(response, "text", None)
                if not text:
                    candidates = getattr(response, "candidates", None) or []
                    if candidates:
                        parts = getattr(
                            getattr(candidates[0], "content", None), "parts", []
                        ) or []
                        text = "\n".join(
                            getattr(p, "text", "") for p in parts
                        ).strip()
                if not text:
                    if attempt < 2:
                        time.sleep(min(6.0, 1.5 * (attempt + 1)))
                        continue
                    raise RuntimeError("Gemini returned no content")
                return text.strip()
            except Exception as exc:
                delay = self._retry_delay(exc, attempt + 1)
                if delay is None or attempt == 2:
                    raise
                time.sleep(delay)
        raise RuntimeError("Gemini generation failed after retries")


# ── Shared utilities ──────────────────────────────────────────────────────────

def _post_with_retry(url: str, body: dict, timeout: int = 300) -> dict:
    """POST JSON with connection retry."""
    for attempt in range(3):
        try:
            resp = requests.post(url, json=body, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.ConnectionError:
            if attempt == 2:
                raise
            time.sleep(1.0 * (attempt + 1))


def _resolve_gemini_model(model_size: str | None) -> str:
    """Resolve Gemini model aliases and environment override."""
    env_model = (os.environ.get("XPUAGENTS_GEMINI_MODEL") or "").strip()
    norm = (model_size or "").strip().lower()

    if not norm or norm in {"gemini", "flash-lite", "gemini-lite"}:
        return env_model or DEFAULT_GEMINI_MODEL
    if norm in {"flash", "gemini-flash"}:
        return "gemini-2.5-flash"
    if "gemini" in norm:
        return (model_size or "").strip()
    return env_model or DEFAULT_GEMINI_MODEL


def get_model(
    backend: str,
    gemini_model: str | None = None,
    **kwargs,
) -> LlamaCppHandle | GeminiModel:
    """Create a model handle for text generation.

    Returns LlamaCppHandle or GeminiModel.
    """
    if backend == "gemini":
        model_id = _resolve_gemini_model(gemini_model)
        return GeminiModel(model_id=model_id)

    if backend == "llamacpp":
        base = kwargs.get("api_base", LLAMA_CPP_BASE)
        base_stripped = base.rstrip("/")
        if base_stripped.endswith("/v1"):
            base_stripped = base_stripped[:-3]
        # Detect actual loaded model from server
        model_id = "default"
        try:
            r = requests.get(f"{base_stripped}/v1/models", timeout=2)
            if r.status_code == 200:
                models = r.json().get("data", [])
                if models:
                    model_id = models[0].get("id", "default")
        except Exception:
            pass
        return LlamaCppHandle(model_id=model_id, llamacpp_base=base)

    raise ValueError(f"Unsupported backend '{backend}'. Use 'llamacpp' or 'gemini'.")


# ── Backend health & restart ─────────────────────────────────────────────────

def check_backend_health(backend: str, model_id: str | None = None) -> tuple[bool, str]:
    """Ping the inference backend. Returns (ok, human-readable message)."""
    if backend == "llamacpp":
        health_url = LLAMA_CPP_BASE.replace("/v1", "") + "/health"
        try:
            r = requests.get(health_url, timeout=3)
            if r.status_code == 200:
                return True, "llamacpp server is running"
            return False, f"llamacpp server returned HTTP {r.status_code}"
        except requests.exceptions.ConnectionError:
            return False, (
                "**llamacpp server is not running.**\n\n"
                "Start it first:\n```\nxpu server\n```\n"
                "Wait for `listening` to appear (first start has SYCL JIT compilation \u2014 1\u20133 min)."
            )
        except Exception as e:
            return False, f"llamacpp health check failed: {e}"

    if backend == "gemini":
        if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
            return True, "Gemini API key is configured"
        return False, "Gemini API key not configured"

    return False, f"Unknown backend '{backend}'"


def try_restart_llamacpp_server() -> tuple[bool, str]:
    """Attempt to restart the llamacpp server using env vars set by xpu.bat / xpu.sh.

    Returns (success, message).  Blocks for up to ~3 minutes while polling.
    Only works when the TUI was launched via xpu.bat (Windows) or xpu.sh (Linux),
    because LLAMA_BIN / LLAMA_SERVER and MODEL must be present in the environment.
    """
    # ── Resolve binary ─────────────────────────────────────────────────────
    if sys.platform == "win32":
        llama_bin = os.environ.get("LLAMA_BIN", "")
        if not llama_bin:
            return False, "LLAMA_BIN env var not set — cannot auto-restart"
        exe = Path(llama_bin) / "llama-server.exe"
    else:
        llama_server_env = os.environ.get("LLAMA_SERVER", "")
        if not llama_server_env:
            return False, "LLAMA_SERVER env var not set — cannot auto-restart"
        exe = Path(llama_server_env)

    if not exe.exists():
        return False, f"llama-server binary not found at {exe}"

    # ── Resolve model ───────────────────────────────────────────────────────
    model = os.environ.get("MODEL", "")
    if not model or not Path(model).exists():
        return False, "MODEL env var not set or file not found"

    # ── Build command (mirrors xpu.bat / xpu.sh server args) ───────────────
    reasoning_env = os.environ.get("REASONING", "--reasoning-format none")
    reasoning_args = reasoning_env.split() if reasoning_env.strip() else []
    server_log = os.environ.get("SERVER_LOG", "")

    cmd = [
        str(exe), "-m", model,
        "-ngl", "99", "-c", "65536", "-np", "1",
        "--flash-attn", "on", "--no-warmup",
        "--no-cache-prompt", "--cache-reuse", "0",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--mmap", "-sm", "none", "-mg", "0",
        "--host", "0.0.0.0", "--port", "8080",
        "--jinja",
    ] + reasoning_args + ["--timeout", "120"]

    # ── Kill any stale server process ───────────────────────────────────────
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/IM", "llama-server.exe"],
            capture_output=True,
        )
    else:
        subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
    time.sleep(1)

    # ── Launch in background ────────────────────────────────────────────────
    try:
        extra: dict = {}
        log_handle = None
        if server_log:
            Path(server_log).parent.mkdir(parents=True, exist_ok=True)
            log_handle = open(server_log, "ab")  # noqa: SIM115 (intentional long-lived handle)
            extra = {"stdout": log_handle, "stderr": log_handle}
        else:
            extra = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}

        if sys.platform == "win32":
            subprocess.Popen(cmd, **extra, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            subprocess.Popen(cmd, **extra, start_new_session=True, close_fds=True)
    except Exception as exc:
        return False, f"Failed to start server process: {exc}"

    # ── Poll /health until ready ────────────────────────────────────────────
    health_url = LLAMA_CPP_BASE.replace("/v1", "") + "/health"
    for _ in range(90):  # up to 3 min (90 × 2 s)
        time.sleep(2)
        try:
            r = requests.get(health_url, timeout=3)
            if r.status_code == 200:
                return True, "Server restarted successfully."
        except Exception:
            pass

    return False, "Server did not become ready within 3 minutes."
