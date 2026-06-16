"""Alecto productization helpers for local setup and server launch."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from alecto_agent.config import AlectoConfig


@dataclass(frozen=True)
class GPUProfile:
    """Detected or selected llama.cpp hardware profile."""

    name: str
    vendor: str
    validated: bool
    detection: str
    server_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    @property
    def support_note(self) -> str:
        if self.name == "cpu":
            return "CPU fallback profile"
        if self.validated:
            return "validated local profile"
        return "experimental profile: detection/config only, not validated on maintainer hardware"


PROFILES = {
    "intel-sycl": GPUProfile(
        name="intel-sycl",
        vendor="Intel",
        validated=True,
        detection="sycl-ls",
        server_args=[
            "-ngl",
            "99",
            "--flash-attn",
            "on",
            "--no-warmup",
            "--no-cache-prompt",
            "--cache-reuse",
            "0",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--mmap",
            "-sm",
            "none",
            "-mg",
            "0",
            "--reasoning-format",
            "none",
            "--reasoning-budget",
            "0",
        ],
        env={
            "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
            "ZES_ENABLE_SYSMAN": "1",
            "UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS": "1",
            "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS": "1",
            "SYCL_CACHE_PERSISTENT": "1",
        },
    ),
    "nvidia-cuda": GPUProfile(
        name="nvidia-cuda",
        vendor="NVIDIA",
        validated=False,
        detection="nvidia-smi",
        server_args=["-ngl", "99", "--flash-attn", "on"],
    ),
    "amd-rocm": GPUProfile(
        name="amd-rocm",
        vendor="AMD",
        validated=False,
        detection="rocm-smi/rocminfo",
        server_args=["-ngl", "99", "--flash-attn", "on"],
    ),
    "cpu": GPUProfile(
        name="cpu",
        vendor="CPU",
        validated=True,
        detection="no GPU probe found",
        server_args=[],
    ),
}


def detect_gpu_profile(tool_exists=shutil.which) -> GPUProfile:
    """Detect a conservative default profile using shell-tool probes only."""
    if tool_exists("nvidia-smi"):
        return PROFILES["nvidia-cuda"]
    if tool_exists("rocm-smi") or tool_exists("rocminfo"):
        return PROFILES["amd-rocm"]
    if tool_exists("sycl-ls"):
        return PROFILES["intel-sycl"]
    return PROFILES["cpu"]


def resolve_profile(name: str | None, *, tool_exists=shutil.which) -> GPUProfile:
    """Resolve auto or explicit profile names."""
    requested = (name or "auto").lower()
    if requested == "auto":
        return detect_gpu_profile(tool_exists=tool_exists)
    if requested not in PROFILES:
        allowed = ", ".join(["auto", *sorted(PROFILES)])
        raise ValueError(f"Unknown GPU profile '{name}'. Use one of: {allowed}")
    return PROFILES[requested]


def discover_models(cwd: str | Path = ".") -> list[Path]:
    """Find project-local GGUF files under ./models."""
    root = Path(cwd) / "models"
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*.gguf") if path.is_file())


def select_model(config: AlectoConfig, cwd: str | Path = ".") -> Path | None:
    """Select the configured model or a deterministic project-local default."""
    if config.model_path:
        path = Path(config.model_path)
        if not path.is_absolute():
            path = Path(cwd) / path
        return path
    models = discover_models(cwd)
    return models[0] if models else None


def _host_port(base_url: str) -> tuple[str, str]:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = str(parsed.port or 8080)
    return host, port


def build_server_command(
    *,
    config: AlectoConfig,
    profile: GPUProfile,
    model_path: str | Path,
    llama_server: str | Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build a llama.cpp server command without launching it."""
    host, port = _host_port(config.base_url)
    cmd = [
        str(llama_server or config.llama_server),
        "-m",
        str(model_path),
        "-c",
        "65536",
        "-np",
        "1",
        "--host",
        host,
        "--port",
        port,
        "--jinja",
        "--timeout",
        "120",
        *profile.server_args,
    ]
    env = dict(os.environ)
    env.update(profile.env)
    env["LLAMA_CPP_BASE"] = config.base_url
    return cmd, env


def llama_server_available(path_or_command: str) -> bool:
    """Return whether the configured llama-server command can be found."""
    path = Path(path_or_command)
    if path.exists():
        return True
    return shutil.which(path_or_command) is not None
