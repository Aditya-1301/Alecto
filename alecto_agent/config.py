"""Project-local Alecto configuration."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


CONFIG_FILE = ".alecto.toml"


@dataclass(frozen=True)
class AlectoConfig:
    """Small local config file values used by CLI setup and server launch."""

    model_path: str | None = None
    llama_server: str = "llama-server"
    gpu_profile: str = "auto"
    base_url: str = "http://127.0.0.1:8080"
    reports_dir: str = "reports"
    logs_dir: str = "logs"
    data_dir: str = "data"


def config_path(cwd: str | Path = ".") -> Path:
    """Return the config file path for a project directory."""
    return Path(cwd) / CONFIG_FILE


def load_config(cwd: str | Path = ".") -> AlectoConfig:
    """Load .alecto.toml if present, otherwise return defaults."""
    path = config_path(cwd)
    if not path.exists():
        return AlectoConfig()

    data = tomllib.loads(path.read_text(encoding="utf-8"))
    raw = data.get("alecto", data)
    return AlectoConfig(
        model_path=raw.get("model_path") or None,
        llama_server=raw.get("llama_server") or "llama-server",
        gpu_profile=raw.get("gpu_profile") or "auto",
        base_url=raw.get("base_url") or "http://127.0.0.1:8080",
        reports_dir=raw.get("reports_dir") or "reports",
        logs_dir=raw.get("logs_dir") or "logs",
        data_dir=raw.get("data_dir") or "data",
    )


def render_default_config(config: AlectoConfig) -> str:
    """Render a minimal TOML config without external write dependencies."""
    model = config.model_path or ""
    return (
        "[alecto]\n"
        f'model_path = "{model}"\n'
        f'llama_server = "{config.llama_server}"\n'
        f'gpu_profile = "{config.gpu_profile}"\n'
        f'base_url = "{config.base_url}"\n'
        f'reports_dir = "{config.reports_dir}"\n'
        f'logs_dir = "{config.logs_dir}"\n'
        f'data_dir = "{config.data_dir}"\n'
    )


def write_default_config(
    cwd: str | Path = ".",
    *,
    config: AlectoConfig | None = None,
    force: bool = False,
) -> Path:
    """Create .alecto.toml for the current project."""
    path = config_path(cwd)
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists")
    path.write_text(render_default_config(config or AlectoConfig()), encoding="utf-8")
    return path
