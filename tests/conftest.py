"""Shared pytest fixtures and configuration for XPU_Agents tests."""
import os
import pathlib
import pytest


# ── Project root ───────────────────────────────────────────────────────────────
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: requires live Ollama or llama.cpp backend (skip with -m 'not integration')",
    )


# ── Helpers ────────────────────────────────────────────────────────────────────
def skip_if_no_backend(backend: str = "ollama") -> None:
    """Skip the current test if the specified backend is unreachable."""
    import requests

    if backend == "ollama":
        url = "http://localhost:11434/api/tags"
    else:
        url = "http://localhost:8080/health"

    try:
        r = requests.get(url, timeout=2)
        r.raise_for_status()
    except Exception:
        pytest.skip(f"{backend} backend not reachable at {url}")


# ── Fixtures ───────────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def project_root() -> pathlib.Path:
    return PROJECT_ROOT


@pytest.fixture()
def tmp_sandbox(tmp_path) -> pathlib.Path:
    """Isolated sandbox directory for SandboxTool tests (avoids polluting real sandbox/)."""
    return tmp_path / "sandbox"


@pytest.fixture(autouse=False)
def clean_real_sandbox():
    """Fixture that cleans up files written to the real sandbox/ during a test."""
    sandbox = PROJECT_ROOT / "sandbox"
    before = set(sandbox.rglob("*")) if sandbox.exists() else set()
    yield sandbox
    after = set(sandbox.rglob("*")) if sandbox.exists() else set()
    for p in after - before:
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass
