"""Shared pytest fixtures and configuration for XPU_Agents tests."""
import os
import pathlib
import pytest


# ── Project root ───────────────────────────────────────────────────────────────
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: requires live llama.cpp backend (skip with -m 'not integration')",
    )


# ── Helpers ────────────────────────────────────────────────────────────────────
def skip_if_no_backend(backend: str = "llamacpp") -> None:
    """Skip the current test if the specified backend is unreachable."""
    import requests

    if backend == "llamacpp":
        url = "http://localhost:8080/health"
    elif backend == "gemini":
        import os
        if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
            return
        pytest.skip("gemini backend requested but GOOGLE_API_KEY/GEMINI_API_KEY is not set")
        return
    else:
        pytest.skip(f"Unknown backend '{backend}'")
        return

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
