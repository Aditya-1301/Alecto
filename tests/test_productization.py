from __future__ import annotations

from pathlib import Path

from alecto_agent.config import AlectoConfig, load_config, write_default_config
from alecto_agent.product import (
    build_server_command,
    detect_gpu_profile,
    discover_models,
    resolve_profile,
    select_model,
)


def test_init_config_round_trip(tmp_path):
    path = write_default_config(
        tmp_path,
        config=AlectoConfig(
            model_path="models/qwen.gguf",
            llama_server="D:/llama/llama-server.exe",
            gpu_profile="intel-sycl",
            base_url="http://127.0.0.1:9090",
        ),
    )

    assert path.name == ".alecto.toml"
    config = load_config(tmp_path)
    assert config.model_path == "models/qwen.gguf"
    assert config.llama_server == "D:/llama/llama-server.exe"
    assert config.gpu_profile == "intel-sycl"
    assert config.base_url == "http://127.0.0.1:9090"


def test_detect_gpu_profiles_by_shell_probe():
    assert detect_gpu_profile(tool_exists=lambda name: "nvidia-smi" if name == "nvidia-smi" else None).name == "nvidia-cuda"
    assert detect_gpu_profile(tool_exists=lambda name: "rocm-smi" if name == "rocm-smi" else None).name == "amd-rocm"
    assert detect_gpu_profile(tool_exists=lambda name: "sycl-ls" if name == "sycl-ls" else None).name == "intel-sycl"
    assert detect_gpu_profile(tool_exists=lambda name: None).name == "cpu"


def test_model_discovery_is_project_local_and_deterministic(tmp_path):
    first = tmp_path / "models" / "a" / "one.gguf"
    second = tmp_path / "models" / "b" / "two.gguf"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    second.write_text("two", encoding="utf-8")
    first.write_text("one", encoding="utf-8")

    assert discover_models(tmp_path) == [first, second]
    assert select_model(AlectoConfig(), tmp_path) == first


def test_configured_model_path_wins(tmp_path):
    configured = tmp_path / "custom" / "model.gguf"
    assert select_model(AlectoConfig(model_path="custom/model.gguf"), tmp_path) == configured


def test_server_command_generation_for_intel_profile(tmp_path):
    model = tmp_path / "models" / "m.gguf"
    model.parent.mkdir()
    model.write_text("model", encoding="utf-8")

    config = AlectoConfig(
        llama_server="llama-server.exe",
        base_url="http://127.0.0.1:9090",
    )
    profile = resolve_profile("intel-sycl")
    cmd, env = build_server_command(config=config, profile=profile, model_path=model)

    assert cmd[:3] == ["llama-server.exe", "-m", str(model)]
    assert "--port" in cmd
    assert "9090" in cmd
    assert "-ngl" in cmd
    assert "--reasoning-format" in cmd
    assert "--reasoning-budget" in cmd
    assert "--no-cache-prompt" in cmd
    assert env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:0"
    assert env["LLAMA_CPP_BASE"] == "http://127.0.0.1:9090"
