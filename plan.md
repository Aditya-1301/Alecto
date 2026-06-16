# Plan (Current): Alecto Productization

Keep Alecto local-first and Windows-first for the first packaged release.

## Implemented Surface

- Distribution name: `alecto-agent`
- Console command: `alecto`
- Internal package: `alecto_agent`
- Project-local config: `.alecto.toml`
- Product commands: `init`, `doctor`, `server`, `monitor`, `bench`
- Model discovery: `./models/**/*.gguf` only
- llama.cpp strategy: use an existing `llama-server` binary from PATH, config, or explicit CLI path

## GPU Profiles

- `intel-sycl`: locally validated profile with SYCL/Level Zero environment defaults
- `nvidia-cuda`: experimental detection/config profile via `nvidia-smi`
- `amd-rocm`: experimental detection/config profile via `rocm-smi` or `rocminfo`
- `cpu`: fallback profile when no GPU probe is found

NVIDIA and AMD support means generated configuration, not validated hardware support.

## Verification

```powershell
uv run pytest tests/ -m "not integration" -q
uv run python -m alecto_agent.cli doctor
uv run python -m alecto_agent.cli server --dry-run
```
