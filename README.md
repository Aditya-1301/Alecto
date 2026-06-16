# Alecto

Local-first monitoring, RCA, and llama.cpp setup for long-running jobs.

Alecto watches a process, detects meaningful events, writes evidence-backed RCA reports, and optionally asks a local llama.cpp-compatible server to produce the final report text. If inference is disabled, down, or malformed, Alecto still writes a deterministic report.

## Product Shape

- Python distribution: `alecto-agent`
- Installed command: `alecto`
- Internal package: `alecto_agent`
- Local config: `.alecto.toml` (ignored by git; see `.alecto.example.toml`)
- Model discovery: current project only, under `./models/**/*.gguf`
- Runtime output: `reports/`, `logs/`, and `data/incidents.db`

Intel/SYCL is the locally validated GPU profile. NVIDIA/CUDA and AMD/ROCm are experimental detection/config profiles: Alecto can detect common tools and generate conservative llama.cpp launch args, but those paths are not validated on maintainer hardware yet.

## Architecture

This README is the quick-start surface. For the full design, module map, monitor/RCA flow, local llama.cpp integration, and output contracts, see [docs/architecture.md](docs/architecture.md).

## Setup

```powershell
uv sync
uv run alecto init
uv run alecto doctor
```

Put a GGUF model under `models/`, or edit your local `.alecto.toml`. The repo includes `.alecto.example.toml` for portable defaults; keep machine-specific model paths and `llama-server` paths in your local `.alecto.toml`.

```toml
[alecto]
model_path = "models/qwen.gguf"
llama_server = "llama-server"
gpu_profile = "auto"
base_url = "http://127.0.0.1:8080"
reports_dir = "reports"
logs_dir = "logs"
data_dir = "data"
```

## Commands

```powershell
# Create project-local config
uv run alecto init

# Inspect config, GPU profile, model discovery, and generated server command
uv run alecto doctor

# Print the llama.cpp command Alecto would run
uv run alecto server --dry-run

# Start llama-server in the foreground using the selected profile
uv run alecto server

# Force a profile when auto-detection is not what you want
uv run alecto server --dry-run --gpu-profile nvidia-cuda

# Monitor a command with deterministic fallback only
uv run alecto monitor --backend none --no-dashboard --launch python tests/workloads/clean_success.py

# Benchmark an already-running llama.cpp-compatible server
uv run alecto bench --profile intel-sycl --runs 3
```

## Monitor Options

Exactly one target is required:

```text
--launch <cmd...>    launch and monitor this command
--pid <N>            attach to process by PID
--name <substr>      attach to process by name substring
```

Useful monitor options:

```text
--interval N                    poll every N seconds (default: 10)
--log PATH                      watch log file for errors (repeatable)
--watch-dir PATH                watch directory storage (repeatable)
--keyword WORD                  alert on keyword in logs (repeatable)
--storage-threshold N           disk usage percent alert threshold (default: 90)
--max-duration N                expected max runtime in seconds
--expected-output PATH          required output file path (repeatable)
--allow-child-name NAME         allowed child process name (repeatable)
--allow-any-child               disable unexpected-child warnings
--backend llamacpp              use local llama.cpp server (default)
--backend none                  deterministic-only mode
--ntfy-topic TOPIC              ntfy topic name (default: alecto-monitor)
--ntfy-server URL               ntfy server base URL (default: https://ntfy.sh)
--reports-dir DIR               report output directory (default: reports)
--no-dashboard                  disable live TUI
```

For a remote llama.cpp server, set `LLAMA_CPP_BASE`, including `/v1` if desired:

```powershell
$env:LLAMA_CPP_BASE = "http://remote-host:8080/v1"
```

## Outputs

| Output | Path |
|---|---|
| Markdown RCA reports | `reports/<run_id>/rca_report.md` |
| Structured evidence | `reports/<run_id>/evidence.jsonl` |
| Audit JSONL | `logs/audit_trail.jsonl` |
| Incident memory | `data/incidents.db` |

## Testing

```powershell
uv run pytest tests/ -m "not integration" -q
uv run pytest tests/ -m integration -v
```
