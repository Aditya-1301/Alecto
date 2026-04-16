# XPU_Agents

XPU_Agents is a local monitoring and observability CLI for long-running processes.

It is designed for one core workflow:

- Start or attach to a process
- Monitor runtime health (process state, logs, storage, network, subprocesses, duration)
- When important events happen, generate a report and send a push notification

No chat UI, no generic assistant mode.

## What It Does

- Process monitoring:
  - attach to existing PID or process name
  - launch and monitor a new command
- Event detection:
  - exits/crashes
  - log errors and test failures
  - disk pressure
  - unexpected subprocesses
  - network access
  - missing outputs / timeout
- Reporting and notifications:
  - primary: local llama.cpp analysis (Qwen)
  - fallback: Gemini (if API key exists)
  - final fallback: deterministic report + ntfy notification (no LLM required)

## CLI Modes

Exactly two monitor modes are supported:

- Launch mode: monitor a command you start now
- Attach mode: monitor an already-running process

### Launch mode

```powershell
uv run python -m src.agent_core --launch python tests/workloads/slow_success.py
```

### Attach mode by PID

```powershell
uv run python -m src.agent_core --pid 12345
```

### Attach mode by name

```powershell
uv run python -m src.agent_core --name train.py
```

Backward-compatible form also works:

```powershell
uv run python -m src.agent_core monitor --launch python script.py
```

## Core Options

```text
--interval N                    Poll every N seconds (default: 10)
--log PATH                      Watch log file (repeatable)
--watch-dir PATH                Watch directory storage (repeatable)
--keyword WORD                  Trigger on keyword in logs (repeatable)
--storage-threshold N           Disk usage alert threshold % (default: 90)
--max-duration N                Max expected runtime seconds
--expected-output PATH          Required output file (repeatable)
--allow-child-name NAME         Allowed child process name (repeatable)
--allow-any-child               Disable unexpected-child warnings
--ntfy-topic TOPIC              ntfy topic (default: xpu-monitor)
--ntfy-server URL               ntfy server URL (default: https://ntfy.sh)
--reports-dir DIR               Output reports directory (default: reports)
--llm-mode MODE                 local | gemini | local-then-gemini | deterministic
--gemini-model MODEL            Gemini model id (default: gemini-2.5-flash-lite)
--no-dashboard                  Disable live TUI dashboard
```

## LLM Strategy

`--llm-mode` controls escalation:

- `local`: local llama.cpp only
- `gemini`: Gemini only
- `local-then-gemini`: local first, Gemini fallback, then deterministic
- `deterministic`: never call LLM, always deterministic report/notification

Default is `local-then-gemini`.

## Windows Launcher

Use the launcher for easiest local operation:

```powershell
.\xpu.bat monitor --launch python tests/workloads/training_sim.py --interval 5
```

Other launcher commands:

```powershell
.\xpu.bat
.\xpu.bat server
.\xpu.bat server --think
```

## Linux / WSL Launcher

```bash
./xpu.sh monitor --launch python tests/workloads/training_sim.py --interval 5
```

## Dashboard

By default, monitor mode uses a live Rich dashboard showing:

- process status and runtime
- CPU/RSS/children/network/storage metrics
- event stream
- stdout/stderr deltas
- agent telemetry (report count, notification count, fallback count, restarts)

Disable with `--no-dashboard`.

## Demo Workloads

The repo includes sample scripts in `tests/workloads/` to validate behavior:

- `slow_success.py`
- `slow_failure.py`
- `oom_crash.py`
- `subprocess_spawner.py`
- `network_caller.py`
- `missing_output.py`
- `training_sim.py`

Example:

```powershell
uv run python -m src.agent_core --launch python tests/workloads/slow_failure.py --interval 2
```

Run all workload scripts sequentially:

```powershell
.\scripts\run_all_workloads.ps1
```

Default runner behavior:

- LLM strategy: `local-then-gemini` (local llama.cpp first, then Gemini if key exists, then deterministic fallback)
- Dashboard: enabled
- Notifications: `https://ntfy.sh/xpu-monitor`
- Preflight checks: local backend health, Gemini package presence, Gemini key presence

Useful overrides:

```powershell
# deterministic-only smoke runs
.\scripts\run_all_workloads.ps1 -LlmMode deterministic -NoDashboard

# custom topic/server and faster polling
.\scripts\run_all_workloads.ps1 -NtfyTopic my-topic -NtfyServer https://ntfy.sh -Interval 0.5

# allow run to continue even when local llama.cpp is down
.\scripts\run_all_workloads.ps1 -LlmMode local-then-gemini -AllowNoLocal

# install Gemini optional deps, scale workloads longer, and add pacing between runs
.\scripts\run_all_workloads.ps1 -AutoInstallGemini -WorkloadScale 2 -InterWorkloadDelaySec 5

# run with Gemini 2.5 Flash (higher quality) instead of Flash-Lite
.\scripts\run_all_workloads.ps1 -LlmMode gemini -GeminiModel gemini-2.5-flash -AutoInstallGemini
```

## Demo Workflow

For a clean live demo on one machine:

1. Start local backend in a separate terminal:

```powershell
.\xpu.bat server
```

1. Verify fallback setup (optional but recommended):

- set `GOOGLE_API_KEY` or `GEMINI_API_KEY` if you want cloud fallback
- run runner preflight with defaults (it now prints local and Gemini readiness before workloads)

1. Choose the right view mode:

- Single long workload + dashboard (best to show live TUI):

```powershell
uv run python -m src.agent_core --llm-mode local-then-gemini --interval 1 --launch python tests/workloads/training_sim.py
```

- Batch workload validation (better without flicker):

```powershell
.\scripts\run_all_workloads.ps1 -NoDashboard -InterWorkloadDelaySec 3
```

1. To make demo workloads visibly longer, use:

```powershell
.\scripts\run_all_workloads.ps1 -WorkloadScale 2
```

This sets `XPU_WORKLOAD_SCALE` for core workloads (`slow_success`, `slow_failure`, `training_sim`, `sort_large`, `train_xgboost`, `long_logger`).

## SSH / Remote Workflow

Yes, this works for SSH-attached jobs.

- Start your ML script in SSH session on the same host.
- Run monitor in another terminal and attach by PID:

```powershell
uv run python -m src.agent_core --pid <PID> --llm-mode local-then-gemini --log path/to/train.log --interval 2
```

- Or attach by process name:

```powershell
uv run python -m src.agent_core --name python --llm-mode local-then-gemini --interval 2
```

Notes:

- Local LLM does not need direct file-system access to your logs; the monitor reads logs/metrics and passes observations to the model.
- If llama.cpp server is on a different machine, expose it and point `LLAMA_CPP_BASE` to that endpoint.
- If you only want cloud inference in remote scenarios, use `--llm-mode gemini`.

## Setup

```powershell
git clone <repo-url> d:\XPU_Agents
cd d:\XPU_Agents
uv sync
```

If using Gemini fallback, set one key:

- `GOOGLE_API_KEY` or `GEMINI_API_KEY`

If using local llama.cpp, ensure server is available at `http://localhost:8080`.

## Reports and Logs

- Reports: `reports/<process_name>/...md`
- Audit records: `logs/agent_trace_*.jsonl`
- Launcher server log: `logs/server-win.log` or `logs/server-linux.log`

## Testing

Run unit tests:

```powershell
uv run python -m pytest tests/ -q --ignore=tests/test_integration.py --ignore=tests/test_models.py --ignore=tests/test_tdr.py
```

Run monitor-focused tests:

```powershell
uv run python -m pytest tests/test_monitor.py -q
```
