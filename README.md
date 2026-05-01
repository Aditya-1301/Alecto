# XPU_Agents

Local process monitoring and observability CLI for Intel Iris Xe iGPU workflows.

One workflow: start or attach to a process -> detect notable events -> generate a report -> send a push notification. No chat UI. No generic assistant.

---

## What It Does

- **Attach or launch**: monitor an existing PID, a process name, or a command you start now.
- **Event detection**: exits/crashes, log errors, test failures, disk pressure, unexpected subprocesses, network access, missing outputs, and duration timeout.
- **Local LLM reports**: optionally call a local llama.cpp server once to generate a structured Markdown report and notification brief.
- **Deterministic fallback**: if local inference is disabled, down, or returns malformed output, the monitor still writes a report and attempts notification delivery.
- **Push notifications**: ntfy.sh HTTP POST, with notification failure treated as nonfatal.

---

## Control Flow

### 1. Launcher (`xpu.bat`)

```text
xpu monitor --launch python script.py
  |
  |-- TDR setup (Windows only)
  |-- SYCL env vars for Intel iGPU / Level Zero
  |-- Start llama-server.exe in background
  |-- Poll GET http://localhost:8080/health
  |-- Launch: python -m src.agent_core monitor [args forwarded]
      on exit: kill llama-server, signal TDR watcher
```

The launcher is optional. You can call `python -m src.agent_core` directly if `llama-server` is already running, or use `--backend none` for deterministic-only mode.

### 2. Python Entry (`src/agent_core.py`)

```text
python -m src.agent_core [monitor] [--launch cmd | --pid N | --name substr] [options]
  |
  |-- load .env
  |-- parse monitor args
  |-- build_monitor_model()
  |    |-- backend=llamacpp -> LlamaCppHandle over HTTP
  |    |-- backend=none     -> deterministic-only mode
  |-- configure ProcessMonitor
  |-- wrap with MonitorDashboard unless --no-dashboard
  |-- monitor.run()
```

### 3. Monitor Loop

```text
ProcessMonitor.run()
  -> poll process state: CPU, RSS, children, network, exit code
  -> poll logs: errors, warnings, tests, tracebacks, progress, metrics
  -> poll storage: usage, free bytes, write rate
  -> EventDetector.detect(...)
  -> dashboard on_poll callback
  -> on_events callback for warnings, criticals, success, or partial completion
```

### 4. Event Handling

```text
on_events(...)
  -> debounce repeated events with EventCoalescer
  -> buffer non-critical mid-run events until final exit
  -> create AuditRecord
  -> build structured observation text
  -> if backend=llamacpp:
       check /health
       try session restart when launched through xpu.bat
       call /v1/chat/completions
       parse ===REPORT=== / ===NOTIFICATION=== / ===END===
  -> if local LLM fails or output is malformed:
       build deterministic report and notification text
  -> write report under reports/
  -> attempt ntfy notification
  -> append logs/audit_trail.jsonl
```

---

## Setup

```powershell
git clone <repo-url> d:\XPU_Agents
cd d:\XPU_Agents
uv sync
```

One-time GPU timeout fix, run as Administrator:

```powershell
.\scripts\fix_tdr.bat
# then reboot
```

---

## Quick Start

Start the local llama.cpp server, using the SYCL build configured in `xpu.bat`:

```powershell
.\xpu.bat server
```

Monitor a command through the launcher:

```powershell
.\xpu.bat monitor --launch python tests/workloads/training_sim.py --interval 5
```

Run deterministic-only without a local LLM:

```powershell
uv run python -m src.agent_core monitor --backend none --no-dashboard --launch python tests/workloads/clean_success.py
```

---

## CLI Reference

### Target

Exactly one target is required:

```text
--launch <cmd...>    launch and monitor this command
--pid <N>            attach to process by PID
--name <substr>      attach to process by name substring
```

### Monitoring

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
```

### Output

```text
--ntfy-topic TOPIC              ntfy topic name (default: xpu-monitor)
--ntfy-server URL               ntfy server base URL (default: https://ntfy.sh)
--reports-dir DIR               report output directory (default: reports)
--no-dashboard                  disable live TUI, use plain logging output
```

### Local LLM

```text
--backend llamacpp              use local llama.cpp server (default)
--backend none                  deterministic-only mode; never call an LLM
--model LABEL                   dashboard display label only
```

For a remote llama.cpp server, set `LLAMA_CPP_BASE`, including `/v1` if desired:

```powershell
$env:LLAMA_CPP_BASE = "http://remote-host:8080/v1"
```

---

## Report Format

The local LLM is prompted to return:

```text
===REPORT===
## Executive Summary
...
===NOTIFICATION===
One-line brief, max 250 chars, no process name or severity prefix
===END===
```

If `===REPORT===` is missing or the call fails, the monitor writes a deterministic report instead.

---

## Scripts

| Script | Purpose |
|---|---|
| `scripts/fix_tdr.bat` | Permanently raise Windows GPU TDR timeout to 60 s. |
| `scripts/tdr_watcher.ps1` | Session-scoped TDR management, called by `xpu.bat`. |
| `scripts/run_all_workloads.ps1` | Run all demo workloads sequentially. |

Examples:

```powershell
# deterministic-only smoke test
.\scripts\run_all_workloads.ps1 -Backend none -NoDashboard

# local llama.cpp; fail fast if server is unavailable
.\scripts\run_all_workloads.ps1 -Backend llamacpp -NoDashboard

# local if available, deterministic if not
.\scripts\run_all_workloads.ps1 -Backend llamacpp -AllowNoLocal -NoDashboard
```

---

## Demo Workloads

Located in `tests/workloads/`:

| Workload | What it simulates |
|---|---|
| `clean_success.py` | Quick clean exit |
| `slow_success.py` | Long-running clean exit |
| `slow_failure.py` | Long-running non-zero exit |
| `oom_crash.py` | Memory allocation failure |
| `flaky_tests.py` | pytest-style mixed pass/fail/skip |
| `training_sim.py` | Epoch loop with loss/accuracy progress |
| `subprocess_spawner.py` | Unexpected child processes |
| `network_caller.py` | Outbound network connections |
| `missing_output.py` | Expected output file never written |
| `disk_filler.py` | Storage threshold trigger |
| `long_logger.py` | Continuous log output with errors/warnings |
| `sort_large.py` | CPU/memory-intensive sorting workload |
| `train_xgboost.py` | XGBoost-style training simulation |

---

## Outputs

| Output | Path |
|---|---|
| Markdown reports | `reports/<process_name>/<name>_<timestamp>_<SEVERITY>.md` |
| Audit JSONL | `logs/audit_trail.jsonl` |
| Server log (Windows launcher) | `logs/server-win.log` |

---

## Testing

Unit tests:

```powershell
uv run pytest tests/ -m "not integration" -q
```

Integration tests that exercise live llama.cpp are skipped unless a server is reachable:

```powershell
uv run pytest tests/ -m integration -v
```
