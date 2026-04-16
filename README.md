# XPU_Agents

Local process monitoring and observability CLI for Intel Iris Xe iGPU.

One workflow: start or attach to a process → detect notable events → generate a report → send a push notification. No chat UI. No generic assistant.

---

## What It Does

- **Attach or launch**: monitor an existing PID, a process name, or a command you start now
- **Event detection**: exits/crashes, log errors, test failures, disk pressure, unexpected subprocesses, network access, missing outputs, duration timeout
- **LLM-generated reports**: a single prompt call produces a structured markdown report and a 150-character notification brief
- **Push notifications**: ntfy.sh HTTP POST (no account required for self-hosted use)
- **Graceful fallback chain**: local llama.cpp → Gemini → deterministic (no LLM required to run)

---

## Control Flow

### 1. Launcher (`xpu.bat`)

```
xpu monitor --launch python script.py
  │
  ├─ TDR setup (Windows only)
  │    ├─ if fix_tdr.bat was run: TdrDelay already 60 s, skip UAC prompt
  │    └─ else: spawn tdr_watcher.ps1 elevated, wait for .tdr_set signal file
  │
  ├─ SYCL env vars
  │    ONEAPI_DEVICE_SELECTOR=level_zero:0
  │    ZES_ENABLE_SYSMAN=1
  │    UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
  │
  ├─ Start llama-server.exe in background (logs → logs/server-win.log)
  │    flags: -ngl 99 -c 65536 --flash-attn on --jinja --reasoning-format none
  │
  ├─ Poll GET http://localhost:8080/health until 200 (up to 3 min for SYCL JIT)
  │
  └─ Launch: python -m src.agent_core [args forwarded]
       on exit: kill llama-server, touch .tdr_done (watcher restores TDR)
```

The launcher is optional. You can call `python -m src.agent_core` directly if llama-server is already running.

---

### 2. Python Entry (`src/agent_core.py`)

```
python -m src.agent_core [--launch cmd | --pid N | --name substr] [options]
  │
  ├─ load .env (GOOGLE_API_KEY, GEMINI_API_KEY)
  ├─ parse args
  │
  ├─ build_monitor_model()          ← creates LlamaCppHandle or GeminiModel
  │    └─ get_model(backend)
  │         ├─ "llamacpp" → LlamaCppHandle  (HTTP POST to localhost:8080)
  │         └─ "gemini"   → GeminiModel     (google-genai SDK)
  │
  ├─ configure ProcessMonitor
  │    ├─ interval, log_paths, watch_dirs, keywords, storage_threshold
  │    ├─ max_duration, expected_outputs, allowed_child_names
  │    └─ on_events callback (see §4)
  │
  ├─ wrap with MonitorDashboard (unless --no-dashboard)
  │    └─ Rich Live alternate-screen TUI, refreshes 2×/s
  │
  └─ monitor.run()  ──────────────────────────────────────────► §3
```

---

### 3. Monitor Loop (`src/monitor.py` → `ProcessMonitor.run()`)

```
while process is alive (or max_duration not exceeded):
  │
  ├─ poll process state
  │    psutil: cpu_pct, rss_bytes, peak_rss_bytes
  │    child_pids, network_connections, exit_code
  │    stdout_delta / stderr_delta (launch mode only)
  │
  ├─ poll logs   (LogAnalyzer)
  │    parse error lines, warning lines, test results, tracebacks
  │    extract progress info (epoch N/M, step N/M, loss, accuracy)
  │
  ├─ poll storage   (StorageMonitor)
  │    usage_pct, free_bytes, write_rate_bytes_s
  │
  ├─ EventDetector.detect(state, log_summary, storage)
  │    produces list[Event]  each with .severity and .event_type
  │    severities: INFO < WARNING < PARTIAL < SUCCESS < CRITICAL
  │
  ├─ on_poll(state, log_summary, storage, events)
  │    └─ dashboard refresh: update panels, accumulate stdout lines
  │
  └─ if any event severity >= WARNING or SUCCESS/PARTIAL:
       on_events(events, state, log_summary, storage)  ──────► §4
```

---

### 4. Event Handling (`on_events` in `src/agent_core.py`)

```
on_events(events, state, log_summary, storage)
  │
  ├─ coalesce: EventCoalescer deduplicates rapid identical events
  │    same event type within debounce window → drop repeat, mark coalesced
  │
  ├─ begin AuditRecord  (correlation id, timestamp, event snapshot)
  │
  ├─ build observation string
  │    MONITOR_CONTEXT_JSON: { process, events, metrics, log_summary, storage }
  │    RAW_LOG_VIEW: last N log lines from LogAnalyzer.for_llm()
  │
  ├─ LLM call  (if llm_mode != "deterministic")
  │    │
  │    ├─ llm_mode="local" or "local-then-gemini":
  │    │    check_backend_health("llamacpp")
  │    │    ├─ if down: try_restart_llamacpp_server() (polls /health 90×2s)
  │    │    └─ if ok: LlamaCppHandle.generate_text(MONITOR_SYSTEM_PROMPT, observation)
  │    │              POST /v1/chat/completions → raw_output string
  │    │
  │    └─ if local failed and llm_mode="local-then-gemini":
  │         GeminiModel.generate_text(MONITOR_SYSTEM_PROMPT, observation)
  │         client.models.generate_content() → raw_output string
  │
  ├─ parse delimited output  _parse_llm_output(raw_output)
  │    ===REPORT===
  │    {full markdown}
  │    ===NOTIFICATION===
  │    {≤150 char brief, single line}
  │    ===END===
  │    returns (report_body, notification_brief) or (None, None) if malformed
  │
  ├─ fallback resolution  (strict: both sections from same source)
  │    Case 1: LLM returned both sections
  │              → report_body = LLM report
  │                notification_brief = LLM brief
  │    Case 2: LLM returned report but no notification section
  │              → report_body = LLM report
  │                notification_brief = first sentence of ## Executive Summary (≤150 chars)
  │    Case 3: LLM failed or ===REPORT=== missing
  │              → report_body = _build_deterministic_report()
  │                notification_brief = None  (deterministic notification below)
  │
  ├─ write report  _write_report_fallback()
  │    path: reports/<process_name>/<name>_<timestamp>_<SEVERITY>.md
  │
  ├─ send ntfy notification  _send_ntfy_fallback()
  │    Title   = always deterministic: "{SEVERITY}: {process_name} {event_type}"
  │    Message = notification_brief (LLM) if available, else deterministic string
  │    POST {ntfy_server}/{ntfy_topic}  headers: Title, Priority, Tags
  │
  └─ commit AuditRecord → logs/agent_trace_<timestamp>.jsonl
```

---

### 5. Dashboard (`src/dashboard.py`)

Wraps the monitor with a Rich Live alternate-screen TUI. Updated every 0.5 seconds.

```
┌─────────────────── XPU Monitor ───────────────────┐  process name, PID, status, backend, model, uptime
├──────────────────── Metrics ──────────────────────┤  CPU bar, RSS, children, connections, disk
├──────────────────── Events ───────────────────────┤  table of detected events (severity, type, message)
├──────────────────── Agent ────────────────────────┤  status (idle/thinking/error), call counts
└─────────────────── Process Output ────────────────┘  stdout/stderr lines (grows, launch mode only)
```

Disable with `--no-dashboard` to get plain logging output.

---

## Setup

```powershell
git clone <repo-url> d:\XPU_Agents
cd d:\XPU_Agents
uv sync
```

Optional (Gemini fallback):

```powershell
uv sync --extra gemini
# then add to .env:
GOOGLE_API_KEY=<your-key>
```

One-time GPU timeout fix (Windows, run as Administrator):

```powershell
.\scripts\fix_tdr.bat
# then reboot
```

---

## Quick Start

Start the local llama.cpp server (SYCL build, Intel Iris Xe):

```powershell
.\xpu.bat server
```

Wait for `listening` in the output — first start takes 1–3 minutes for SYCL JIT compilation.

Monitor a command:

```powershell
.\xpu.bat monitor --launch python tests/workloads/training_sim.py --interval 5
```

Or call Python directly if the server is already running:

```powershell
uv run python -m src.agent_core --launch python tests/workloads/training_sim.py --interval 5
```

---

## CLI Reference

### Target (required, one of)

```
--launch <cmd...>    launch and monitor this command
--pid <N>            attach to process by PID
--name <substr>      attach to process by name substring
```

### Monitoring

```
--interval N                    poll every N seconds (default: 10)
--log PATH                      watch log file for errors (repeatable)
--watch-dir PATH                watch directory storage (repeatable)
--keyword WORD                  alert on keyword in logs (repeatable)
--storage-threshold N           disk usage % alert threshold (default: 90)
--max-duration N                expected max runtime in seconds
--expected-output PATH          required output file path (repeatable)
--allow-child-name NAME         allowed child process name (repeatable)
--allow-any-child               disable unexpected-child warnings
```

### Output

```
--ntfy-topic TOPIC              ntfy topic name (default: xpu-monitor)
--ntfy-server URL               ntfy server base URL (default: https://ntfy.sh)
--reports-dir DIR               report output directory (default: reports)
--no-dashboard                  disable live TUI, use plain log output
```

### LLM

```
--llm-mode MODE                 local | gemini | local-then-gemini | deterministic
--gemini-model MODEL            Gemini model id (default: gemini-2.5-flash-lite)
```

`local-then-gemini` is the default. `deterministic` never calls an LLM.

---

## LLM Backends

| Backend | How | Requires |
|---|---|---|
| `llamacpp` | HTTP POST to `localhost:8080/v1/chat/completions` | llama-server running (SYCL build) |
| `gemini` | google-genai SDK | `GOOGLE_API_KEY` or `GEMINI_API_KEY` in env |

### Report format

The LLM is prompted to return a single response in this exact format:

```
===REPORT===
## Executive Summary
...
## What Happened (Timeline)
...
## Evidence
...
## Likely Root Cause
...
## Impact
...
## Recommended Actions (Next 15 Minutes)
...
## Follow-up Prevention
...
===NOTIFICATION===
One-line brief, max 250 chars, no process name or severity prefix
===END===
```

Python parses the delimiters. Both sections or neither — never mixed sources.

---

## Scripts

| Script | Purpose | When to use |
|---|---|---|
| `scripts/fix_tdr.bat` | Permanently raise Windows GPU TDR timeout to 60 s | Once, as Administrator, before first use |
| `scripts/tdr_watcher.ps1` | Session-scoped TDR management | Called automatically by `xpu.bat` |
| `scripts/run_all_workloads.ps1` | Run all demo workloads sequentially | Validating the full pipeline |

### `run_all_workloads.ps1` options

```powershell
# deterministic-only smoke test (no LLM required)
.\scripts\run_all_workloads.ps1 -LlmMode deterministic -NoDashboard

# use Gemini only (no local server)
.\scripts\run_all_workloads.ps1 -LlmMode gemini -AutoInstallGemini

# scale workload duration and add pacing between runs
.\scripts\run_all_workloads.ps1 -WorkloadScale 2 -InterWorkloadDelaySec 5

# faster polling, custom ntfy topic
.\scripts\run_all_workloads.ps1 -Interval 0.5 -NtfyTopic my-monitor
```

---

## Demo Workloads

Located in `tests/workloads/`:

| Workload | What it simulates |
|---|---|
| `clean_success.py` | Quick clean exit (smoke test baseline) |
| `slow_success.py` | Long-running job, clean exit |
| `slow_failure.py` | Long-running job, non-zero exit |
| `oom_crash.py` | Memory allocation failure |
| `flaky_tests.py` | pytest run with mixed pass/fail/skip |
| `training_sim.py` | Epoch loop with loss/accuracy progress |
| `subprocess_spawner.py` | Spawns unexpected child processes |
| `network_caller.py` | Makes outbound network connections |
| `missing_output.py` | Expected output file never written |
| `disk_filler.py` | Fills disk to trigger storage threshold |
| `long_logger.py` | Continuous log output with errors/warnings |
| `sort_large.py` | CPU/memory-intensive sorting workload |
| `train_xgboost.py` | XGBoost training simulation |

---

## SSH / Remote Attach

Start your job on the remote host. On the same host, attach by PID:

```powershell
uv run python -m src.agent_core --pid <PID> --log path/to/train.log --interval 2 --llm-mode local-then-gemini
```

Or by name:

```powershell
uv run python -m src.agent_core --name python --interval 2
```

For remote llama.cpp, set `LLAMA_CPP_BASE` env var to the server address. For cloud-only inference use `--llm-mode gemini`.

---

## Outputs

| Output | Path |
|---|---|
| Markdown reports | `reports/<process_name>/<name>_<timestamp>_<SEVERITY>.md` |
| Audit JSONL | `logs/audit_trail.jsonl` |
| Server log (Windows) | `logs/server-win.log` |

---

## Testing

Unit tests (no backend required):

```powershell
uv run pytest tests/ -m "not integration" -q
```

Integration tests (requires live llama.cpp at `localhost:8080`):

```powershell
uv run pytest tests/ -m integration -v
```
