# Plan: XPU_Agents → Process Monitor & Notification Agent

## TL;DR
Refocus XPU_Agents from an all-in-one chatbot into a **process monitoring & notification agent** that uses small local models (or Gemini Flash) to watch long-running processes, parse logs, track system resources, and send push notifications via ntfy.sh. The LLM interprets process state and produces structured reports — engineers get instant mobile alerts when jobs finish, fail, or hit anomalies instead of manually polling.

**Core loop**: `Monitor daemon` → polls process/logs/storage every 10s → feeds state deltas to LLM → LLM decides if a notification-worthy event occurred → calls `send_notification` tool + writes report to disk.

---

## Phase 1: Core Monitor Infrastructure (Foundation)

### Step 1: Create the Process Monitor daemon (`src/monitor.py`)
- New long-running event loop that replaces the single-shot `agent.run(task)` pattern
- Two modes:
  - **Launch mode**: `xpu monitor -- python train.py` — spawns subprocess, captures stdout/stderr/exit code
  - **Attach mode**: `xpu monitor --pid 1234` or `xpu monitor --name train.py` — attaches to existing process via `psutil`
- Core polling loop (10s default, configurable via `--interval`):
  1. Check process alive/dead (psutil `is_running()`, `status()`, `returncode`)
  2. Capture stdout/stderr delta since last poll (launch mode) or log file delta (attach mode) 
  3. Collect system metrics: CPU%, memory RSS, GPU memory (if available), disk usage for watched paths
  4. Detect child processes spawned (psutil `children(recursive=True)`) — flag unauthorized ones
  5. Detect network connections (psutil `net_connections()`) — flag unsolicited outbound
  6. Accumulate state into a `MonitorState` dataclass
- On process exit: capture exit code, final stdout/stderr, wall time, peak memory
- **Dependencies**: `psutil` (new), existing `subprocess` usage in shell tool

### Step 2: Create the Log Analyzer (`src/log_analyzer.py`)
- Smart log ingestion that balances tailing vs parsing based on log characteristics:
  - **Short logs** (< 500 lines since last poll): send full delta to LLM
  - **Long/repetitive logs** (≥ 500 lines): pre-parse to extract structured summary before LLM:
    - ERROR/WARNING/CRITICAL lines (with surrounding context ±2 lines)
    - Exit codes and return values
    - Timestamps of first and last entry in delta
    - Numeric metrics (loss values, accuracy, throughput — regex patterns)
    - Unit test results (passed/failed/skipped counts — detect pytest/unittest output patterns)
    - Stack traces (detect `Traceback` blocks)
    - User-specified keywords (configurable via `--watch-keywords`)
- Output: `LogSummary` dataclass with structured fields the LLM can reason about
- **File**: standalone module, called by monitor daemon each poll cycle

### Step 3: Create the Storage Monitor (`src/storage_monitor.py`)
- Track disk usage for specified paths (default: process CWD + output directories)
- **Threshold alerts**: configurable percentage (default 90%) — alert when exceeded
- **Rate tracking**: record usage at each poll, compute delta/minute, extrapolate time-to-full
- Alert conditions:
  - Threshold exceeded (e.g., 90% of partition full)
  - Rate spike (>2x average consumption rate) — catches runaway log/checkpoint writes
  - Projected full within N minutes (configurable, default 60min)
- Output: `StorageState` dataclass

### Step 4: Create the Event Detector (`src/event_detector.py`)
- Deterministic pre-filter that flags events BEFORE sending to LLM (reduces unnecessary LLM calls):
  - `PROCESS_EXITED` — exit code 0 (success) or non-zero (failure)
  - `PROCESS_CRASHED` — killed by signal, segfault, OOM-killer
  - `SUBPROCESS_SPAWNED` — unauthorized child process detected
  - `NETWORK_ACCESS` — unsolicited outbound connection
  - `STORAGE_THRESHOLD` — disk usage exceeded limit
  - `STORAGE_RATE_SPIKE` — unusual write rate
  - `LOG_ERROR` — ERROR/CRITICAL lines detected
  - `LOG_ANOMALY` — flagged by LLM (unusual patterns, missing expected outputs)
  - `TEST_FAILURE` — unit test failures detected in log output
  - `MEMORY_LEAK` — RSS growing monotonically across N consecutive polls
  - `MISSING_OUTPUT` — expected output files not found after process exit (user-configurable)
  - `TIMEOUT` — process exceeded user-specified max duration
- Events classified by severity: `INFO`, `SUCCESS`, `PARTIAL`, `WARNING`, `CRITICAL`
  - **INFO**: Routine state (process running, checkpoint written) — logged only, no LLM, no notification
  - **SUCCESS**: Process exited cleanly, all outputs present — LLM generates summary + notification (priority 2)
  - **PARTIAL**: Process exited 0 but some tests failed, warnings in logs, or some expected outputs missing — LLM analyzes what partially failed + notification (priority 3)
  - **WARNING**: Mid-run issues (storage threshold, memory growth, unexpected child process, log errors) — LLM analysis + notification (priority 3)
  - **CRITICAL**: Crash, OOM, segfault, storage full, unsolicited network access — LLM analysis + notification (priority 5)
- All severities except INFO trigger LLM analysis + notification (configurable via `--notify-level`)

---

## Phase 2: LLM Integration (Intelligence Layer)

### Step 5: Define new monitoring-specific tools
Replace/supplement existing tools with monitoring-focused ones. Register as smolagents `Tool` subclasses:

| Tool | Purpose | Inputs |
|------|---------|--------|
| `send_notification` | Push alert via ntfy.sh | `title`, `message`, `priority` (1-5), `tags` (emoji) |
| `write_report` | Save detailed markdown report to disk | `filename`, `content` |
| `check_process` | Query current process state | `pid` (optional, defaults to monitored) |
| `read_log_tail` | Read last N lines of a log file | `path`, `lines` (default 100) |
| `check_storage` | Query disk usage for a path | `path` |
| `run_diagnostic` | Run a shell command for deeper investigation | `command` (uses existing allowlist) |

- Keep existing `ShellCommandTool` (renamed/wrapped as `run_diagnostic`) and `FileReadTool` (`read_log_tail` wrapper)
- `send_notification` is **new** — HTTP POST to ntfy.sh topic
- `write_report` is **new** — writes markdown to `reports/` directory in project space

### Step 6: Create the ntfy.sh notification tool (`src/tools/notification.py`)
- `send_notification` tool implementation:
  - HTTP POST to `https://<ntfy-server>/<topic>` (configurable server, default ntfy.sh public)
  - Self-hosted ntfy support via `--ntfy-server` flag
  - Fields: title, message (≤4096 chars), priority (1=min, 3=default, 5=urgent), tags (emoji shortcodes)
  - Priority mapping from event severity: SUCCESS→2, PARTIAL→3, WARNING→3, CRITICAL→5
  - Tags: ✅ success, ⚠️ partial, ⚠️ warning, ❌ failure, 💾 storage, 🧪 tests, 📊 progress
  - Rate limiting: max 1 notification per event type per 60s (prevent spam during rapid failures)
  - **Progress updates**: use `X-Tag` header to update same notification in-place for progress tracking
  - Configuration: `--ntfy-topic` (required), `--ntfy-server` (optional, default: https://ntfy.sh)
- **No API key needed** for ntfy.sh public instance (privacy note: topic names should be unguessable)
- For self-hosted: optional basic auth via `--ntfy-user` / `--ntfy-pass`

### Step 6b: Progress Tracking in Log Analyzer (Phase 4 bonus)
- Regex patterns to detect progress indicators in log output:
  - Epoch N/M, Step N/M, iteration counts
  - Percentage output (`45%`, `[=====>    ] 50%`)
  - pytest: `N/M passed`
  - Numbered stages (`Phase 2 of 5`)
- Extract numeric progress value (0-100%) when detectable
- When progress detected, send periodic ntfy update (reuse same notification via X-Tag) with:
  - Text progress bar: `████████░░░░ 67%`
  - Key metrics from current epoch/step (loss, accuracy, etc.)
  - Elapsed time + estimated remaining
- When progress undetectable: fall back to elapsed time + process status
- Configurable update frequency: `--progress-interval` (default: 60s, separate from poll interval)

### Step 7: Create the Report Writer tool (`src/tools/report.py`)

#### Directory structure
```
reports/
├── train_xgboost/
│   ├── train_xgboost_2026-04-14_153022_SUCCESS.md
│   ├── train_xgboost_2026-04-14_180512_PARTIAL.md
│   └── train_xgboost_2026-04-14_210033_CRITICAL.md
├── run_pipeline/
│   ├── run_pipeline_2026-04-14_091500_SUCCESS.md   ← parent + all subprocess info in one report
│   └── run_pipeline_2026-04-15_091500_SUBPROCESS_ERROR.md
├── pytest_suite/
│   └── pytest_suite_2026-04-14_120000_PARTIAL.md
└── _storage/                                        ← special folder for resource reports
    └── storage_alert_2026-04-14_143000_WARNING.md
```

- **Per-process subfolders**: `reports/{process_name}/` — one subfolder per distinct script/project/process being monitored
- **Subprocess grouping**: if child processes belong to the same parent script, all their info goes in the parent's report (not separate files). Only truly independent processes get their own subfolder.
- **File naming**: `{process_name}_{YYYY-MM-DD_HHMMSS}_{STATUS}.md` where STATUS is one of: `SUCCESS`, `PARTIAL`, `WARNING`, `CRITICAL`, `SUBPROCESS_ERROR`, `TIMEOUT`, `STORAGE_ALERT`
- **Resource reports** (storage, memory): go in `reports/_storage/` with their own naming scheme

#### Report content — process completion reports (markdown)

**Header section** (all report types):
- Process name, command, PID, start time, end time, duration
- Exit code and status classification
- Environment summary (model used, backend, poll interval)

**For SUCCESS reports**:
- Summary of everything accomplished (LLM-generated narrative)
- Key metrics extracted from logs (loss curves, accuracy, throughput, test pass counts)
- Resource usage summary (peak CPU%, peak memory, total disk written)
- Timeline of significant events during the run
- Output files produced (list with sizes)

**For PARTIAL / WARNING reports** (exited OK but issues detected):
- Status: what succeeded vs what failed (e.g., "142/150 tests passed, 8 failed")
- LLM analysis of each failure/warning:
  - What the errors mean (use web_search if error messages are unfamiliar)
  - Potential root causes
  - Suggested fixes
- Missing output files (if `--expect-output` specified): which ones, why they might be missing
- Resource usage + metrics (same as SUCCESS)

**For CRITICAL / SUBPROCESS_ERROR reports**:
- Failure classification (OOM, segfault, signal killed, non-zero exit, subprocess crash)
- Stack trace / last N lines of stderr
- LLM analysis:
  - Formulation of potential failure points
  - Explanation of what the errors likely mean (web_search for unfamiliar errors)
  - Potential fixes ranked by likelihood
  - Why specific output files may be missing
- Subprocess details: which child process failed, its exit code, relationship to parent
- Resource state at time of failure (memory, CPU, disk)
- Timeline: what happened leading up to the crash

**For STORAGE_ALERT reports**:
- Current disk usage breakdown (total, used, free, percentage)
- Resources remaining (GB free, estimated time-to-full at current write rate)
- Top N largest files in watched directories (sorted by size)
- Top N fastest-growing files/directories (by write rate over monitoring period)
- Which processes are producing the most disk writes
- LLM recommendations: what to clean up, what to archive, whether to pause the job

- LLM generates the report body; tool provides the scaffold (headers, sections, metadata) and handles file/directory creation

### Step 8: Refactor agent_core.py for monitor mode
- New `build_monitor_agent()` function (parallel to existing `build_agent()`):
  - Tools: `send_notification`, `write_report`, `check_process`, `read_log_tail`, `check_storage`, `run_diagnostic`
  - System prompt: monitoring-specific (see Step 9)
  - `max_steps=4` (monitoring decisions are simpler: analyze state → notify or not → write report)
  - Profile: `monitor` (new profile)
- The monitor daemon (Step 1) drives the agent:
  - On each event detected by `EventDetector`, construct a structured prompt with current state
  - Call `agent.run(prompt)` — LLM decides which tools to call (notification + report)
  - Agent is **stateless per invocation** (fresh context each time) — state lives in `MonitorState`

### Step 9: Create monitoring system prompt (`src/prompts.py` — new section)
- Focused prompt for process monitoring decisions:
  - Role: "You are a process monitoring agent. Analyze the provided system state and decide what action to take."
  - Decision framework: Given process state + log summary + metrics → decide notification priority + generate report
  - Rules: Always call `send_notification` for CRITICAL events. For WARNING, include context. For INFO (process completed successfully), send brief success notification.
  - Report instruction: Call `write_report` with a detailed analysis for any process exit or CRITICAL event
  - Keep under 300 tokens (simpler task = simpler prompt than current chatbot prompt)

---

## Phase 3: Gemini Flash Backend (Cloud Option)

### Step 10: Add GeminiModel class (`src/models.py` — extend)
- New `GeminiModel` class using `google-genai` SDK (official Google AI Python SDK)
- Target model: `gemini-2.0-flash` (fast, cheap, good at structured output)
- Implementation:
  - Wrap the Google GenAI client to match the smolagents model interface (`__call__` returns `ChatMessage`)
  - Tool calling: use Gemini's native function calling (maps cleanly to smolagents tool definitions)
  - API key via `--gemini-api-key` or `GEMINI_API_KEY` env var
- Update `get_model()` factory: `backend="gemini"` returns `GeminiModel`
- Sampling params: `temperature=0.1` (precise monitoring decisions), `max_output_tokens=1024`
- **Fallback logic**: if local model fails to produce valid tool calls after 2 retries, optionally escalate to Gemini (configurable via `--fallback-gemini`)

### Step 11: Update CLI entry point
- New CLI subcommand: `xpu monitor` (vs existing `xpu chat` or `xpu run`)
- Arguments:
  - `-- <command>` — launch mode (everything after `--` is the command to run)
  - `--pid <PID>` — attach mode by PID
  - `--name <process_name>` — attach mode by process name
  - `--log <path>` — log file to monitor (can specify multiple)
  - `--watch-dir <path>` — directory to monitor for storage (can specify multiple)
  - `--expect-output <glob>` — expected output files after completion (e.g. `*.pt`, `results.json`)
  - `--ntfy-topic <topic>` — ntfy.sh topic for notifications (required)
  - `--ntfy-server <url>` — ntfy server (default: https://ntfy.sh)
  - `--interval <seconds>` — poll interval (default: 10)
  - `--storage-threshold <percent>` — disk alert threshold (default: 90)
  - `--max-duration <minutes>` — timeout alert if process exceeds this
  - `--model <size>` — model to use (default: 2b)
  - `--backend <backend>` — ollama/llamacpp/gemini (default: llamacpp)
  - `--watch-keywords <words>` — comma-separated keywords to flag in logs
  - `--verbose` — show LLM reasoning in stdout

---

## Phase 4: Testing & Validation

### Step 12: Create test workloads (`tests/workloads/`)
Purpose-built scripts that simulate real scenarios:

| Script | Scenario | Expected Events |
|--------|----------|-----------------|
| `sort_large.py` | Sort 10M random integers, print progress every 10% | `PROCESS_EXITED` (success), duration report |
| `train_xgboost.py` | Train XGBoost on synthetic dataset (~2-5 min), log metrics per round | `PROCESS_EXITED` (success), training metrics in report |
| `oom_crash.py` | Allocate memory until OOM-killed | `PROCESS_CRASHED`, memory leak detection |
| `flaky_tests.py` | Run pytest suite where 3/10 tests fail randomly | `TEST_FAILURE` with pass/fail counts |
| `disk_filler.py` | Write large temp files until near threshold | `STORAGE_THRESHOLD` + `STORAGE_RATE_SPIKE` |
| `subprocess_spawner.py` | Spawn unauthorized child processes | `SUBPROCESS_SPAWNED` |
| `network_caller.py` | Make unsolicited HTTP requests | `NETWORK_ACCESS` |
| `missing_output.py` | Claim to produce `results.json` but don't | `MISSING_OUTPUT` |
| `long_logger.py` | Write 100K log lines (mostly repetitive, some errors interspersed) | `LOG_ERROR`, smart log parsing validation |
| `clean_success.py` | Simple script that runs for 60s and exits cleanly | `PROCESS_EXITED` (success), clean report |

### Step 13: Unit tests (`tests/`)
- `test_monitor.py` — MonitorState accumulation, process lifecycle detection (mock psutil)
- `test_log_analyzer.py` — Log parsing: error extraction, test result detection, metric extraction, context windowing
- `test_storage_monitor.py` — Threshold calculation, rate computation, time-to-full projection
- `test_event_detector.py` — All event type classifications, severity mapping, deduplication
- `test_notification.py` — ntfy.sh HTTP POST formatting, rate limiting, priority mapping (mock HTTP)
- `test_report.py` — Report generation, markdown structure, file naming

### Step 14: Integration tests
- Launch `clean_success.py` via `xpu monitor` → verify ntfy notification received + report written
- Launch `oom_crash.py` → verify CRITICAL notification + memory leak in report
- Launch `flaky_tests.py` → verify TEST_FAILURE notification with correct counts
- Attach to a running `sort_large.py` by PID → verify monitoring works in attach mode
- Test with both local model and Gemini Flash backend

### Step 15: LLM accuracy validation
- Run each test workload 3x with local 2B model and 3x with Gemini Flash
- Grade: Did the LLM correctly identify the event? Did the notification make sense? Was the report accurate?
- Track: false positives (spurious notifications), false negatives (missed events), latency (time from event to notification)
- Decision point: if local 2B model accuracy < 80% on event classification, document which scenarios need Gemini Flash

---

## Phase 5: Cleanup & Simplification

### Step 16: Remove/simplify unused components
- **Remove**: `src/web_ui.py` (Gradio web UI) — *add back later if needed*
- **Remove**: `gradio` from dependencies
- **Remove**: `researcher` profile from agent_core.py
- **Remove**: `classify_difficulty()` function — not relevant for monitoring
- **Simplify**: `src/tui.py` — strip down to minimal CLI output (live dashboard added later)
- **Keep**: `web_search` tool (useful for LLM to look up error codes/messages) 
- **Keep**: all guardrails (LoopDetector, StepCollector) — still needed for monitor agent
- **Keep**: existing `build_agent()` for potential future chat mode, but `build_monitor_agent()` is the primary path
- **Keep**: all model backends (Ollama, llama.cpp) + add Gemini

### Step 17: Update documentation
- Rewrite `README.md` to focus on monitoring use case
- Update `ARCHITECTURE.md` with new monitoring architecture
- Update `pyproject.toml` with new dependencies (`psutil`, `google-genai`)
- Remove `gradio` from dependencies

---

## Relevant Files

### Modify
- [src/agent_core.py](src/agent_core.py) — Add `build_monitor_agent()`, new `monitor` profile
- [src/models.py](src/models.py) — Add `GeminiModel` class, update `get_model()` factory
- [src/prompts.py](src/prompts.py) — Add monitoring-specific system prompt
- [src/guardrails.py](src/guardrails.py) — No changes needed (reuse StepCollector, LoopDetector as-is)
- [pyproject.toml](pyproject.toml) — Add `psutil`, `google-genai`; remove `gradio`
- [requirements.txt](requirements.txt) — Same dependency changes
- [README.md](README.md) — Rewrite for monitoring focus
- [ARCHITECTURE.md](ARCHITECTURE.md) — Update architecture description

### Create (new)
- `src/monitor.py` — Core monitoring daemon + MonitorState dataclass
- `src/log_analyzer.py` — Smart log parsing and summarization
- `src/storage_monitor.py` — Disk usage tracking (threshold + rate)
- `src/event_detector.py` — Deterministic event classification
- `src/tools/notification.py` — ntfy.sh push notification tool
- `src/tools/report.py` — Markdown report writer tool
- `tests/workloads/sort_large.py` — Test: large sort
- `tests/workloads/train_xgboost.py` — Test: ML training
- `tests/workloads/oom_crash.py` — Test: OOM crash
- `tests/workloads/flaky_tests.py` — Test: failing unit tests
- `tests/workloads/disk_filler.py` — Test: storage alerts
- `tests/workloads/subprocess_spawner.py` — Test: unauthorized subprocesses
- `tests/workloads/network_caller.py` — Test: unsolicited network access
- `tests/workloads/missing_output.py` — Test: missing expected outputs
- `tests/workloads/long_logger.py` — Test: log flood with errors
- `tests/workloads/clean_success.py` — Test: clean run (happy path)
- `tests/test_monitor.py` — Unit tests for monitor daemon
- `tests/test_log_analyzer.py` — Unit tests for log analyzer
- `tests/test_storage_monitor.py` — Unit tests for storage monitor
- `tests/test_event_detector.py` — Unit tests for event detector
- `tests/test_notification.py` — Unit tests for ntfy tool
- `tests/test_report.py` — Unit tests for report writer

### Remove
- `src/web_ui.py` — Gradio web UI (defer to later)

---

## Verification

1. **Unit tests pass**: `pytest tests/test_monitor.py tests/test_log_analyzer.py tests/test_storage_monitor.py tests/test_event_detector.py tests/test_notification.py tests/test_report.py -v`
2. **Happy path E2E**: `xpu monitor --ntfy-topic test-xpu -- python tests/workloads/clean_success.py` → receive notification on phone saying process completed, report file exists in `reports/`
3. **Crash detection E2E**: `xpu monitor --ntfy-topic test-xpu -- python tests/workloads/oom_crash.py` → CRITICAL notification, report shows memory growth
4. **Test failure E2E**: `xpu monitor --ntfy-topic test-xpu -- python tests/workloads/flaky_tests.py` → WARNING notification with test counts
5. **Attach mode**: Start `python tests/workloads/sort_large.py` separately, then `xpu monitor --ntfy-topic test-xpu --pid <PID>` → detects completion
6. **Storage alert**: `xpu monitor --ntfy-topic test-xpu --storage-threshold 50 -- python tests/workloads/disk_filler.py` → threshold notification before process ends
7. **Gemini backend**: Repeat test #2 with `--backend gemini` → same result, likely faster notification
8. **Log analysis**: `xpu monitor --ntfy-topic test-xpu --log output.log -- python tests/workloads/long_logger.py` → errors detected despite log volume
9. **Notification rate limiting**: Rapid failures don't spam phone (verify max 1 notification per event type per 60s)
10. **Existing tests still pass**: `pytest tests/test_agent_core.py tests/test_guardrails.py tests/test_tools.py -v`

---

## Decisions
- **ntfy.sh** for push notifications (open-source, no API key for public, self-hostable for privacy)
- **Deterministic event detection first, LLM second** — reduces unnecessary LLM calls and works even if model is slow
- **Five severity levels**: INFO (log only), SUCCESS (notify), PARTIAL (notify + analysis), WARNING (notify + analysis), CRITICAL (urgent notify + analysis)
- **Stateless agent per event** — monitor daemon manages state, agent gets a fresh context per event (avoids context window overflow)
- **10s polling interval** — balances responsiveness vs overhead for small models
- **Keep web_search** — useful for LLM to look up unfamiliar error codes
- **Reports saved to disk** — notifications are brief summaries, detailed analysis in `reports/` directory
- **Progress notifications via ntfy X-Tag** — update same notification in-place with progress bar when detectable (Phase 4 bonus)
- **Phase 1-2 are blocking** (core functionality); Phase 3 (Gemini) is parallel with Phase 4 (testing); Phase 5 (cleanup) is last

## Further Considerations
1. **Email notifications**: Could add email as a second notification channel later (SMTP tool). ntfy.sh also supports email forwarding natively. *Recommend: defer to post-MVP.*
2. **GPU monitoring**: For ML workloads, monitoring GPU memory/utilization (via `nvidia-smi` or `intel_gpu_top`) would be valuable. Can be added as an additional metric source in `MonitorState`. *Recommend: add in Phase 4 as a bonus if time permits, using `intel_gpu_top` since target is Intel Iris Xe.*
3. **Multi-process monitoring**: Current design monitors one process at a time. For distributed training or multi-step pipelines, could support monitoring multiple PIDs. *Recommend: defer to post-MVP, single process first.*
