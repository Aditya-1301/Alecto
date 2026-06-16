# Alecto Architecture

Alecto is a local-first monitor and RCA tool for long-running jobs. It is intentionally smaller than a general observability platform: it watches one target process, turns local runtime facts into structured evidence, writes an RCA report, and optionally asks a local llama.cpp-compatible server to draft the final report text.

The important design rule is that the local monitor owns the facts. The LLM can improve the wording of the RCA, but it is not the source of truth and it is not required for a completed run.

## High-Level Flow

```text
alecto monitor
  -> resolve target process
  -> poll process, logs, storage, children, and network state
  -> detect typed events
  -> coalesce noisy repeated events
  -> write structured evidence records
  -> match local runbooks
  -> retrieve similar prior incidents
  -> build deterministic RCA
  -> if llama.cpp is healthy, ask it for an evidence-grounded RCA draft
  -> validate the LLM draft against required sections and evidence IDs
  -> write rca_report.md, evidence.jsonl, audit_trail.jsonl, and incidents.db
  -> send a best-effort ntfy notification
```

`alecto init`, `alecto doctor`, and `alecto server` are setup helpers around project-local configuration and llama.cpp launch commands. `alecto bench` is a separate attach-only benchmark path for an already-running llama.cpp-compatible server.

## Runtime Boundaries

Alecto has four runtime boundaries:

| Boundary | Purpose | Main modules |
|---|---|---|
| CLI and orchestration | Parse commands, connect modules, decide fallback behavior | `alecto_agent.cli` |
| Local observation | Poll the target process and derive events | `alecto_agent.monitor`, `log_analyzer`, `storage_monitor`, `event_detector` |
| RCA context | Persist evidence, match runbooks, retrieve previous incidents, produce deterministic RCA | `evidence`, `runbooks`, `incidents`, `investigator` |
| Local inference | Talk to a llama.cpp-compatible HTTP server when enabled and healthy | `models`, `prompts` |

The package has no cloud fallback. Supported inference modes are `llamacpp` and deterministic-only modes such as `--backend none`.

## Command Surface

### `alecto init`

Creates `.alecto.toml` in the current project. This keeps model paths, llama.cpp command settings, GPU profile selection, and output directories local to the project instead of relying on global configuration. The file is intentionally git-ignored because it can contain machine-specific model and executable paths.

### `alecto doctor`

Loads `.alecto.toml` or defaults, detects the GPU profile, discovers project-local `./models/**/*.gguf` files, checks whether the configured `llama-server` command is available, and prints the generated launch command when a model is found.

### `alecto server`

Builds and optionally launches a `llama-server` command. Alecto does not bundle llama.cpp; it expects a user-installed `llama-server` binary from `PATH`, config, or an explicit CLI argument.

### `alecto monitor`

Launches a command or attaches to a process by PID/name, then runs the monitor/RCA loop. This is the main product path.

### `alecto bench`

Attaches to an already-running llama.cpp-compatible server, sends RCA-shaped prompts, and writes JSONL measurements plus a Markdown summary. It does not own server lifecycle.

## Module Responsibilities

### `alecto_agent.cli`

This is the orchestration layer. It parses all CLI commands, constructs the monitor, manages event buffering, writes reports, calls the model when appropriate, and records audit fields.

The monitor path uses the following core decisions:

- `--backend none`, `deterministic`, or `off` disables model construction.
- `llamacpp` is the default backend when no backend is supplied.
- A healthy backend must pass `check_backend_health(...)` before the LLM RCA path is used.
- LLM RCA output is accepted only if it contains the required RCA sections and references at least one known evidence ID.
- If the backend is disabled, down, throws an exception, or returns malformed output, the deterministic RCA is written instead.

### `alecto_agent.monitor`

`ProcessMonitor` is the long-running poll loop. It can either launch a subprocess or attach to an existing process. Each poll creates a `MonitorState` snapshot containing identity, lifecycle, resource, child-process, network, stdout, and stderr data.

It delegates three forms of local analysis:

- `LogAnalyzer` summarizes watched log files and captured stdout/stderr.
- `StorageMonitor` reports usage and write-rate state for watched directories.
- `EventDetector` turns process/log/storage state into typed events.

The monitor itself does not write RCA reports. It calls the callback supplied by `cli.py` when events are detected.

### `alecto_agent.event_detector`

`EventDetector` converts raw local state into typed events such as:

- `PROCESS_EXITED`
- `PROCESS_CRASHED`
- `SUBPROCESS_SPAWNED`
- `NETWORK_ACCESS`
- `STORAGE_THRESHOLD`
- `STORAGE_RATE_SPIKE`
- `LOG_ERROR`
- `TEST_FAILURE`
- `MEMORY_LEAK`
- `MISSING_OUTPUT`
- `TIMEOUT`

This layer is deterministic and runs before any LLM call. That is intentional: alerts and evidence are based on local facts, not model interpretation.

### `alecto_agent.evidence`

`EvidenceWriter` writes append-only JSONL records to:

```text
reports/<run_id>/evidence.jsonl
```

Each evidence record has a stable short ID, a type, a summary, a payload, source metadata, severity, and timestamp. These IDs are important because LLM-generated RCA reports must cite at least one known evidence ID before they are accepted.

### `alecto_agent.investigator`

`Investigator` produces the deterministic RCA. It maps events and evidence into a structured report with:

- summary
- likely root cause
- confidence
- supporting evidence
- rejected alternatives
- next actions
- raw evidence references
- root-cause label

This report is always available, even when local inference is disabled or broken.

### `alecto_agent.runbooks`

Runbooks are Markdown or YAML-like local hints with optional front matter. They can match by event type, keyword, process name, exit code, or backend failure text.

Runbooks are loaded from the project `runbooks/` directory first. Package defaults from `alecto_agent/default_runbooks/` are added unless a project runbook with the same filename overrides them.

### `alecto_agent.incidents`

`IncidentMemory` stores completed incidents in SQLite at:

```text
data/incidents.db
```

It records the run ID, fingerprint, root-cause label, summary, evidence snippets, profile, report path, and timestamp. Later runs can retrieve recent similar incidents and include them as RCA context.

### `alecto_agent.models`

This module is deliberately small. It creates a `LlamaCppHandle` for an OpenAI-compatible llama.cpp HTTP server and posts to:

```text
/v1/chat/completions
```

Health checks use:

```text
/health
```

The base URL defaults to `http://localhost:8080/v1` and can be overridden with `LLAMA_CPP_BASE`. The code normalizes URLs so either `http://host:8080` or `http://host:8080/v1` works.

### `alecto_agent.product`

This contains product setup helpers for local llama.cpp operation:

- GPU profile detection
- profile resolution
- project-local GGUF model discovery
- model selection
- generated `llama-server` command construction
- `llama-server` availability checks

`intel-sycl` is the locally validated GPU profile. `nvidia-cuda` and `amd-rocm` are detection/config profiles only unless validated on matching hardware. The profile layer is deliberately small: it selects launch arguments and environment variables for a user-installed `llama-server`; it does not install GPU runtimes or own model downloads.

### `alecto_agent.benchmark`

The benchmark path sends RCA-shaped prompts to an already-running llama.cpp-compatible endpoint. It records health latency, model metadata, wall-clock latency, token usage when supplied by the server, parsed report validity, server RSS when discoverable, and HTTP errors.

Benchmark output is written under:

```text
reports/benchmarks/
```

## Monitor/RCA Details

The monitor does not call the model on every poll. It buffers lower-severity mid-run events and generally waits for a critical event or process exit before writing the RCA. This keeps reports from being spammed while still preserving warning context for the final incident.

When a report-worthy cycle occurs, the orchestrator writes evidence for:

- process metrics
- detected events
- log findings
- storage state, when configured
- child processes, when observed
- network connections, when observed
- backend health failures, when relevant
- matched runbooks
- similar prior incidents

The deterministic investigator receives that same evidence and produces a complete RCA. If local inference is healthy, the LLM receives compact JSON context built from those records. The LLM report is accepted only after schema and grounding checks pass.

## Output Contracts

| Artifact | Path | Meaning |
|---|---|---|
| RCA report | `reports/<run_id>/rca_report.md` | Human-readable final incident report |
| Evidence JSONL | `reports/<run_id>/evidence.jsonl` | Append-only structured evidence records |
| Audit trail | `logs/audit_trail.jsonl` | Per-cycle backend, fallback, notification, and report metadata |
| Incident memory | `data/incidents.db` | SQLite store of prior completed incidents |
| Benchmark JSONL | `reports/benchmarks/<timestamp>.jsonl` | Per-prompt benchmark measurements |
| Benchmark summary | `reports/benchmarks/<timestamp>.md` | Markdown summary of benchmark measurements |

The audit trail is the best place to verify whether a run actually called the local LLM. It records fields such as backend health, whether the LLM was called, raw LLM response, LLM error text, fallback usage, report path, notification outcome, and evidence IDs.

## Configuration Model

`.alecto.toml` is project-local and ignored by git. `.alecto.example.toml` shows the portable default shape:

```toml
[alecto]
model_path = ""
llama_server = "llama-server"
gpu_profile = "auto"
base_url = "http://127.0.0.1:8080"
reports_dir = "reports"
logs_dir = "logs"
data_dir = "data"
```

Model discovery is intentionally local to the project:

```text
./models/**/*.gguf
```

This avoids accidentally selecting unrelated large model files elsewhere on the machine.

## Failure and Fallback Semantics

Alecto should still complete useful local monitoring when inference is unavailable.

The deterministic RCA path is used when:

- `--backend none` is passed.
- `ALECTO_BACKEND` disables inference.
- llama.cpp is not reachable.
- llama.cpp health check fails.
- the model call raises an exception.
- the LLM response is missing required sections.
- the LLM response does not reference known evidence IDs.

In all of those cases, the monitor still writes the report, evidence file, audit trail, and incident memory entry.

## Design Non-Goals

Alecto is not currently:

- a cloud LLM client
- an agent framework with tool calling
- a distributed observability platform
- a server lifecycle manager for benchmarks
- a replacement for llama.cpp
- a general model manager that searches the whole machine

Those limits are deliberate. The current architecture keeps the first useful product small: local monitor first, evidence-backed RCA second, local inference as an optional drafting layer.
