# Architecture

## Overview

XPU_Agents is a local process monitoring, observability, and telemetry system.
It is designed to run on a Windows machine with Intel Iris Xe and a local
llama.cpp server, with deterministic fallback when no LLM is available.

Primary goals:

- Monitor long-running jobs with low operational friction
- Detect meaningful runtime events from process state, logs, and storage
- Produce actionable reports and notifications
- Prefer reliability over feature breadth

## Product Scope

The runtime is monitor-only.

- No chat UI
- No web chat app
- No Ollama backend
- No dynamic local model switching in normal flow

Supported LLM modes:

- local: llama.cpp only
- local-then-gemini: llama.cpp first, Gemini fallback if configured
- deterministic: no LLM calls, always deterministic report and notification

## Runtime Topology

```text
User CLI command
  -> src.agent_core (monitor mode only)
    -> ProcessMonitor (attach or launch)
      -> poll process state (cpu, memory, children, network)
      -> analyze logs and storage
      -> EventDetector emits typed events
        -> monitor callback in agent_core
          -> LLM strategy (local -> optional gemini -> deterministic)
          -> write_report tool
          -> send_notification tool
          -> audit trail JSONL
```

## Main Components

### src/agent_core.py

Orchestrates monitor execution and fallback behavior.

- Parses monitor-only CLI arguments
- Builds monitor agent with report and notification tools
- Runs attach or launch workflow
- Handles fallback chain and backend health checks
- Writes deterministic fallback report/notification when needed

### src/monitor.py

Process monitoring engine.

- Attach to PID or process name, or launch command and monitor child process
- Poll process metrics at interval
- Track child processes and network activity
- Integrate log and storage analyzers
- Emit event batches through callbacks

### src/event_detector.py

Event classification and severity assignment.

Examples:

- process exited (success, partial, or failure)
- log error or test failure
- memory leak trend
- storage threshold and write-rate spike
- unexpected subprocess spawn

### src/tools/report.py

Writes markdown reports to configured reports directory.

- Sanitizes process names for safe report paths
- Persists concise event-focused summaries

### src/tools/notification.py

Sends push notifications (ntfy-compatible).

- Supports priority by explicit value or status mapping
- Captures last HTTP metadata for audit use
- Includes rate limiting to avoid alert spam

### src/audit.py

End-to-end audit logging and event coalescing.

- JSONL records with correlation IDs
- Serialized state snapshot and state hash
- LLM/tool actions and outcomes
- Backend restart/fallback metadata

### src/dashboard.py

Live terminal dashboard for monitor sessions.

- Process health and runtime metrics
- Recent events and status
- Agent activity counters

## Reliability Principles

- Deterministic fallback always available
- LLM unavailability never blocks report generation
- Backend health check before LLM use
- Optional local server restart attempt
- Event coalescing and notification rate limiting to reduce noise

## Backend Policy

Supported backends:

- llamacpp
- gemini (optional)

Unsupported backend:

- ollama

## Launchers

### xpu.bat (Windows)

- server mode: run llama-server in foreground
- monitor mode: run server in background and start monitor CLI
- includes session-scoped TDR flow and SYCL environment setup

### xpu.sh (Linux/WSL)

- mirrors server and monitor behavior
- monitor mode starts server, waits for health, runs monitor CLI, cleans up

## Observability Outputs

- reports/*.md: human-readable event reports
- logs/audit_trail.jsonl: structured audit records
- logs/agent_trace_*.jsonl: step traces from agent/tool execution

## Testing Surface

Unit and integration coverage is monitor-focused.

- monitor orchestration and parsing
- model/backend behavior
- event detector behavior
- deterministic monitor smoke runs with workload scripts

## Summary

The system is intentionally narrow: monitor processes, detect meaningful events,
and produce dependable reports and alerts with graceful degradation.
