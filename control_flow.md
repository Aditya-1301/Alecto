# Control Flow

## Launcher Flow (Windows)

```text
xpu.bat
  -> parse mode: server | monitor | help
  -> setup TDR and SYCL env
  -> if server: run llama-server in foreground
  -> if monitor:
       - start llama-server in background
       - wait for /health
       - run python -m src.agent_core monitor ...
       - stop llama-server on monitor exit
```

## Launcher Flow (Linux/WSL)

```text
xpu.sh
  -> parse mode: server | monitor | help
  -> if server: run llama-server in foreground
  -> if monitor:
       - start llama-server in background
       - wait for /health
       - run python -m src.agent_core monitor ...
       - stop llama-server on monitor exit
```

## Python Entry Flow

```text
python -m src.agent_core [args]
  -> parse monitor-only args
  -> choose monitoring target:
       --launch <cmd...>  or  --pid <pid>  or  --name <process-substring>
  -> configure ProcessMonitor
  -> run monitor loop
```

## Monitor Loop

```text
ProcessMonitor.run()
  -> poll process state (cpu, rss, children, connections)
  -> poll logs (error/warning/tests)
  -> poll storage state
  -> EventDetector.detect(...)
  -> on_poll callback (dashboard refresh)
  -> on_events callback if events exist
  -> repeat until process exits or monitor is stopped
```

## Event Handling Flow

```text
on_events(events, state, log_summary, storage)
  -> determine highest severity and event context
  -> build observation payload
  -> execute llm-mode strategy
```

LLM strategy behavior:

- local: check local backend health, run monitor agent with local model, and use deterministic fallback if local is unavailable or call fails.
- local-then-gemini: try local first, then Gemini if local fails and a Gemini key exists, else use deterministic fallback.
- deterministic: skip LLM calls entirely and write report plus notification directly.

## Tool Call Flow

```text
build_monitor_agent(...)
  -> tools:
       - write_report
       - send_notification
  -> ToolCallingAgent with MONITOR_SYSTEM_PROMPT
```

Expected agent action order:

1. write_report
2. send_notification

## Fallback Flow

```text
deterministic fallback
  -> write markdown report to reports/
  -> send ntfy notification
  -> continue monitor lifecycle
```

## Audit Flow

```text
each event cycle
  -> create correlation id
  -> record state snapshot + hash
  -> record events + severity
  -> record llm/tool/fallback outcomes
  -> append JSONL line to logs/audit_trail.jsonl
```

## Outcome Types

Common outcomes after process exit:

- SUCCESS: clean exit, no critical anomalies
- PARTIAL: exit 0 with warnings or missing outputs
- WARNING: mid-run anomaly detected
- CRITICAL: crash, OOM, disk-full, or unrecoverable failure
