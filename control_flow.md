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

## LLM Report Generation Flow

```text
_generate_report_text(model, observation)
  -> model.generate_text(MONITOR_SYSTEM_PROMPT, observation)
  -> returns raw text with ===REPORT=== / ===NOTIFICATION=== / ===END=== delimiters

_parse_llm_output(raw_text)
  -> extracts (report_body, notification_brief) or (None, None)
```

The LLM is used for single-call text generation only (no agent, no tools, no multi-step loop).
Report writing and notification sending are handled by Python functions directly.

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
