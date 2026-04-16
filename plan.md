# Plan (Current): Monitor-Only XPU_Agents

## Objective

Keep XPU_Agents focused on local process monitoring, event detection, reporting, and notification delivery with deterministic fallback reliability.

## Scope

In scope: attach or launch monitoring from CLI; classify runtime events from process, logs, and storage; generate reports and notifications; use `local`, `local-then-gemini`, and `deterministic` modes.

Out of scope: chat UI flows, web UI flows, and Ollama runtime backend support.

## Status Snapshot

Completed: monitor-only CLI path, fallback chain, audit trail, event coalescing, optional dashboard, and launcher monitor/server/help behavior.

In progress: documentation consistency and smoke validation after doc updates.

Pending: full monitor-focused test sweep and follow-up fixes where required.

## Execution Steps

1. Keep runtime behavior monitor-only.

2. Keep unsupported backends explicitly documented as unsupported.

3. Keep launcher help text and examples aligned with actual CLI arguments.

4. Keep runtime-facing docs synchronized (`README.md`, `ARCHITECTURE.md`, `control_flow.md`, `CHALLENGES.md`, `plan.md`, `new_plan.md`).

5. Run deterministic smoke validation after documentation edits.

6. Run monitor-focused tests and resolve regressions.

## Validation Command

```powershell
uv run python -m src.agent_core --llm-mode deterministic --ntfy-server http://127.0.0.1:9 --reports-dir reports/smoke --interval 0.5 --launch python tests/workloads/clean_success.py
```

Expected behavior: monitor exits cleanly; a markdown report is produced under `reports/smoke/`; ntfy test endpoint failure does not crash the monitor.
