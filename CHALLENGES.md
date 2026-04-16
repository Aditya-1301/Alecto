# Challenges (Current Monitor Build)

This document tracks active monitor-specific challenges and the current handling in this repository.

## Local LLM Availability

- Challenge: Local llama.cpp may be unavailable at startup or become unreachable mid-run.
- Impact: Event analysis can fail when alerts are most needed.
- Current handling:
- Health-check before local LLM invocation.
- Attempt backend restart when local backend is down.
- Use Gemini fallback when configured (`local-then-gemini`).
- Use deterministic report + notification fallback when LLM paths are unavailable.
- Relevant files:
- `src/agent_core.py`
- `src/models.py`

## Name-Based Attach False Positives

- Challenge: `--name` attach can accidentally match monitor process command lines.
- Impact: Monitor may attach to the wrong process.
- Current handling:
- Skip current monitor PID during name-based process lookup.
- Ignore monitor CLI invocation patterns.
- Relevant files:
- `src/monitor.py`

## Subprocess Alert Noise

- Challenge: Legitimate workloads often spawn many child processes.
- Impact: Repeated `SUBPROCESS_SPAWNED` warnings can cause alert fatigue.
- Current handling:
- Support case-insensitive child allowlist via `--allow-child-name`.
- Support wildcard bypass via `--allow-any-child`.
- Relevant files:
- `src/event_detector.py`
- `src/monitor.py`

## Exit Classification Requires Log Context

- Challenge: Exit code 0 can still hide significant test failures or error logs.
- Impact: Exit-code-only logic would classify some failures as success.
- Current handling:
- Track cumulative log errors and test failures across polls.
- Include cumulative counters during final exit classification.
- Relevant files:
- `src/event_detector.py`

## Notification Delivery Reliability

- Challenge: Notification delivery can fail intermittently (network/server/topic issues).
- Impact: Critical alerts may be missed without traceability.
- Current handling:
- Persist notification status and response details in audit records.
- Keep deterministic reporting path independent from notification success.
- Apply rate limiting for duplicate alert suppression.
- Relevant files:
- `src/tools/notification.py`
- `src/audit.py`

## Documentation Drift

- Challenge: Docs can drift after architecture and CLI changes.
- Impact: Incorrect commands and misleading backend assumptions.
- Current handling:
- Keep runtime-facing docs synchronized with monitor-only behavior.
- Validate docs using diagnostics/lint checks after edits.
- Relevant files:
- `README.md`
- `ARCHITECTURE.md`
- `control_flow.md`
- `plan.md`
- `new_plan.md`

## Operational Note

For historical pre-monitor implementation details, use repository history (`git log` and `git show`) rather than this file.
