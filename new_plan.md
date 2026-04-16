# Detailed Roadmap (Current Monitor Build)

## Phase A: Runtime Integrity

A1. Maintain monitor-only entry paths and backward-compatible `monitor` prefix handling.

A2. Maintain backend contract: local llama.cpp primary, Gemini optional fallback, deterministic path always available, Ollama unsupported.

A3. Maintain event classification quality for success, partial, warning, and critical outcomes.

## Phase B: Reliability and Observability

B1. Ensure report generation and monitor completion even when LLM paths fail.

B2. Ensure monitor completion even when notification delivery fails.

B3. Keep audit records complete per event cycle (correlation id, state snapshot/hash, tool outcomes, fallback markers).

B4. Keep alert noise under control via coalescing, rate limiting, and child-process allowlisting.

## Phase C: Documentation Hygiene

C1. Keep runtime-facing docs synchronized: `README.md`, `ARCHITECTURE.md`, `control_flow.md`, `CHALLENGES.md`, `plan.md`, and `new_plan.md`.

C2. After architecture edits, immediately update docs and run diagnostics plus smoke checks.

## Phase D: Validation Workflow

D1. Fast deterministic smoke test:

```powershell
uv run python -m src.agent_core --llm-mode deterministic --ntfy-server http://127.0.0.1:9 --reports-dir reports/smoke --interval 0.5 --launch python tests/workloads/clean_success.py
```

Pass criteria: command exits successfully; report appears under `reports/smoke/`; ntfy failure does not abort run.

D2. Monitor-focused tests:

```powershell
uv run python -m pytest tests/test_monitor.py -q
uv run python -m pytest tests/test_agent_core.py -q
uv run python -m pytest tests/test_audit.py -q
```

D3. Integration tests are run when local llama.cpp and optional Gemini key are available.

## Current Priority

1. Keep docs and runtime behavior aligned.

2. Keep deterministic fallback robust.

3. Keep smoke-test command passing in default local setups.
