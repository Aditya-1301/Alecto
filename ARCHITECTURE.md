# Architecture & System Design

## Overview

XPU_Agents is a local, offline-capable multi-agent AI pipeline. It is designed to be self-contained on a Windows laptop with an Intel Iris Xe iGPU. The primary design constraints are:

- **No cloud API keys** — everything runs locally
- **Small models, wide compatibility** — Qwen3.5 0.8B–4B GGUF fits in iGPU shared memory
- **Thinking mode disabled** — Qwen3.5's internal `<think>` chain-of-thought is suppressed for tool-calling tasks so the model outputs structured JSON calls directly instead of prose reasoning
- **Switchable backends** — A `XPUAGENTS_BACKEND` environment variable toggles between Ollama (easy) and llama.cpp SYCL (fast)

---

## High-Level Dataflow

```
User task (CLI string)
        │
        ▼
  agent_core.py → build_agent()
        │
        ▼
  ToolCallingAgent (smolagents)
     │    │    │
     │    │    └── step_callbacks → LoopDetector (guardrails.py)
     │    └──── final_answer_checks → check_answer_not_empty (guardrails.py)
     │
     ▼ model call
  get_model() (models.py)
     │
     ├── XPUAGENTS_BACKEND=ollama  → OllamaModel → POST /api/chat (localhost:11434)
     └── XPUAGENTS_BACKEND=llamacpp → OpenAIServerModel → POST /v1/chat/completions (localhost:8080)
                                                                    │
                                                                    ▼
                                                           llama.cpp SYCL server
                                                           (Qwen3.5 GGUF on Iris Xe)

     each model call can request tool use →
        ├── WebSearchTool      → DuckDuckGo via ddgs
        ├── ShellCommandTool   → PowerShell subprocess (allowlist-sandboxed)
        ├── FileReadTool       → local file read (path-sandboxed)
        ├── SandboxWriteTool   → create/overwrite files in sandbox/
        ├── SandboxDeleteTool  → delete files in sandbox/
        └── SandboxExecuteTool → run .py/.ps1/.bat scripts from sandbox/
                                        │
                                        ▼
                               Observation fed back → next model call
                                        │
                                        ▼
                               final_answer(answer) → check_answer_not_empty
                                        │
                                        ▼
                                  str result → stdout
```

---

## File-by-File Reference

### `src/agent_core.py`

**Purpose:** The main entry point and agent factory.

`build_agent(model_size)` creates a `ToolCallingAgent` with:
- The three tools registered
- The `LoopDetector` as a step callback
- `check_answer_not_empty` as the final answer validator
- `max_steps=6` — the agent is allowed at most 6 tool calls before being forced to give a final answer
- `planning_interval=None` — planning mode disabled; direct tool calling only

`run_once()` is a thin wrapper around `agent.run(task)` that returns a string.

`interactive()` is a simple REPL loop for multi-turn agent sessions.

`main()` parses CLI arguments (`task`, `--interactive`, `--model-size`) and dispatches to the above.

**Why `ToolCallingAgent` and not `CodeAgent`?**
`CodeAgent` generates Python code and executes it, which presents significant security risks for local execution. `ToolCallingAgent` uses structured JSON tool calls — the model picks a tool by name and provides arguments, so the surface area is narrow and explicitly controlled.

---

### `src/models.py`

**Purpose:** Wraps the local inference servers behind a smolagents-compatible interface.

**`OllamaModel`** (subclass of `OpenAIServerModel`)

Ollama exposes an OpenAI-compatible `/v1/chat/completions` endpoint but its native `/api/chat` endpoint is required for the `think=false` parameter. Passing `think=false` via `/api/chat` is the only reliable way to disable Qwen3.5's internal chain-of-thought mode in Ollama. The subclass:

1. Calls `_prepare_completion_kwargs` from the parent to reuse smolagents' message cleaning and tool schema generation.
2. Flattens `content` arrays to plain strings via `_flatten_content()`. smolagents produces OpenAI-style multi-modal content arrays even for text-only messages. Ollama's `/api/chat` rejects these with HTTP 400.
3. Converts Ollama `tool_calls` format back to OpenAI format so smolagents can parse the response.
4. Returns a `ChatMessage` with `TokenUsage` populated from Ollama's `prompt_eval_count` / `eval_count`.

**`get_model()`**

Factory function that reads `XPUAGENTS_BACKEND` and returns the appropriate model object:
- `ollama` → `OllamaModel` pointing at `localhost:11434/api/chat`
- `llamacpp` → `LlamaCppModel` → POST /v1/chat/completions (localhost:8080)

`LlamaCppModel` uses manual XML-format tool calling (injects tool descriptions as a system message and parses `<tool_call>` XML from output) to avoid llama.cpp's grammar sampler crashing on the Qwen3.5 `<think>` prefix.

For llama.cpp, thinking is disabled at the chat template level via `enable_thinking: false`.

**`TOOL_CALLING_PARAMS` / `REASONING_PARAMS`**

Qwen3.5 uses non-default sampling. The official recommended parameters for non-thinking tool-calling mode are `temperature=0.7, top_p=0.8, presence_penalty=1.5`. These are applied globally when constructing the model.

**`LLAMACPP_GGUF_NAMES`**

The model ID sent to the llama.cpp OpenAI endpoint must exactly match the filename of the loaded GGUF, not a friendly name. This dict maps the `model_size` string to the expected filename.

---

### `src/prompts.py`

**Purpose:** Stores system prompt templates.

**`TOOL_CALL_SYSTEM_PROMPT`** — Used by the primary `ToolCallingAgent`. Deliberately minimal (< 100 tokens). Small models have limited context and including long system prompts degrades tool call accuracy. The prompt enforces four rules:
- Use tools when a tool can answer (prevents the model hallucinating instead of searching)
- One tool call per turn (prevents multi-call confusion in smaller models)
- No reasoning prose before a tool call (reduces `<think>` leakage)
- Direct answer if no tool is relevant

**`ROUTER_SYSTEM_PROMPT`** — Not yet wired in. Intended for a future router agent that classifies tasks before dispatching to specialised sub-agents (SEARCH, SHELL, FILE, RAG, DIRECT). The router would use the 0.8B model for speed.

---

### `src/guardrails.py`

**Purpose:** Prevents runaway agent loops and validates final output quality.

**`check_answer_not_empty(answer, memory=None, agent=None)`**

A final answer check registered with `ToolCallingAgent(final_answer_checks=[...])`. smolagents calls it with `(answer, memory)` — the `memory` and `agent` parameters are optional to maintain compatibility across API versions. Returns `True` if the answer is non-empty and non-whitespace.

**`LoopDetector`** (step callback)

Registered with `ToolCallingAgent(step_callbacks=[...])`. Receives every `ActionStep` after it completes. Raises `StopIteration` (which smolagents catches and converts to a graceful forced stop) in two situations:

1. **Identical consecutive tool calls** — if the model calls the same tool with the same arguments `max_identical` times in a row, the agent is stuck. `max_identical=2` by default.
2. **No action** — if the model generates a step with no tool call and no final answer for `max_no_action` consecutive steps. `max_no_action=2` by default.

The callback checks `step.tool_calls` (list, smolagents ≥ 1.15) and falls back to `step.tool_name` (string, older API) for backwards compatibility.

---

### `src/tools/web_search.py`

**Purpose:** DuckDuckGo web search. No API key required.

Uses the `ddgs` package (the successor to `duckduckgo-search` — the old package was renamed). Returns the top 5 results as markdown-formatted text with title, URL, and body snippet. The agent model is given all 5 results as a single observation string.

---

### `src/tools/shell_command.py`

**Purpose:** Read-only PowerShell command execution with safety guardrails.

Two layers of protection:

1. **Allowlist** (`ALLOWED_COMMANDS`) — only an explicit set of read-only PowerShell cmdlets and Windows commands can be executed. Anything not in the list is blocked before any subprocess is spawned.
2. **Blocklist** (`BLOCKED_PATTERNS`) — regardless of the command name, a regex scan rejects patterns like `rm`, `del`, `Remove-Item`, `Invoke-Expression`, `Set-Content`, `Out-File`, etc.

Output is capped at 4000 characters to avoid flooding the context window. Timeout is 15 seconds.

**Why PowerShell instead of cmd?** PowerShell returns richer structured output and the target hardware runs Windows. The `powershell -NoProfile` invocation skips the user profile for faster startup and a clean environment.

---

### `src/tools/file_read.py`

**Purpose:** Reads local files, path-sandboxed to the project directory.

`ALLOWED_ROOTS` restricts access to `data/`, `src/`, and `sandbox/` under the project root (derived from `__file__` at runtime). Any path that does not resolve to one of these roots (including path traversal attempts like `../../Windows/System32`) is rejected.

Read is capped at 50 000 bytes with a truncation notice. Encoding errors are replaced rather than raised.

---

### `src/tools/sandbox.py`

**Purpose:** File CRUD and script execution within a sandboxed directory (`sandbox/`).

- **SandboxWriteTool** — create/overwrite files (100 KB limit, subdirectories auto-created)
- **SandboxDeleteTool** — delete files
- **SandboxExecuteTool** — run `.py`, `.ps1`, or `.bat` scripts (30 s timeout)

All paths are resolved and validated to prevent escaping the sandbox root. `SANDBOX_ROOT` is derived from `__file__` (portable). Scripts execute with CWD set to the sandbox directory.

---

### `src/tui.py`

**Purpose:** Rich terminal UI for interactive agent sessions.

Uses `prompt_toolkit` for input with history and `rich` for styled output (Markdown, panels, spinners). Supports slash commands (`/help`, `/model`, `/backend`, `/clear`, `/exit`) and `@file` references to inline file contents into the prompt. Creates a fresh agent per message (no conversation memory by design). Web search is disabled by default in TUI mode.

---

### `src/web_ui.py`

**Purpose:** Gradio web UI for agent interaction.

Provides a chat interface with model/backend selection, web search toggle, and sandbox toggle. Displays per-run metrics (tokens, tok/s, wall time). Agent state resets per message. Launched via `--web` flag or `xpu web`.

---

### `scripts/start_server_nothink.bat`

**Purpose:** Launch the llama.cpp SYCL inference server with `reasoning-format none` (thinking disabled).

Sets the mandatory Level Zero / SYCL environment variables:
- `ONEAPI_DEVICE_SELECTOR=level_zero:0` — selects device index 0 (the Intel GPU)
- `ZES_ENABLE_SYSMAN=1` — enables GPU stats (power, temperature) via the Sysman API
- `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` — required for allocations larger than the default 4 GB limit on iGPU shared memory

Key llama.cpp server flags:
- `-ngl 99` — offload all layers to GPU. On Iris Xe this means all model tensors go into shared VRAM.
- `-c 8192` — 8k context window. Safe for the 2B model; reduce to 4096 if OOM.
- `--mmap` — memory-map the GGUF file. Avoids double-loading the weights.
- `-sm none` — single-device mode (no tensor-parallel split).
- `-mg 0` — main GPU index 0.
- `--jinja` — enables Jinja chat templates, required for Qwen3.5's Hermes-format tool calling.
- `--reasoning-format none` — hides `<think>` tokens from the output. Without this, thinking tokens leak into the model response and break tool call JSON parsing.
- `--timeout 120` — 2-minute timeout per request (long inference on Iris Xe for complex tasks).

---

### `scripts/patch_gguf.py`

**Purpose:** DEPRECATED — deleted. See `CHALLENGES.md` for historical context.

---

### `xpu.bat`

**Purpose:** Unified launcher — starts the llama.cpp server + TUI/web UI with session-scoped TDR management.

Modes: `xpu` (TUI), `xpu web` (Gradio), `xpu server` (server only), `xpu server --think` (thinking mode).

**Session-scoped TDR management:** Windows TDR (GPU timeout) has no per-process scope. `xpu.bat` approximates session scoping by launching an elevated PowerShell watcher (`scripts/tdr_watcher.ps1`) that:
1. Raises TdrDelay from 2 s → 60 s on startup (single UAC prompt)
2. Monitors a heartbeat file (`.tdr_heartbeat`) touched every 10 s by the main process
3. Restores TDR to Windows default when the main script exits (`.tdr_done` signal)
4. Auto-restores if heartbeat goes stale for 60 s (crash/force-close safety net)
5. Absolute cap of 6 hours per session

Documents the two incompatibilities between Ollama-extracted Qwen3.5 GGUFs and upstream llama.cpp:
1. `qwen35.rope.dimension_sections` has `arr[i32,3]` instead of the expected `arr[i32,4]`. This script patched that metadata field.
2. SSM tensor names differ (no `blk.0.ssm_dt.bias`). This is not fixable by metadata patching — the tensors are genuinely absent.

The recommended solution is to skip Ollama GGUFs entirely and use HuggingFace `lmstudio-community` GGUFs, which are built directly by the llama.cpp project.

---

## Tech Stack Decisions

### smolagents

Chosen over LangChain, LlamaIndex, and AutoGen for several reasons:

- **Minimal overhead** — smolagents adds very little latency between LLM calls. It does not build elaborate chains or graphs, just a step loop with callbacks.
- **MCP-native** — `smolagents[mcp]` is bundled in `pyproject.toml`. When MCP tooling is added the `MCPClient` integrates directly.
- **`ToolCallingAgent` vs `CodeAgent`** — `ToolCallingAgent` restricts the model to JSON tool calls via an explicit schema. `CodeAgent` allows arbitrary Python code execution which is unsafe on a local machine.
- **API stability** — smolagents ≥ 1.15 uses `ActionStep.tool_calls` (list) rather than the older `tool_name` (string). The `LoopDetector` handles both.

### Qwen3.5 (model family)

- Strong tool-calling accuracy at small sizes (0.8B–2B)
- First-class thinking mode with a hard off-switch (`enable_thinking: false`) unlike models that only have a soft hint
- Q4_K_M quantisation retains ~97–98% of quality at half the memory footprint
- Excellent JSON instruction following even at 0.8B

### llama.cpp SYCL

Intel's iGPU does not have a CUDA driver. The two viable options are **OpenCL** (llama.cpp `-DGGML_OPENCL=ON`) and **SYCL** (`-DGGML_SYCL=ON`). SYCL via Level Zero is the officially supported Intel path and achieves substantially better throughput on Iris Xe. The pre-built `win-sycl-x64` releases eliminate the need to compile.

### Ollama as a fallback / development backend

Ollama is used for fast iteration without needing the SYCL server running. It auto-manages model downloads, GPU memory, and quantisation. The `OllamaModel` subclass bridges Ollama's native `/api/chat` with the smolagents interface. The trade-off is that Ollama's model format is fork-derived and not compatible with upstream llama.cpp GGUFs.

### ddgs (DuckDuckGo Search)

Web search without an API key. The original `duckduckgo-search` package was renamed to `ddgs` in version 7+. The import was updated to `from ddgs import DDGS`.

### uv (package manager)

Chosen over pip/conda for its speed and lockfile-first approach. `uv sync` is a single command that creates the venv and installs all pinned dependencies from `uv.lock`. Compatible with `pyproject.toml` PEP 517/518 projects.

---

## Security Architecture

| Layer | Mechanism |
|---|---|
| Shell execution | Allowlist + blocklist double filter before any subprocess.run call |
| File access | Path sandbox — resolved absolute path must be under `data/`, `src/`, or `sandbox/` |
| Sandbox | Isolated directory with path traversal prevention; write size cap (100 KB); script timeout (30 s) |
| Final answer | `check_answer_not_empty` rejects silent failures |
| Loop prevention | `LoopDetector` halts repeated or stalled steps via `StopIteration` |
| Model input | All tool outputs are capped before being put into the context window |
| Inference | Entirely local — no network calls except to localhost inference servers and DuckDuckGo |
| GPU timeout | Session-scoped TDR management with heartbeat-based orphan detection |

---

## Planned Extensions

| Feature | Notes |
|---|---|
| **RAG** | `VectorSearchTool` backed by ChromaDB + `all-MiniLM-L6-v2`, documents in `data/` |
| **MCP** | `MCPClient` from `smolagents[mcp]` — already in dependencies |
| **Router agent** | Use `ROUTER_SYSTEM_PROMPT` (already in `prompts.py`) to classify tasks before dispatch |
| **Phone alerts** | PicoClaw integration for push notifications on long-running completions |
