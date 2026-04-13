## Entry Point: xpu.bat

```
xpu.bat
│
├── 1. PREFLIGHT CHECKS
│   ├── Verify llama-server.exe exists (E:\llama-b8763-bin-win-sycl-x64\)
│   └── Verify model GGUF exists (models/hf/Qwen3.5-2B-Q4_K_M.gguf)
│
├── 2. PARSE SUBCOMMAND  →  MODE = tui | web | server
│   └── Strips --think, collects remaining flags into PY_ARGS
│
├── 3. TDR MANAGEMENT (GPU timeout)
│   ├── Launches scripts/tdr_watcher.ps1 elevated (UAC prompt)
│   │   └── Writes .tdr_set sentinel, raises TdrDelay registry key to 60s
│   └── Starts background PowerShell heartbeat → .tdr_heartbeat every 10s
│
├── 4. SYCL ENVIRONMENT (Intel XPU)
│   └── Sets ONEAPI_DEVICE_SELECTOR, ZES_ENABLE_SYSMAN, etc.
│
├── 5. LAUNCH llama-server.exe  (background, logs → logs/server.log)
│   └── Flags: -ngl 99 (full GPU offload), -c 65536 ctx, flash-attn on
│       --jinja --reasoning-format none (thinking OFF by default)
│
├── 6. HEALTH POLL LOOP
│   └── Polls http://127.0.0.1:8080/health every 2s, up to 2 minutes
│
├── 7. LAUNCH PYTHON CLIENT (blocks until user exits)
│   └── uv run python -m src.agent_core --tui [PY_ARGS]
│
└── 8. RESTORE TDR  (on exit, writes .tdr_done sentinel)
```

---

## Python Entry: agent_core.py → `main()`

```
agent_core.main()
├── argparse: --tui / --web / --interactive / --model-size / --backend / --profile / ...
│
├── if --web:
│   └── src/web_ui.py → create_ui() → Gradio demo.launch()
│
├── if --tui (DEFAULT):
│   └── src/tui.py → run_tui(model_size, backend, web_search, sandbox, profile)
│
└── else (one-shot or --interactive):
    ├── build_agent(...)
    └── run_once(agent, task)  OR  interactive(agent)  [REPL]
```

---

## TUI Loop: tui.py → `run_tui()`

```
run_tui()
│
├── TUIState (dataclass): backend, model_size, web_search, sandbox, profile
├── _print_header(state)     ← rich Panel with model/backend/feature info
├── _make_prompt_fn()        ← prompt_toolkit with arrow-key history (or plain input())
│
└── MAIN LOOP  (each iteration = one user message)
    │
    ├── get_input()      ← user types at "❯" prompt
    │
    ├── /command?  →  _handle_command(raw, state)
    │   └── Mutates TUIState in-place (/model, /backend, /websearch, /sandbox, etc.)
    │
    ├── @file refs?  →  _expand_file_refs(raw)
    │   └── Globs files, reads up to 32KB each, prepends as context block to task string
    │
    ├── check_backend_health(state.backend, model_id)
    │   └── src/models.py → HTTP GET to Ollama or llama.cpp /health
    │
    ├── build_agent(...)          ← FRESH AGENT every query
    │   └── (see below)
    │
    ├── _patch_model_spinner(agent.model)
    │   └── Monkey-patches model.generate() to show "⠋ Step N — thinking…" spinner
    │
    ├── agent.run(task)           ← smolagents ToolCallingAgent loop
    │   └── (see below)
    │
    └── Display final answer in Rich Panel + metrics (tok/s, tokens, wall time)
```

---

## Agent Construction: `agent_core.build_agent()`

```
build_agent(model_size, backend, profile, enable_web_search, enable_sandbox, ...)
│
├── src/models.py → get_model(model_size, backend)
│   ├── backend="ollama"  → OllamaModel(model_id)   ← hits http://localhost:11434/api/chat
│   └── backend="llamacpp"→ LlamaCppModel(model_id)  ← hits http://localhost:8080/v1/chat/completions
│
├── TOOLS assembled based on profile:
│   ├── "default":    WebSearchTool? + ShellCommandTool + FileReadTool + Sandbox?
│   ├── "sysadmin":   ShellCommandTool + FileReadTool
│   ├── "developer":  ShellCommandTool + FileReadTool + SandboxWrite/Delete/Execute
│   └── "researcher": WebSearchTool + FileReadTool + SandboxWrite/Delete
│
├── GUARDRAILS (step callbacks):
│   ├── LoopDetector   ← raises AgentError if same tool called 2x identically
│   └── StepCollector  ← records steps + writes logs/agent_trace_<ts>.jsonl
│
└── smolagents.ToolCallingAgent(
        tools, model,
        instructions=TOOL_CALL_SYSTEM_PROMPT,  ← src/prompts.py
        max_steps=10,
        final_answer_checks=[check_answer_not_empty],
        step_callbacks=[LoopDetector, StepCollector, TUIStepRenderer],
    )
```

---

## Agent Run Loop: `agent.run(task)` (smolagents internals + callbacks)

```
agent.run(task)
│
└── STEP LOOP (up to 10 steps):
    │
    ├── 1. model.generate(messages)
    │   │
    │   ├── OllamaModel.generate()
    │   │   ├── _prepare_completion_kwargs() (from OpenAIServerModel parent)
    │   │   ├── _flatten_content() (multi-part → plain string for Ollama)
    │   │   ├── POST http://localhost:11434/api/chat
    │   │   │   body: {model, messages, stream:false, think:false, tools, options}
    │   │   └── Returns ChatMessage (content + tool_calls + TokenUsage)
    │   │
    │   └── LlamaCppModel.generate()
    │       ├── if Qwen3.5: _generate_qwen_xml()
    │       │   ├── Injects custom XML tool-call system message (Jinja template format)
    │       │   ├── POST http://localhost:8080/v1/chat/completions (no tools= in body)
    │       │   └── _parse_xml_tool_calls() parses <tool_call>...</tool_call> from response
    │       └── if LFM2.5: _generate_native()
    │           └── POST with tools= in body (grammar-constrained JSON)
    │
    ├── 2. step_callbacks fire (LoopDetector, StepCollector, TUIStepRenderer)
    │   ├── LoopDetector   → abort if repeated identical call
    │   ├── StepCollector  → append to .steps list + write JSONL trace
    │   └── TUIStepRenderer→ Rich Panel: "Tool call: <name>\n  arg=value"
    │
    ├── 3. TOOL DISPATCH (if model returned a tool_call):
    │   │
    │   ├── WebSearchTool.forward(query)
    │   │   └── DDGS().text(query, max_results=5) → formatted markdown string
    │   │
    │   ├── ShellCommandTool.forward(command)
    │   │   ├── _normalize_command() strips any powershell wrapper
    │   │   ├── BLOCKED_PATTERNS regex check → reject dangerous commands
    │   │   ├── allowlist check → first word must be in ALLOWED_COMMANDS
    │   │   └── subprocess.run(["powershell", "-NonInteractive", "-Command", cmd], timeout=15)
    │   │
    │   ├── FileReadTool.forward(path)
    │   │   ├── os.path.normpath(abspath(path)) → sandbox check vs ALLOWED_ROOTS
    │   │   └── Read up to 50KB (head + tail if large)
    │   │
    │   └── Sandbox tools (SandboxWriteTool / SandboxDeleteTool / SandboxExecuteTool)
    │       ├── _resolve_sandbox_path() → reject absolute or traversal paths
    │       ├── SandboxWriteTool  → path.write_text(content) in sandbox/
    │       ├── SandboxDeleteTool → path.unlink()
    │       └── SandboxExecuteTool→ subprocess.run(["python"/"powershell", script], timeout=30)
    │
    ├── 4. Tool result appended to message history as "tool" role
    │
    └── 5. final_answer_checks=[check_answer_not_empty]
        └── Reject empty/whitespace-only answers → force another step
```

---

## Data Flow Summary

```
User keystroke
    → prompt_toolkit / stdin
    → [optional @file expansion → file bytes → context string]
    → TUIState config
    → build_agent() → OllamaModel or LlamaCppModel object + Tool objects
    → agent.run(task)
        ↕ HTTP JSON (POST /api/chat or /v1/chat/completions)
    llama-server.exe   ← GGUF model on Intel iGPU via SYCL/Level Zero
        ↕
    ChatMessage (content, tool_calls, token counts, timings)
        ↓
    Tool execution (subprocess / HTTP / file I/O)
        ↓
    Observation string → next message in context window
        ↓  (loop up to 10 steps)
    Final answer string
        → Rich Panel on terminal
        → logs/agent_trace_<timestamp>.jsonl  (StepCollector)
```

---

**Key architectural points:**
- A **fresh agent is built for every query** — no cross-turn state in the agent itself; only `TUIState` persists across turns (model/backend settings)
- The **llama-server.exe** (llama.cpp SYCL build) is the actual inference engine, running as a separate process over a local HTTP API; both Ollama and llama.cpp backends communicate with it this way
- **Two different tool-calling protocols** are handled: Ollama uses JSON natively; llama.cpp uses either XML-tagged output (Qwen3.5) or grammar-constrained JSON (LFM2.5)
- All tool calls go through **security sandboxing**: allowlists for shell commands, path-boundary checks for file operations