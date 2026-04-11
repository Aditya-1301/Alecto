# Plan: Local Multi-Agent System on Intel Iris Xe (XPU_Agents)

## TL;DR
Replace Ollama with llama.cpp SYCL server (direct GPU control + grammar enforcement), orchestrate via smolagents (Python, MCP-native, step-limited), and use constrained JSON decoding to force reliable tool calls from Qwen3.5:4b. Disable thinking mode for tool-calling tasks (Qwen3.5 hard switch only — no soft /think /nothink). PicoClaw noted as future addition for phone notifications and alerting. Project lives at `d:\XPU_Agents`.

---

## Phase 1: Backend — llama.cpp SYCL Server (Foundation)

### Why llama.cpp server over Ollama
- **Grammar enforcement**: llama.cpp server natively supports GBNF grammars and JSON schema constraints via `grammar` and `json_schema` body fields on `/chat/completions`. Ollama does not expose this.
- **Direct GPU control**: Fine-grained SYCL flags (`-ngl`, `-c`, `--mmap`, flash attention) for Iris Xe.
- **OpenAI-compatible API**: smolagents connects via `OpenAIServerModel` — drop-in replacement.
- **Tool calling support**: llama.cpp server has Hermes-style tool call parsing built in (same format Qwen3 uses).

### Steps
1. **Validate existing llama.cpp SYCL build** at `E:\llama-b8762-bin-win-sycl-x64`
   - Run `llama-server --version` to confirm build number (b8762)
   - Verify SYCL device detection: `set ONEAPI_DEVICE_SELECTOR=level_zero:0` then run `llama-ls-sycl-device.exe`
   
2. **Configure environment variables** (create a `start_server.bat`):
   ```
   set ONEAPI_DEVICE_SELECTOR=level_zero:0
   set ZES_ENABLE_SYSMAN=1
   set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
   set GGML_SYCL_ENABLE_FLASH_ATTENTION=1
   ```

3. **Launch llama.cpp server with optimal Iris Xe flags**:
   ```
   llama-server.exe ^
     -m <model.gguf> ^
     -ngl 99 ^
     -c 4096 ^
     --mmap ^
     -sm none ^
     --host 0.0.0.0 ^
     --port 8080 ^
     --jinja ^
     --reasoning-format deepseek
   ```
   Key flags:
   - `-ngl 99`: Offload all layers to iGPU
   - `-c 4096`: Context window (start conservative; 4096 tokens ≈ 1-2GB extra; go to 8192 only if memory allows)
   - `--mmap`: Memory-map model file to avoid double-loading
   - `--jinja`: Enable Jinja chat templates (required for Qwen3 Hermes tool calling format)
   - `--reasoning-format deepseek`: Parse `<think>` blocks for reasoning models
   - `-sm none`: Single-device mode (one iGPU)

4. **Test the server**: `curl http://localhost:8080/v1/chat/completions` with a simple prompt

### Files to create
- `d:\XPU_Agents\scripts\start_server.bat` — Server launch script
- `d:\XPU_Agents\scripts\start_server_nothink.bat` — Variant with `--override-kv tokenizer.chat_template.tool_use=...` for no-think mode

---

## Phase 2: Model Selection & Quantization

### Recommended Models (all ≤ 4B, GGUF format)

| Model | Size | Quant | VRAM Est. | Role |
|-------|------|-------|-----------|------|
| **Qwen3.5-4B** (Q4_K_M) | ~2.5 GB | Q4_K_M | ~3 GB w/ ctx | Primary agent (tool calling, reasoning) |
| **Qwen3.5-2B** (Q4_K_M) | ~1.3 GB | Q4_K_M | ~2 GB w/ ctx | Lightweight sub-agent (simple tasks) |
| **Qwen3.5-0.8B** (Q8_0) | ~0.9 GB | Q8_0 | ~1.2 GB w/ ctx | Router / classifier (quick decision-making) |

### Steps
5. **Download GGUF models** — Use HuggingFace CLI or direct download:
   - `bartowski/Qwen3.5-4B-GGUF` (Q4_K_M variant)
   - `bartowski/Qwen3.5-2B-GGUF` (Q4_K_M variant)
   - `bartowski/Qwen3.5-0.8B-GGUF` (Q8_0 variant)
   - Place in `d:\XPU_Agents\models\`
   - Note: Ollama-pulled models can be used for quick testing, but llama.cpp server needs standalone GGUF files. Ollama stores GGUFs internally in its blob store (~`%USERPROFILE%\.ollama\models\blobs\`) but they're named by hash, not model name. Easier to download GGUFs directly from HuggingFace.

6. **Benchmark each model**: Run `llama-bench.exe` with SYCL to measure:
   - Prompt processing speed (pp512)
   - Token generation speed (tg128)
   - Target: ≥15 tok/s generation for 4B model on Iris Xe

7. **Memory budget validation**: With 16GB total, budget is:
   - OS + applications: ~4 GB
   - Model weights (Q4_K_M 4B): ~2.5 GB
   - KV cache (4096 ctx): ~0.5-1 GB
   - Remaining for RAG/embeddings/apps: ~8 GB
   - If tight, drop to 2B model or reduce context to 2048

### Files to create
- `d:\XPU_Agents\scripts\benchmark.bat` — Benchmark automation

---

## Phase 3: Orchestration — smolagents

### Why smolagents over PicoClaw
- **smolagents**: Python library, `ToolCallingAgent` with JSON tool calls, `max_steps` limiter (default 20), MCP integration (`MCPClient`), planning intervals, `final_answer_checks` validators, `use_structured_outputs_internally` flag, sandboxed code execution. Directly programmable.
- **PicoClaw**: Go binary, chat-assistant oriented (Telegram/Discord/Slack), 30+ LLM providers, MCP support. But it's an end-user assistant, not a programmable orchestration framework. Less control over prompt engineering, constrained decoding, and step-by-step agent logic for custom pipelines.
- **Verdict**: smolagents gives the fine-grained control needed to "hand-hold" small models through tool calls.

### Steps
8. **Install smolagents**:
   ```
   pip install smolagents[mcp]
   ```

9. **Create the base agent configuration** connecting to llama.cpp server:
   ```python
   from smolagents import ToolCallingAgent, OpenAIServerModel
   
   model = OpenAIServerModel(
       model_id="qwen3.5-4b",
       api_base="http://localhost:8080/v1",
       api_key="not-needed",
   )
   ```

10. **Use `ToolCallingAgent`** (not `CodeAgent`) for small models:
    - `ToolCallingAgent` uses JSON-based tool calls → works with llama.cpp's structured output / grammar enforcement
    - `CodeAgent` requires the model to write valid Python → too fragile for ≤4B models
    - Set `max_steps=6` (low ceiling prevents runaway loops)
    - Set `planning_interval=None` (disable mid-run re-planning — small models can't plan well)

11. **Configure `final_answer_checks`** — validation callbacks that reject nonsensical final answers:
    ```python
    def check_answer_not_empty(answer, memory, agent):
        return answer is not None and str(answer).strip() != ""
    
    agent = ToolCallingAgent(
        tools=[...],
        model=model,
        max_steps=6,
        final_answer_checks=[check_answer_not_empty],
    )
    ```

### Files to create
- `d:\XPU_Agents\src\agent_core.py` — Base agent setup
- `d:\XPU_Agents\src\models.py` — Model configuration
- `d:\XPU_Agents\requirements.txt`

---

## Phase 4: Constrained Decoding & Reliable Tool Calls

### The Core Problem & Solution
Small models hallucinate tool call formats. The fix is **dual-layer enforcement**:
1. **Server-side**: llama.cpp grammar/JSON schema forces valid JSON structure
2. **Prompt-side**: Minimal, rigid system prompt with exact examples

### Steps
12. **Enable Hermes-style tool calling in llama.cpp server**:
    - The `--jinja` flag enables Qwen3's built-in chat template which includes Hermes tool call formatting
    - llama.cpp server's `/chat/completions` endpoint accepts a `tools` parameter (OpenAI-compatible format)
    - The server will inject tool descriptions into the prompt AND parse `<tool_call>` blocks from model output

13. **Create a GBNF grammar for tool call fallback** — If the model still produces malformed output, use a grammar file that constrains output to either a tool call JSON or a final text answer:
    ```gbnf
    root ::= tool-call | text-answer
    tool-call ::= "<tool_call>\n" json-object "\n</tool_call>"
    text-answer ::= [^\x00]+
    json-object ::= "{" ws "\"name\"" ws ":" ws string "," ws "\"arguments\"" ws ":" ws "{" (kv ("," ws kv)*)? "}" ws "}"
    ...
    ```
    This grammar file acts as a safety net — the model physically cannot produce garbled output.

14. **Craft a minimal system prompt** optimized for small models:
    - Short (under 500 tokens for tool description section)
    - ONE clear example of a tool call
    - Explicit instruction: "You MUST use a tool. Do NOT explain your reasoning. Output ONLY the tool call."
    - For Qwen3.5 specifically: disable thinking mode by passing `enable_thinking: false` in the chat template kwargs (Qwen docs explicitly warn that reasoning models may output stopword tokens inside `<think>` blocks, breaking tool call parsing)

15. **Disable thinking mode for tool-calling tasks**:
    - When using llama.cpp with Jinja templates, the Qwen3 template respects `enable_thinking` parameter
    - Send requests with `extra_body: {"chat_template_kwargs": {"enable_thinking": false}}`  
    - This prevents the model from entering `<think>` blocks and going into reasoning loops
    - **Critical Qwen3 finding**: Qwen docs state "for reasoning models like Qwen3, it is not recommended to use tool call template based on stopwords, such as ReAct, because the model may output stopwords in the thought section, potentially leading to unexpected behavior"

### Files to create
- `d:\XPU_Agents\grammars\tool_call.gbnf` — Tool call grammar
- `d:\XPU_Agents\src\prompts.py` — System prompt templates

---

## Phase 5: Tool Integration (MVP)

### Steps
16. **Build native smolagents tools first** (simpler than MCP for MVP):
    - `WebSearchTool` — Use DuckDuckGo search (no API key needed)
    - `ShellCommandTool` — Execute PowerShell commands with allowlist
    - `FileReadTool` — Read local files
    
17. **Implement the web search tool**:
    ```python
    from smolagents import Tool
    class WebSearchTool(Tool):
        name = "web_search"
        description = "Search the web using DuckDuckGo. Returns top results as text."
        inputs = {"query": {"type": "string", "description": "The search query"}}
        output_type = "string"
        def forward(self, query: str) -> str:
            # Use duckduckgo-search library
            ...
    ```

18. **Implement the shell command tool** with strict safety guardrails:
    - Allowlist of commands: `systeminfo`, `Get-Process`, `Get-Service`, `ipconfig`, `dir`, `type`, `tasklist`, `Get-NetAdapter`, `Get-Volume`
    - Blocklist patterns: `rm`, `del`, `format`, `reg`, `net user`, `Invoke-WebRequest` to untrusted URLs
    - Timeout: 10 seconds max execution time

19. **Add MCP later** (Phase 6+): Once the native tools work reliably, convert to MCP servers for modularity:
    ```python
    from smolagents import MCPClient, ToolCallingAgent
    with MCPClient(server_params) as tools:
        agent = ToolCallingAgent(tools=tools, model=model, max_steps=6)
    ```

### Files to create
- `d:\XPU_Agents\src\tools\web_search.py`
- `d:\XPU_Agents\src\tools\shell_command.py`
- `d:\XPU_Agents\src\tools\file_read.py`

---

## Phase 6: Anti-Loop & Reasoning Guardrails

### Steps
20. **`max_steps=6` hard limit** in smolagents — the agent is physically stopped after 6 steps. For simple tool tasks, 3-4 steps is typical (think → call → observe → answer).

21. **Disable thinking mode by default** for all tool-calling interactions. Only enable for complex multi-step reasoning tasks where you explicitly want the model to deliberate.

22. **Implement step callbacks** (smolagents `step_callbacks` parameter):
    ```python
    def monitor_step(step):
        # If the model called the same tool twice with the same args, force termination
        # If the model produced no tool call for 2 consecutive steps, force final_answer
        ...
    ```

23. **Sampling config — use official Qwen3.5 recommended parameters**:
    - **Non-thinking mode (tool calling)**: `temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`
    - **Non-thinking mode (reasoning tasks)**: `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`
    - `max_tokens=512` per turn (cap the model's output length — prevents runaway generation)
    - Note: Qwen3.5 docs explicitly state `presence_penalty` between 0-2 reduces endless repetitions, with 1.5 as their default for general tasks.

24. **Timeout at the HTTP level**: llama.cpp server supports `--timeout` flag. Set to 30 seconds. If the model is still generating after 30s, something is wrong.

### Files to create
- `d:\XPU_Agents\src\guardrails.py` — Step callbacks and validators

---

## Phase 7: RAG with LEANN (Stretch Goal)

### Steps
25. **Install LEANN** (requires VS2022 Build Tools + vcpkg on Windows):
    ```
    uv pip install leann
    ```

26. **Configure LEANN with local embedding model**:
    - Use `nomic-embed-text` via Ollama (keep Ollama just for embeddings if needed) or a small HuggingFace model
    - LEANN stores a pruned graph structure, recomputes embeddings on-demand → 97% storage savings vs. traditional vector DBs

27. **Create a RAG tool** for smolagents:
    ```python
    class LocalRAGTool(Tool):
        name = "search_documents"
        description = "Search local documents for relevant information."
        inputs = {"query": {"type": "string", "description": "What to search for"}}
        output_type = "string"
        def forward(self, query: str) -> str:
            # Query LEANN index, return top-k chunks
            ...
    ```

28. **Index target documents**: PDF, MD, TXT files from a designated `d:\XPU_Agents\data\` folder

### Files to create
- `d:\XPU_Agents\src\tools\rag.py`
- `d:\XPU_Agents\data\` — Document store

---

## Project Structure

```
d:\XPU_Agents\
├── models\                     # GGUF model files
│   ├── qwen3.5-4b-q4_k_m.gguf
│   ├── qwen3.5-2b-q4_k_m.gguf
│   └── qwen3.5-0.8b-q8_0.gguf
├── grammars\                   # GBNF grammar files
│   └── tool_call.gbnf
├── scripts\                    # Shell scripts
│   ├── start_server.bat
│   ├── start_server_nothink.bat
│   └── benchmark.bat
├── src\                        # Python source
│   ├── agent_core.py           # Main agent orchestration
│   ├── models.py               # Model configuration
│   ├── prompts.py              # System prompt templates
│   ├── guardrails.py           # Anti-loop callbacks
│   └── tools\
│       ├── web_search.py
│       ├── shell_command.py
│       ├── file_read.py
│       └── rag.py
├── data\                       # Documents for RAG
├── requirements.txt
├── prompt.md                   # (existing)
└── README.md
```

---

## Relevant Files & References

- `E:\llama-b8762-bin-win-sycl-x64\` — Existing llama.cpp SYCL binaries; use `llama-server.exe`, `llama-bench.exe`, `llama-ls-sycl-device.exe`
- `D:\ML_on_XPU\` — Existing PyTorch XPU setup (not needed for MVP; reserve for fine-tuning later)
- llama.cpp grammars — GBNF format for constrained decoding, JSON schema to GBNF auto-conversion via `json_schema` body field
- Qwen3 function calling — Hermes-style `<tool_call>` blocks; `enable_thinking: false` to disable reasoning; Qwen-Agent canonical template
- smolagents — `ToolCallingAgent` with `max_steps`, `final_answer_checks`, `step_callbacks`, `MCPClient`

---

## Verification

1. **Backend**: Run `llama-server.exe` with Qwen3.5-4B GGUF, send a `/v1/chat/completions` request with `tools` parameter, verify parsed tool call response
2. **Grammar enforcement**: Send a request with `json_schema` body field, verify the output is valid JSON conforming to schema
3. **Tool calling end-to-end**: Run smolagents `ToolCallingAgent` with `WebSearchTool`, task: "What is the weather in New York?" — verify it calls the tool and returns a result (not a hallucinated answer)
4. **Anti-loop**: Run a task that would normally cause looping (e.g., "Monitor CPU usage every 5 minutes"), verify the agent completes within `max_steps` and doesn't hang
5. **Thinking mode disabled**: Send tool-calling request, verify no `<think>` blocks in output
6. **Memory budget**: Monitor RAM usage with Task Manager during inference — total should stay under 12 GB (leaving 4 GB for OS)

---

## Decisions & Scope

- **IN scope**: Backend setup, smolagents orchestration, tool calling, web search, shell commands, anti-loop guardrails, basic RAG
- **OUT of scope (MVP)**: PyTorch (IPEX) inference (reserved for fine-tuning), multi-modal, code generation agents, production MCP servers
- **FUTURE scope**: PicoClaw as notification/alerting layer (phone notifications via Telegram/Discord when scripts finish, anomalies detected, or resources low) — can layer on top of smolagents since both support OpenAI-compatible APIs
- **Decision**: Replace Ollama with llama.cpp server (user confirmed); keep Ollama only if needed for embedding models
- **Decision**: Use `ToolCallingAgent` not `CodeAgent` (small models can't reliably write Python)
- **Decision**: Disable thinking mode for tool calls via hard switch `enable_thinking: false` (Qwen3.5 does NOT support soft /think /nothink toggle — hard switch only)
- **Decision**: smolagents for MVP orchestration, PicoClaw for future alerting layer
- **Decision**: Use official Qwen3.5 sampling params (temperature=0.7, not 0.3)
- **Assumption**: GGUF models from bartowski or official Qwen HF repos will work with llama.cpp b8762

## Further Considerations

1. **Qwen3.5-4B vs alternatives**: If Qwen3.5-4B still underperforms on tool calling even with grammars, consider testing `Phi-4-mini-instruct` (3.8B, strong instruction following) or `Llama-3.2-3B-Instruct` as fallback models — same GGUF pipeline applies.
2. **Dual-model strategy**: Use the 0.8B model as a fast "router" to classify whether a query needs tool use or direct answer, then dispatch to the 4B model for tool execution. This keeps latency low for simple queries.
3. **llama.cpp server multi-model**: llama.cpp server supports `--model-alias` and swapping models. For true multi-agent, consider running two server instances on different ports (one for 4B, one for 2B) — memory will be tight but feasible if only one does heavy inference at a time.
4. **PicoClaw alerting layer**: Once smolagents pipeline is stable, PicoClaw can sit alongside it as a notification gateway — monitoring agent outputs and sending alerts to Telegram/Discord/phone when: scripts complete or fail, resources drop below thresholds, anomalous outputs detected. PicoClaw natively supports Ollama and OpenAI-compatible APIs, so it can tap into the same llama.cpp server.
