# Challenges Encountered

A living document of real errors, dead ends, and working solutions encountered while building XPU_Agents. Exists so future sessions don't repeat the same debugging. Each entry includes what was tried, why it failed, and what ultimately worked.

---

## 1. smolagents API — `system_prompt` → `instructions`

### What broke
`ToolCallingAgent` was constructed with `system_prompt=TOOL_CALL_SYSTEM_PROMPT`. The agent silently ignored the prompt — or raised a `TypeError` on newer smolagents.

### Why
smolagents ≥ 1.15 renamed the constructor parameter from `system_prompt` to `instructions`. The old parameter name is no longer accepted.

### Fix
```python
# Before
agent = ToolCallingAgent(..., system_prompt=TOOL_CALL_SYSTEM_PROMPT)
# After
agent = ToolCallingAgent(..., instructions=TOOL_CALL_SYSTEM_PROMPT)
```

### File
`src/agent_core.py`

---

## 2. smolagents API — `ActionStep.tool_name` → `ActionStep.tool_calls`

### What broke
`LoopDetector.__call__` read `step.tool_name` (a string) to detect repeated calls. After upgrading smolagents, `step.tool_name` was `None` on every step even when tools were called, so the loop detector either missed loops or incorrectly incremented `_no_action_count`.

### Why
smolagents ≥ 1.15 replaced the single `tool_name: str` attribute on `ActionStep` with a `tool_calls: list[ToolCall]` attribute holding all calls for a step. The old attribute was removed.

### Fix
`LoopDetector` now reads `step.tool_calls` (list) first and falls back to `step.tool_name` for backwards compatibility:

```python
tool_calls = getattr(step, "tool_calls", None) or []
tool_name = getattr(step, "tool_name", None)
```

Additionally, `step.is_final_answer` must be checked before incrementing `_no_action_count`, because the final answer step also has no tool call.

### File
`src/guardrails.py`

---

## 3. Ollama HTTP 400 — Content Array Format

### What broke
Every `OllamaModel.generate()` call to `POST /api/chat` returned HTTP 400 with no body.

### Why
smolagents builds messages in the OpenAI multi-modal style where `content` is an array:

```json
{"role": "user", "content": [{"type": "text", "text": "Hello"}]}
```

Ollama's `/api/chat` endpoint requires `content` to be a plain string, not an array. It rejects the array format outright.

### Fix
`_flatten_content()` was added inside `OllamaModel.generate()` to convert content arrays to newline-joined strings before the request is sent:

```python
def _flatten_content(msg: dict) -> dict:
    content = msg.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        msg = {**msg, "content": "\n".join(parts)}
    return msg
```

### File
`src/models.py`

---

## 4. smolagents API — `check_answer_not_empty` arity mismatch

### What broke
The agent reached a valid final answer but crashed before returning it:

```
TypeError: check_answer_not_empty() takes 1 positional argument but 2 were given
```

This happened at the end of a clean run, after the answer was generated.

### Why
smolagents calls functions in `final_answer_checks` with two positional arguments: `(answer, memory)`. The original function signature was `check_answer_not_empty(answer)` — only one argument.

The smolagents source passes `memory` as a positional parameter, not keyword, so default arguments with `*args` are required.

### Fix
```python
# Before
def check_answer_not_empty(answer):
    return answer is not None and str(answer).strip() != ""

# After
def check_answer_not_empty(answer, memory=None, agent=None):
    return answer is not None and str(answer).strip() != ""
```

`agent=None` is also included to handle any future API version that adds a third parameter.

### File
`src/guardrails.py`

---

## 5. `duckduckgo_search` → `ddgs` Package Rename

### What broke
```
ModuleNotFoundError: No module named 'duckduckgo_search'
```

### Why
The `duckduckgo-search` PyPI package was renamed to `ddgs` starting from version 7. The old package name still exists on PyPI but is a stub that does not install the module. Importing `from duckduckgo_search import DDGS` fails.

### Fix
```python
# pyproject.toml (dependency)
# Before: "duckduckgo-search>=6.0"
# After:  "ddgs>=9.13.0"

# src/tools/web_search.py (import)
# Before: from duckduckgo_search import DDGS
# After:  from ddgs import DDGS
```

### File
`src/tools/web_search.py`, `pyproject.toml`

---

## 6. Ollama GGUF Incompatibility with llama.cpp

### Problem
When using Ollama-extracted GGUFs with upstream llama.cpp SYCL, two distinct errors occurred:

**Error 1 — Metadata mismatch at load time:**
```
GGUF error: key 'qwen35.rope.dimension_sections' has type arr[i32,3], expected arr[i32,4]
```
Ollama uses a patched version of llama.cpp that writes `arr[i32,3]` for this metadata key. Upstream llama.cpp expects `arr[i32,4]`.

**Error 2 — Missing tensors at inference time:**
```
llama_model_load: error loading model: create_tensor: tensor 'blk.0.ssm_dt.bias' not found
```
Ollama's internal model format uses different tensor names for the state-space model layers.

### What was tried
A Python script (`scripts/patch_gguf.py`) was written to read the GGUF file, locate the `qwen35.rope.dimension_sections` array, and rewrite it with the correct padding. This fixed Error 1. Error 2 is a fundamental tensor naming difference that cannot be fixed by metadata patching — the tensors themselves are absent.

### Resolution
**Do not use Ollama-extracted GGUFs with llama.cpp SYCL.** There is no way to fix Error 2 without actually having the original tensor weights in the correct naming scheme.

Use `lmstudio-community` GGUFs from HuggingFace instead. These are built directly by the llama.cpp project with correct tensor names and metadata:

```powershell
uv run --project d:\XPU_Agents hf download lmstudio-community/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --local-dir d:\XPU_Agents\models\hf
```

### File
`scripts/patch_gguf.py` (kept as reference), `README.md`

---

## 7. llama.cpp SYCL — Thinking Mode Leaking Into Tool Calls

### Problem
Without `--reasoning-format none`, the Qwen3.5 model prefixes its tool call JSON with `<think>...</think>` blocks. The llama.cpp server outputs these tokens as part of the `content` or interleaved with `tool_calls`, which breaks smolagents' JSON parser.

### Root cause
Qwen3.5 is trained with thinking mode on by default. The thinking mode must be turned off at two levels:
1. **Chat template level** — via `extra_body: {chat_template_kwargs: {enable_thinking: false}}` in the API request. This changes which Jinja template branch is used.
2. **Server level** — via `--reasoning-format none` in the llama-server launch flags. This strips `<think>` tokens from the output stream.

Only setting one but not both results in partial suppression or leakage depending on the request.

### Fix
`start_server_nothink.bat` uses `--reasoning-format none`. The `get_model()` function for `llamacpp` backend always passes `extra_body={"chat_template_kwargs": {"enable_thinking": false}}`.

### Files
`scripts/start_server_nothink.bat`, `src/models.py`

---

## 8. Git Index Lock — Stuck Processes

### Problem
`git add` hung indefinitely, then left a stale `.git/index.lock` file. Subsequent git commands failed with:

```
fatal: Unable to create 'D:/XPU_Agents/.git/index.lock': File exists
```

### Root cause
Two `git.exe` processes (invoked from a previous terminal session) were still running and had the lock open. The PowerShell terminal had already exited but the background git processes were orphaned.

### Fix
```powershell
# Find stuck git processes
Get-Process | Where-Object { $_.Name -eq 'git' }

# Kill them
Stop-Process -Id <PID1> -Force
Stop-Process -Id <PID2> -Force

# Remove stale lock
Remove-Item .git\index.lock -Force

# Verify clean
git status
```

### Prevention
When running `git add` from an agent or automated terminal, always use `git add -A` without chaining to ensure the process completes before the shell exits. Avoid running multiple git commands in the same pipeline call.

---

## 9. Qwen3.5 `build_agent()` — `model_size` Was Not Wired Through

### Problem
Running the agent with `--model-size 0.8b` had no effect. The agent always used the default 2B model.

### Root cause
`build_agent()` called `get_model()` with no arguments, ignoring whatever was passed in:

```python
def build_agent(model_size: str | None = None) -> ToolCallingAgent:
    model = get_model()  # Bug: model_size never passed
```

### Fix
```python
def build_agent(model_size: str | None = None) -> ToolCallingAgent:
    model = get_model() if model_size is None else get_model(model_size=model_size)
```

### File
`src/agent_core.py`

---

## 10. SYCL JIT Compilation — First-Start Delay

### Symptom
On the first run of `llama-server.exe` with SYCL, the server appears to hang for 1–5 minutes before printing the `listening` line. No obvious error output.

### Explanation
SYCL programs compile GPU kernels at runtime on first launch (JIT compilation). For the 0.8B model there are ~25 kernel variants to compile; for the 2B model ~40. This is a one-time cost per device.

### Resolution
Wait. The compiled kernels are cached on disk after the first run. Subsequent starts are fast (~5–10 seconds). Do not kill the process thinking it has frozen.

To pre-warm the cache deliberately, add `SYCL_CACHE_PERSISTENT=1` to the environment before the first run.

---

## 11. `GGML_SYCL_FORCE_MMQ` — Applied But No Measurable Effect

### What was tried
Based on hints from llama.cpp GitHub issues, `GGML_SYCL_FORCE_MMQ=1` was set to force the matrix-multiply quantised (MMQ) kernel path instead of dequantise-then-GEMM. This was expected to improve throughput for Q4_K_M models on Iris Xe.

### Result
No measurable change in tokens/second on Iris Xe (< 2% difference). The Iris Xe EU count is low enough that the MMQ kernel overhead negates the memory bandwidth saving.

### Verdict
Not worth including in the default BAT script. Can be experimented with on higher-EU Arc discrete GPU; ignore for Iris Xe iGPU.

---

## 12. `UR_RESULT_ERROR_DEVICE_LOST` — SYCL Crash During Inference on Iris Xe

### What broke
The llama.cpp SYCL server would crash mid-inference (often after 100+ successful requests) with:
```
ggml_backend_sycl_buffer_set_tensor: error: caught exception in memcpy
UR_RESULT_ERROR_DEVICE_LOST (20)
```
The crash occurred during KV cache checkpoint processing at `ggml_backend_sycl_buffer_set_tensor`, causing the server to die and the TUI to report "Backend unavailable (HTTP 503)". Context was set to 2048 at the time.

### Root Cause
**Three overlapping issues:**

1. **Windows TDR (Timeout Detection and Recovery)** — The default `TdrDelay` is only **2 seconds**. When the Iris Xe iGPU (which is much slower than discrete GPUs) takes longer than 2 s on a single GPU dispatch (e.g., a large KV cache operation as context fills up), Windows kills the GPU operation and resets the device. This produces the `DEVICE_LOST` error. See: [Microsoft TDR docs](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys).

2. **Level Zero immediate command lists** — The default `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS` setting can cause instability on some Intel iGPU driver versions. Disabling them forces batched submission which is more reliable.

3. **KV cache memory pressure** — Without flash attention, KV cache memory scales quadratically with context size. At higher context sizes, memory pressure increases the likelihood of triggering both TDR and allocation failures.

### GitHub References
- [llama.cpp #11812](https://github.com/ggml-org/llama.cpp/issues/11812) — Same error on Intel UHD 770 iGPU, Intel contributor confirmed GPU memory exhaustion.
- [llama.cpp #19994](https://github.com/ggml-org/llama.cpp/issues/19994) — Same memcpy error, again confirmed as insufficient memory.
- [llama.cpp #9612](https://github.com/ggml-org/llama.cpp/issues/9612) — SYCL crash on Iris Xe, `--no-warmup` workaround, and shader cache clearing helped.

### Fix (multi-pronged)

**1. Increase Windows TDR timeout (most impactful — do this first):**
Run `scripts\fix_tdr.bat` as Administrator, then reboot.
Sets `TdrDelay=60` and `TdrDdiDelay=60` in the registry.

> **Important**: `TdrDelay` is read by the GPU driver at initialization time.
> Writing to the registry while the driver is loaded has **no effect on the running session**.
> The change only takes effect after the display driver reinitializes (i.e., after a reboot).
> The session-scope watcher in `xpu.bat` intentionally writes the value so it persists across
> reboots only if the user hasn't already run `fix_tdr.bat`; it does NOT protect the current
> session before that reboot. **Run `fix_tdr.bat` + reboot once to make TDR=60 permanent.**

**2. SYCL environment variables (added to BAT scripts):**
```batch
set SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=0
set SYCL_CACHE_PERSISTENT=1
```

**3. Server flags updated:**
```
--flash-attn on    # Flash attention — O(1) KV memory, critical for large ctx
-c 65536           # Context window (--flash-attn makes this feasible on iGPU)
--no-warmup        # Skip warmup run that can trigger TDR on iGPU
-ctk q8_0          # Quantized KV cache key — halves transfer vs f16
-ctv q8_0          # Quantized KV cache value
```

**4. BAT syntax fix:** `-ctk q8_0 -ctv q8_0` was on a single line with `^` continuation. When the server crashed, the BAT interpreter would show `-ctv is not recognized` because the crash interrupted mid-line. Now each flag is on its own `^`-continued line.

### Files
- `scripts/fix_tdr.bat` — Set TDR timeout persistently (run once as admin + reboot)
