# XPU_Agents

A local multi-agent AI system that runs entirely on-device using an Intel Iris Xe iGPU (or any compatible Intel Arc/Xe GPU). No cloud API keys required. The stack uses **smolagents** for agent orchestration, **Qwen3.5** for the LLM, and either **Ollama** (easy, CPU/GPU) or **llama.cpp SYCL** (fast, full GPU) as the inference backend.

---

## Compatible Hardware

The project targets the Intel Iris Xe integrated graphics / Intel Arc discrete GPU family. Any device with one of the following will work:

| Hardware | Notes |
|---|---|
| Intel Iris Xe (integrated, 12th/13th gen Core) | Tested. 0.8B ~9 tok/s, 2B ~5 tok/s |
| Intel Arc A-series (A580, A770 etc.) | Should work — more VRAM means larger models |
| Intel Arc B-series (B580 etc.) | Should work — more VRAM means larger models |
| Intel Core Ultra (Meteor Lake, Arrow Lake) | Should work |

The minimum requirement alongside the GPU is **~16 GB system RAM** when running the iGPU (shared memory path).

---

## Prerequisites

### 1. Intel oneAPI Base Toolkit (required for SYCL GPU inference)

Download and install the free Intel oneAPI Base Toolkit. Only the DPC++/C++ Compiler and Level Zero runtime components are needed.

https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html

After install, the key runtime DLLs will be under `C:\Program Files (x86)\Intel\oneAPI\`. The llama.cpp SYCL binary ships with its own copies so you mainly need this for the Level Zero driver.

### 2. Intel GPU Driver

Ensure the latest Intel Arc/Iris Xe driver is installed. Use Intel's Arc Control app or download from:

https://www.intel.com/content/www/us/en/download/785597/intel-arc-iris-xe-graphics-windows.html

### 3. Python 3.11+

Download from https://www.python.org/downloads/ (3.11 or 3.12 recommended).

### 4. uv (Python package manager)

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 5. Git

Download from https://git-scm.com/download/win.

### 6. Ollama (for the easy CPU/GPU backend)

Download from https://ollama.com. After installing:

```powershell
ollama pull qwen3.5:0.8b
ollama pull qwen3.5:2b
```

---

## Project Setup

### Clone and install

```powershell
git clone <repo-url> d:\XPU_Agents
cd d:\XPU_Agents
uv sync
```

`uv sync` reads `pyproject.toml` and creates `.venv` with all dependencies automatically.

---

## Backend 1 — Ollama (Easy, Recommended for first-time setup)

Ollama handles model management and GPU offloading automatically. It is slower than the native SYCL path but requires no manual setup beyond installing Ollama and pulling models.

**Start Ollama** (it runs as a background service after install, or launch manually):

```powershell
ollama serve
```

**Run the agent:**

```powershell
$env:XPUAGENTS_BACKEND = "ollama"
uv run --project d:\XPU_Agents --directory d:\XPU_Agents python -m src.agent_core --model-size 0.8b "Search the web for the price of Intel Arc B580"
```

Available model sizes for `--model-size`: `0.8b`, `2b`

For an interactive session:

```powershell
uv run --project d:\XPU_Agents --directory d:\XPU_Agents python -m src.agent_core --interactive --model-size 2b
```

---

## Backend 2 — llama.cpp SYCL (Fast, Full GPU)

This backend offloads all model layers to the Intel GPU via SYCL/Level Zero. It requires separate GGUF model files and a compatible llama.cpp binary.

### Step 1 — Get the llama.cpp SYCL binary

Download the pre-built Windows SYCL binary from the llama.cpp GitHub releases:

https://github.com/ggml-org/llama.cpp/releases

Look for a release named `llama-bXXXX-bin-win-sycl-x64.zip`. Extract it to a permanent location, e.g. `E:\llama-b8763-bin-win-sycl-x64`.

> **Important:** Use llama.cpp build **b8763 or later**. Earlier builds have known issues with Iris Xe layer offloading.

### Step 2 — Download HuggingFace GGUFs

**Do not** use GGUFs extracted from Ollama. Ollama uses a fork of llama.cpp with different tensor names that are incompatible with upstream llama.cpp. Use the `lmstudio-community` HuggingFace repository instead:

```powershell
# 0.8B model (~528 MB)
uv run --project d:\XPU_Agents hf download lmstudio-community/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_K_M.gguf --local-dir d:\XPU_Agents\models\hf

# 2B model (~1.27 GB)
uv run --project d:\XPU_Agents hf download lmstudio-community/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --local-dir d:\XPU_Agents\models\hf

# 4B model (~2.5 GB, optional)
uv run --project d:\XPU_Agents hf download lmstudio-community/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir d:\XPU_Agents\models\hf
```

### Step 3 — Update paths in the BAT scripts

Open `scripts\start_server_nothink.bat` and verify two variables at the top:

```bat
set LLAMA_BIN=E:\llama-b8763-bin-win-sycl-x64
set MODEL=d:\XPU_Agents\models\hf\Qwen3.5-2B-Q4_K_M.gguf
```

Adjust if you extracted the binary or cloned the repo to different paths.

### Step 4 — Start the llama.cpp server

```powershell
.\scripts\start_server_nothink.bat
```

Wait for the server to print `listening` (first startup includes SYCL JIT compilation — allow 1–3 minutes). Subsequent starts use the JIT cache and are fast.

You can optionally pass a model path as the first argument:

```powershell
.\scripts\start_server_nothink.bat "d:\XPU_Agents\models\hf\Qwen3.5-0.8B-Q4_K_M.gguf"
```

### Step 5 — Run the agent against llama.cpp

```powershell
$env:XPUAGENTS_BACKEND = "llamacpp"
uv run --project d:\XPU_Agents --directory d:\XPU_Agents python -m src.agent_core --model-size 2b "What Python version is installed?"
```

---

## Environment Variables

| Variable | Values | Default | Effect |
|---|---|---|---|
| `XPUAGENTS_BACKEND` | `ollama`, `llamacpp` | `ollama` | Selects inference backend |
| `ONEAPI_DEVICE_SELECTOR` | `level_zero:0` | unset | Required for SYCL GPU selection |
| `ZES_ENABLE_SYSMAN` | `1` | unset | Enables Sysman API for GPU monitoring |
| `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS` | `1` | unset | Allows larger allocations on iGPU shared memory |
| `SYCL_CACHE_PERSISTENT` | `1` | unset | Persists JIT kernel cache (faster subsequent starts) |

The SYCL variables are set automatically inside the BAT scripts. Only `XPUAGENTS_BACKEND` needs setting in your shell session.

---

## Benchmarked Performance (Iris Xe, 16 GB shared memory)

| Model | Backend | Layers on GPU | Decode (tok/s) | Prefill (tok/s) |
|---|---|---|---|---|
| Qwen3.5-0.8B Q4_K_M | llama.cpp SYCL b8763 | 25/25 | ~8.6 | ~53 |
| Qwen3.5-2B Q4_K_M | llama.cpp SYCL b8763 | all | ~5 | ~30 (est.) |
| Qwen3.5-0.8B | Ollama (CPU+iGPU) | partial | ~4–6 | ~15–20 |

---

## Project Layout

```
d:\XPU_Agents\
├── src/
│   ├── agent_core.py       # Main entry point and agent builder
│   ├── models.py           # Ollama and llama.cpp model wrappers
│   ├── prompts.py          # System prompt templates
│   ├── guardrails.py       # Anti-loop callbacks and answer validators
│   └── tools/
│       ├── web_search.py   # DuckDuckGo search (no API key)
│       ├── shell_command.py # Sandboxed read-only shell commands
│       └── file_read.py    # Sandboxed local file reader
├── scripts/
│   ├── start_server_nothink.bat  # llama.cpp SYCL server (thinking off)
│   ├── start_server.bat          # llama.cpp SYCL server (thinking on)
│   ├── benchmark.bat             # llama-bench SYCL benchmark runner
│   └── patch_gguf.py             # DEPRECATED — Ollama GGUF patcher (reference only)
├── models/
│   └── hf/                 # HuggingFace GGUF files go here (gitignored)
├── grammars/
│   └── tool_call.gbnf      # GBNF grammar for constrained tool-call JSON
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Troubleshooting

**`ollama: command not found` or connection refused**
Ensure Ollama is running: `ollama serve` in a separate terminal.

**`llama-server.exe` exits immediately with no output**
Check that the `.bat` file paths are correct and the GGUF file exists at the specified location.

**SYCL JIT compilation hangs for >5 minutes**
This is normal on the very first run only. The compiled kernels are cached. Kill and restart if it truly hangs.

**`ggml_sycl: no SYCL device found`**
Ensure `ONEAPI_DEVICE_SELECTOR=level_zero:0` is set, and the Intel GPU driver is up to date.

**`missing tensor blk.0.ssm_dt.bias`** when using Ollama-extracted GGUFs
Use the HuggingFace `lmstudio-community` GGUFs instead. See `scripts/patch_gguf.py` for why Ollama GGUFs are incompatible.

**Agent gives empty answers / loop detected**
The `LoopDetector` guardrail triggers when the model calls the same tool twice with identical arguments or takes no action for two consecutive steps. Try a more specific task phrasing or switch to the 2B model.
