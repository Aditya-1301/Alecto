#!/usr/bin/env bash
# ============================================================
#  XPU_Agents — unified launcher (Linux / macOS / WSL)
#  Place: project root  (XPU_Agents/xpu.sh)
#
#  Usage:
#    ./xpu.sh                     Show help
#    ./xpu.sh server              Start server only (foreground)
#    ./xpu.sh server --think      Server with thinking mode enabled
#    ./xpu.sh monitor [args...]   Start server + monitoring dashboard
#
#  Extra flags forwarded to monitor:
#    --llm-mode local|local-then-gemini|deterministic
#
#  Configuration (edit these paths for your system):
#    LLAMA_SERVER  — path to the llama-server binary
#    MODEL         — path to the GGUF model file
#
#  Acceleration:
#    By default this script passes -ngl 99 to offload all layers
#    to GPU.  For Vulkan (AMD/Intel): no extra env vars needed.
#    For ROCm (AMD):   export HSA_OVERRIDE_GFX_VERSION before running.
#    For SYCL (Intel): source /opt/intel/oneapi/setvars.sh first.
#    For CPU-only:     set NGL=0 below.
# ============================================================

set -euo pipefail

# ── Configurable paths ───────────────────────────────────────
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Path to the llama-server binary.  Override with env var or edit here.
: "${LLAMA_SERVER:=${PROJECT}/llama.cpp/build/bin/llama-server}"

# Path to the GGUF model to load.
: "${MODEL:=${PROJECT}/models/hf/Qwen3.5-2B-Q4_K_M.gguf}"

# Number of layers to offload to GPU (99 = all).  0 = CPU only.
: "${NGL:=99}"

# ── Derived paths ────────────────────────────────────────────
LOGS_DIR="${PROJECT}/logs"
# Use a separate log file from xpu.bat to avoid WSL/Windows file-lock conflicts.
export SERVER_LOG="${LOGS_DIR}/server-linux.log"

# ── Linux-specific venv ───────────────────────────────────────
# The Windows .venv (Scripts/*.exe) is not usable in WSL/Linux.
# Point uv at a separate Linux venv so the two environments coexist.
export UV_PROJECT_ENVIRONMENT="${PROJECT}/.venv-linux"
if [[ ! -f "${UV_PROJECT_ENVIRONMENT}/bin/python" ]]; then
    echo "  Creating Linux virtual environment (.venv-linux) ..."
    uv sync --project "${PROJECT}"
    echo "  Done."
    echo ""
fi

# Export for Python auto-restart support
export LLAMA_SERVER
export MODEL
export NGL

# ── Pre-flight checks ────────────────────────────────────────
if [[ ! -f "${LLAMA_SERVER}" ]]; then
    echo ""
    echo "  ERROR: llama-server binary not found."
    echo "  Expected: ${LLAMA_SERVER}"
    echo ""
    echo "  Build llama.cpp or set the LLAMA_SERVER environment variable:"
    echo "    export LLAMA_SERVER=/path/to/llama-server"
    echo "    ./xpu.sh"
    echo ""
    exit 1
fi

if [[ ! -f "${MODEL}" ]]; then
    echo ""
    echo "  ERROR: Model file not found."
    echo "  Expected: ${MODEL}"
    echo ""
    echo "  Download a GGUF model, e.g.:"
    echo "    bash ${PROJECT}/scripts/download_models.sh"
    echo "  Or set MODEL= before running:"
    echo "    MODEL=/path/to/model.gguf ./xpu.sh"
    echo ""
    exit 1
fi

mkdir -p "${LOGS_DIR}"

# ── Parse subcommand ─────────────────────────────────────────
MODE="help"
if [[ "${1:-}" == "server"  ]]; then MODE="server";  shift; fi
if [[ "${1:-}" == "monitor" ]]; then MODE="monitor"; shift; fi

# ── Parse --think flag and collect remaining args ────────────
THINK_FLAG=""
PY_ARGS=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--think" ]]; then
        THINK_FLAG="1"
    else
        PY_ARGS+=("$1")
    fi
    shift
done

# ── Reasoning flag ───────────────────────────────────────────
if [[ -n "${THINK_FLAG}" ]]; then
    export REASONING=""
else
    export REASONING="--reasoning-format none"
fi

# ── Help mode ─────────────────────────────────────────────────
if [[ "${MODE}" == "help" ]]; then
    echo ""
    echo "  XPU_Agents - local monitoring and telemetry CLI"
    echo ""
    echo "  Usage:"
    echo "    ./xpu.sh server                   Start llama-server (foreground)"
    echo "    ./xpu.sh server --think           Server with thinking mode"
    echo "    ./xpu.sh monitor [args...]        Start server + monitoring dashboard"
    echo ""
    echo "  Monitor example:"
    echo "    ./xpu.sh monitor --launch python my_script.py --interval 5"
    echo "    ./xpu.sh monitor --pid 1234 --log output.log --keyword ERROR"
    echo ""
    echo "  Direct monitor CLI:"
    echo "    python -m src.agent_core --launch python script.py"
    echo "    python -m src.agent_core --pid 1234"
    echo "    python -m src.agent_core --name train.py"
    echo ""
    exit 0
fi

# ── Server-only mode (foreground) ────────────────────────────
if [[ "${MODE}" == "server" ]]; then
    echo "  Starting XPU_Agents server (press Ctrl+C to stop)..."
    echo "  Model  : ${MODEL}"
    echo "  Context: 65536 tokens   Flash-attention: ON"
    if [[ -n "${THINK_FLAG}" ]]; then
        echo "  Thinking: ON"
    else
        echo "  Thinking: OFF"
    fi
    echo ""
    GPU_FLAGS=()
    if [[ "${NGL}" -gt 0 ]]; then
        GPU_FLAGS=(-sm none -mg 0)
    fi
    exec "${LLAMA_SERVER}" \
        -m "${MODEL}" -ngl "${NGL}" -c 65536 -np 1 \
        --flash-attn on --no-warmup \
        --no-cache-prompt --cache-reuse 0 \
        -ctk q8_0 -ctv q8_0 \
        --mmap "${GPU_FLAGS[@]}" \
        --host 0.0.0.0 --port 8080 \
        --jinja ${REASONING} --timeout 120
fi

# ── Monitor mode: start server in background ─────────────────
# Kill any stale server from a previous session
pkill -f "llama-server" 2>/dev/null || true
sleep 1

echo "  Starting XPU_Agents server in background..."
echo "  Server log: ${SERVER_LOG}"
echo ""

{
    echo ""
    echo "====== XPU_Agents server start $(date) [monitor mode] ======"
    echo "  Model   : ${MODEL}"
    echo "  Context : 65536 tokens"
    if [[ -n "${THINK_FLAG}" ]]; then
        echo "  Thinking: ON"
    else
        echo "  Thinking: OFF"
    fi
    echo ""
} >> "${SERVER_LOG}"

BG_GPU_FLAGS=()
if [[ "${NGL}" -gt 0 ]]; then
    BG_GPU_FLAGS=(-sm none -mg 0)
fi
"${LLAMA_SERVER}" \
    -m "${MODEL}" -ngl "${NGL}" -c 65536 -np 1 \
    --flash-attn on --no-warmup \
    --no-cache-prompt --cache-reuse 0 \
    -ctk q8_0 -ctv q8_0 \
    --mmap "${BG_GPU_FLAGS[@]}" \
    --host 0.0.0.0 --port 8080 \
    --jinja ${REASONING} --timeout 120 \
    >> "${SERVER_LOG}" 2>&1 &

SERVER_PID=$!

# ── Poll /health until server is ready ───────────────────────
echo "  Waiting for server to be ready..."
WAIT_COUNT=0
while true; do
    WAIT_COUNT=$((WAIT_COUNT + 1))

    if [[ ${WAIT_COUNT} -gt 90 ]]; then
        echo ""
        echo "  ERROR: Server did not become ready within 3 minutes."
        echo "  Last server output:"
        echo "  ─────────────────────────────────────────────────────────"
        tail -30 "${SERVER_LOG}" 2>/dev/null || echo "  (no log file found)"
        echo "  ─────────────────────────────────────────────────────────"
        echo "  Full log: ${SERVER_LOG}"
        echo ""
        echo "  Launching client anyway (it will report an error if server is unreachable)."
        break
    fi

    # Check every ~20s whether the server process already exited
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo ""
        echo "  ERROR: llama-server has already exited. Check the log:"
        echo "  ─────────────────────────────────────────────────────────"
        tail -30 "${SERVER_LOG}" 2>/dev/null || echo "  (no log file found)"
        echo "  ─────────────────────────────────────────────────────────"
        echo "  Full log: ${SERVER_LOG}"
        exit 1
    fi

    if curl -sf --max-time 1 http://127.0.0.1:8080/health >/dev/null 2>&1; then
        echo "  Server ready."
        break
    fi
    sleep 2
done

# ── Launch monitor ─────────────────────────────────────────────
cd "${PROJECT}"
uv run --project "${PROJECT}" python -m src.agent_core monitor "${PY_ARGS[@]}"

# ── Clean up server ──────────────────────────────────────────
kill "${SERVER_PID}" 2>/dev/null || true
