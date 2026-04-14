#!/usr/bin/env bash
# ============================================================
#  Build llama.cpp (CPU backend) inside WSL / Linux
#
#  Usage:
#    bash scripts/build_llamacpp.sh
#
#  What it does:
#    1. git clone --depth 1 llama.cpp into PROJECT_ROOT/llama.cpp
#       (skips clone if the directory already exists)
#    2. cmake configure + build llama-server with all available cores
#    3. Confirms the binary location expected by xpu.sh:
#         PROJECT_ROOT/llama.cpp/build/bin/llama-server
#
#  GPU notes (WSL2):
#    /dev/dri/ is typically absent in WSL2 on Intel Iris Xe, so Vulkan
#    is unavailable from Linux.  Set NGL=0 in xpu.sh (already the default
#    fallback) to run fully on CPU.  For GPU acceleration on Intel Arc/Xe
#    use the Windows path (xpu.bat + SYCL binary).
#
#  Requires: git, cmake, build-essential (g++)
# ============================================================

set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${PROJECT}/llama.cpp"
BUILD_DIR="${LLAMA_DIR}/build"
BINARY="${BUILD_DIR}/bin/llama-server"

# ── Dependency check ─────────────────────────────────────────
for cmd in git cmake g++; do
    if ! command -v "${cmd}" &>/dev/null; then
        echo "  ERROR: '${cmd}' is not installed."
        echo "  Run:  sudo apt-get install -y git cmake build-essential"
        exit 1
    fi
done

# ── Clone (shallow) ──────────────────────────────────────────
if [[ -d "${LLAMA_DIR}/.git" ]]; then
    echo "  llama.cpp already cloned at ${LLAMA_DIR}, skipping clone."
else
    echo "  Cloning llama.cpp (shallow) ..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

# ── Configure ────────────────────────────────────────────────
echo ""
echo "  Configuring (CPU backend) ..."
cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON

# ── Build llama-server only ──────────────────────────────────
JOBS="$(nproc)"
echo ""
echo "  Building llama-server with ${JOBS} parallel jobs ..."
echo "  (this takes 3-8 minutes on first build)"
cmake --build "${BUILD_DIR}" --target llama-server -j"${JOBS}"

# ── Verify ───────────────────────────────────────────────────
echo ""
if [[ -f "${BINARY}" ]]; then
    echo "  Build succeeded!"
    echo "  Binary: ${BINARY}"
    echo ""
    echo "  You can now run:  ./xpu.sh"
    echo ""
    echo "  Tip: the CPU backend is ~2-4× slower than SYCL on Windows."
    echo "  For full Intel Xe GPU speed, use xpu.bat on Windows instead."
else
    echo "  ERROR: build finished but ${BINARY} not found — check cmake output above."
    exit 1
fi
