@echo off
REM ============================================================
REM  XPU_Agents — llama.cpp SYCL Server (Thinking Mode ON)
REM  Default: Qwen3.5-2B Q4_K_M on Intel Iris Xe iGPU
REM  GGUFs: lmstudio-community (llama.cpp-native, no patching needed)
REM  Override model: start_server.bat "path\to\model.gguf"
REM ============================================================

REM SYCL / Level Zero environment for Iris Xe iGPU
set ONEAPI_DEVICE_SELECTOR=level_zero:0
set ZES_ENABLE_SYSMAN=1
set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1

set LLAMA_BIN=E:\llama-b8763-bin-win-sycl-x64
set MODEL=d:\XPU_Agents\models\hf\Qwen3.5-2B-Q4_K_M.gguf

REM Accept optional model path as first argument
if not "%~1"=="" set MODEL=%~1

echo Starting llama.cpp SYCL server (thinking ON) with model: %MODEL%

"%LLAMA_BIN%\llama-server.exe" ^
  -m "%MODEL%" ^
  -ngl 99 ^
  -c 8192 ^
  --mmap ^
  -sm none ^
  -mg 0 ^
  --host 0.0.0.0 ^
  --port 8080 ^
  --jinja ^
  --reasoning-format none ^
  --timeout 120

pause
