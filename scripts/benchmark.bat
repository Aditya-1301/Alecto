@echo off
REM ============================================================
REM  XPU_Agents — Benchmark GGUF models on Intel Iris Xe iGPU
REM ============================================================

set ONEAPI_DEVICE_SELECTOR=level_zero:0
set ZES_ENABLE_SYSMAN=1
set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
set GGML_SYCL_ENABLE_FLASH_ATTENTION=1

set LLAMA_BIN=E:\llama-b8763-bin-win-sycl-x64
set MODELS_DIR=d:\XPU_Agents\models\hf

echo ============================================================
echo  Benchmarking all GGUF models in %MODELS_DIR%
echo ============================================================

for %%f in ("%MODELS_DIR%\*.gguf") do (
    echo.
    echo ============================================================
    echo  Model: %%~nxf
    echo ============================================================
    "%LLAMA_BIN%\llama-bench.exe" -m "%%f" -ngl 99 -p 512 -n 128
)

echo.
echo Done.
pause
