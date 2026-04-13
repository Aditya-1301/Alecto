@echo off
REM ============================================================
REM  XPU_Agents — download missing GGUF model files
REM
REM  Downloads to:  d:\XPU_Agents\models\hf\
REM
REM  Models:
REM    LFM2.5-1.2B-Instruct-Q4_K_M.gguf   (~731 MB)  LiquidAI official
REM    gemma-4-E2B-it-Q4_K_M.gguf          (~3.5 GB)  Google Gemma 4 E2B
REM
REM  Requirements:
REM    huggingface-cli  (pip install huggingface_hub)
REM    OR curl (built into Windows 10+)
REM ============================================================

set DEST=d:\XPU_Agents\models\hf
if not exist "%DEST%" mkdir "%DEST%"

REM ── LFM2.5 1.2B (LiquidAI official GGUF) ────────────────────
set LFM_FILE=%DEST%\LFM2.5-1.2B-Instruct-Q4_K_M.gguf
if exist "%LFM_FILE%" (
    echo  LFM2.5-1.2B-Instruct-Q4_K_M.gguf already present, skipping.
) else (
    echo  Downloading LFM2.5-1.2B-Instruct-Q4_K_M.gguf...
    curl -L --progress-bar ^
        "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/blob/main/LFM2.5-1.2B-Instruct-Q4_K_M.gguf" ^
        -o "%LFM_FILE%"
    if errorlevel 1 (
        echo  ERROR: LFM2.5 download failed.
    ) else (
        echo  LFM2.5-1.2B-Instruct-Q4_K_M.gguf downloaded successfully.
    )
)

REM ── Gemma 4 E2B (bartowski imatrix GGUF) ─────────────────────
set GEMMA_FILE=%DEST%\gemma-4-E2B-it-Q4_K_M.gguf
if exist "%GEMMA_FILE%" (
    echo  gemma-4-E2B-it-Q4_K_M.gguf already present, skipping.
) else (
    echo  Downloading gemma-4-E2B-it-Q4_K_M.gguf  (~3.5 GB, please wait^)...
    curl -L --progress-bar ^
        "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/blob/main/gemma-4-E2B-it-Q4_K_M.gguf" ^
        -o "%GEMMA_FILE%"
    if errorlevel 1 (
        echo  ERROR: Gemma 4 E2B download failed.
    ) else (
        echo  gemma-4-E2B-it-Q4_K_M.gguf downloaded successfully.
    )
)

echo.
echo  Done. Files in %DEST%:
dir /b "%DEST%\*.gguf"
