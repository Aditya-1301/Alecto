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
REM    curl (built into Windows 10+)
REM
REM  NOTE: URLs must use /resolve/main/ (direct download), NOT /blob/main/ (HTML page).
REM ============================================================

set DEST=d:\XPU_Agents\models\hf
if not exist "%DEST%" mkdir "%DEST%"

REM ── LFM2.5 1.2B (LiquidAI official GGUF) ────────────────────
set LFM_FILE=%DEST%\LFM2.5-1.2B-Instruct-Q4_K_M.gguf
set LFM_MIN_BYTES=500000000
REM Check if file exists AND is a real model (>500 MB), not a stub HTML page
set LFM_OK=0
if exist "%LFM_FILE%" (
    for %%A in ("%LFM_FILE%") do if %%~zA GEQ %LFM_MIN_BYTES% set LFM_OK=1
)
if "%LFM_OK%"=="1" (
    echo  LFM2.5-1.2B-Instruct-Q4_K_M.gguf already present, skipping.
) else (
    if exist "%LFM_FILE%" (
        echo  Removing stub/incomplete LFM2.5 file...
        del "%LFM_FILE%"
    )
    echo  Downloading LFM2.5-1.2B-Instruct-Q4_K_M.gguf  (~731 MB^)...
    curl -L --progress-bar ^
        "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-Q4_K_M.gguf" ^
        -o "%LFM_FILE%"
    if errorlevel 1 (
        echo  ERROR: LFM2.5 download failed.
    ) else (
        echo  LFM2.5-1.2B-Instruct-Q4_K_M.gguf downloaded successfully.
    )
)

REM ── Gemma 4 E2B (bartowski imatrix GGUF) ─────────────────────
set GEMMA_FILE=%DEST%\gemma-4-E2B-it-Q4_K_M.gguf
set GEMMA_MIN_BYTES=2000000000
REM Check if file exists AND is a real model (>2 GB), not a stub HTML page
set GEMMA_OK=0
if exist "%GEMMA_FILE%" (
    for %%A in ("%GEMMA_FILE%") do if %%~zA GEQ %GEMMA_MIN_BYTES% set GEMMA_OK=1
)
if "%GEMMA_OK%"=="1" (
    echo  gemma-4-E2B-it-Q4_K_M.gguf already present, skipping.
) else (
    if exist "%GEMMA_FILE%" (
        echo  Removing stub/incomplete Gemma 4 file...
        del "%GEMMA_FILE%"
    )
    echo  Downloading gemma-4-E2B-it-Q4_K_M.gguf  (~3.1 GB, please wait^)...
    curl -L --progress-bar ^
        "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf" ^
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
