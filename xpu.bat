@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
REM ============================================================
REM  XPU_Agents — unified launcher
REM  Place: project root  (D:\XPU_Agents\xpu.bat)
REM
REM  Usage:
REM    xpu                          Start server + TUI  (default)
REM    xpu tui                      Start server + TUI
REM    xpu web                      Start server + web UI
REM    xpu server                   Start server only (current window)
REM    xpu server --think           Server with thinking mode enabled
REM
REM  Extra flags forwarded to TUI / web:
REM    --model-size 2b|lfm-1.2b|gemma4-e2b
REM    --backend    ollama|llamacpp
REM    --no-web-search
REM    --no-sandbox
REM    --port NNNN                  (web only)
REM
REM  GPU timeout (TDR) management:
REM    Windows TDR has no per-process scope. This script approximates
REM    it: a single UAC prompt fires at startup; an elevated watcher
REM    raises TdrDelay from 2 s to 60 s, then restores the Windows
REM    default automatically when you exit. No persistent changes.
REM    A heartbeat file is updated every ~10 s; if it goes stale for
REM    60 s (crash / force-close), the watcher auto-restores TDR.
REM ============================================================

REM ── Paths (needed before mode parsing) ──────────────────────
set PROJECT=d:\XPU_Agents
set LLAMA_BIN=E:\llama-b8763-bin-win-sycl-x64
set MODEL=d:\XPU_Agents\models\hf\Qwen3.5-2B-Q4_K_M.gguf
set TDR_SET=%PROJECT%\.tdr_set
set TDR_DONE=%PROJECT%\.tdr_done
set TDR_HEARTBEAT=%PROJECT%\.tdr_heartbeat

REM ── Pre-flight checks ────────────────────────────────────────
if not exist "%LLAMA_BIN%\llama-server.exe" (
    echo.
    echo  ERROR: llama-server.exe not found.
    echo  Expected: %LLAMA_BIN%\llama-server.exe
    echo.
    echo  Please update the LLAMA_BIN path at the top of xpu.bat
    echo  or download the SYCL build from:
    echo    https://github.com/ggerganov/llama.cpp/releases
    echo.
    exit /b 1
)
if not exist "%MODEL%" (
    echo.
    echo  ERROR: Model file not found.
    echo  Expected: %MODEL%
    echo.
    echo  Download Qwen3.5-2B-Q4_K_M.gguf from:
    echo    https://huggingface.co/lmstudio-community/Qwen3.5-2B-GGUF
    echo  Place it in: %PROJECT%\models\hf\
    echo.
    exit /b 1
)

REM ── Create logs directory ────────────────────────────────────
if not exist "%PROJECT%\logs" mkdir "%PROJECT%\logs"
REM Use a separate log file from xpu.sh to avoid WSL/Windows file-lock conflicts.
set SERVER_LOG=%PROJECT%\logs\server-win.log

REM ── 1. Parse subcommand (first positional arg) ───────────────
set MODE=tui
if /i "%~1"=="tui"    ( set MODE=tui    & shift )
if /i "%~1"=="web"    ( set MODE=web    & shift )
if /i "%~1"=="server" ( set MODE=server & shift )

REM ── 2. Split remaining args: strip --think, collect the rest ─
set THINK_FLAG=
set PY_ARGS=
:args_loop
if "%~1"=="" goto :args_done
if /i "%~1"=="--think" (
    set THINK_FLAG=1
) else (
    set PY_ARGS=!PY_ARGS! %~1
)
shift
goto :args_loop
:args_done

REM ── 3. Session-scoped TDR management ────────────────────────
REM    A small elevated watcher sets TdrDelay=60 for this session,
REM    then restores Windows default on exit. Single UAC prompt.
if exist "%TDR_SET%"  del "%TDR_SET%"
if exist "%TDR_DONE%" del "%TDR_DONE%"
if exist "%TDR_HEARTBEAT%" del "%TDR_HEARTBEAT%"

REM ── Check if fix_tdr.bat was already run (TdrDelay >= 60 in registry) ──
REM    If so, skip the UAC prompt entirely — the persistent setting is enough.
set TDR_ALREADY_SET=
for /f "tokens=*" %%v in ('powershell -NoProfile -Command ^
    "try { $v=(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -Name TdrDelay -EA Stop).TdrDelay; if ($v -ge 60) { 'yes' } else { 'no' } } catch { 'no' }"') do (
    set TDR_ALREADY_SET=%%v
)

if /i "%TDR_ALREADY_SET%"=="yes" (
    echo  GPU timeout: 60 s ^(persistent — set by fix_tdr.bat^).
    goto :after_tdr
)

echo.
echo  NOTE: For a permanent fix that avoids this UAC prompt, run once:
echo    scripts\fix_tdr.bat  (as Administrator^)  then reboot.
echo.
echo  Requesting administrator rights to manage GPU timeout for this session.
echo  TdrDelay will be raised from 2 s to 60 s while xpu runs, then
echo  automatically restored to the Windows default when you exit.
echo.
echo  WARNING: The session-scope TDR change only takes full effect after
echo  the GPU driver resets.  Run scripts\fix_tdr.bat + reboot for reliable
echo  protection from the first inference onwards.
echo.
start /b powershell -NoProfile -WindowStyle Hidden -Command ^
    "Start-Process powershell -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File ""%PROJECT%\scripts\tdr_watcher.ps1"" -ProjectRoot ""%PROJECT%""' -Verb RunAs"
set /a TDR_WAIT=0
:tdr_wait
if exist "%TDR_SET%" goto :tdr_ready
set /a TDR_WAIT+=1
if %TDR_WAIT% gtr 15 (
    echo  Warning: TDR watcher did not respond. Continuing without TDR management.
    goto :after_tdr
)
timeout /t 2 /nobreak >nul
goto :tdr_wait
:tdr_ready
echo  GPU timeout: 60 s ^(session scope — run fix_tdr.bat for a permanent fix^).
:after_tdr

REM ── 3b. Start background heartbeat (touches .tdr_heartbeat every 10 s) ──
start /b powershell -NoProfile -WindowStyle Hidden -Command ^
    "while ($true) { $null = New-Item '%TDR_HEARTBEAT%' -Force; Start-Sleep 10 }"

REM ── 4. SYCL / Level Zero environment ────────────────────────
set ONEAPI_DEVICE_SELECTOR=level_zero:0
set ZES_ENABLE_SYSMAN=1
set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
set SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1
set SYCL_CACHE_PERSISTENT=1

REM ── 5. Reasoning flag (thinking mode off by default) ─────────
set REASONING=--reasoning-format none --reasoning-budget 0
if defined THINK_FLAG set REASONING=

REM ── 6. Server-only mode: occupy the current window ───────────
if /i "%MODE%"=="server" (
    echo  Starting XPU_Agents server ^(press Ctrl+C to stop^)...
    echo  Model : %MODEL%
    echo  Context: 8192 tokens    Flash-attention: ON
    if defined THINK_FLAG (echo  Thinking: ON) else (echo  Thinking: OFF)
    echo.
    "%LLAMA_BIN%\llama-server.exe" ^
      -m "%MODEL%" -ngl 99 -c 8192 -np 1 ^
      --flash-attn on --no-warmup ^
      --no-cache-prompt --cache-reuse 0 ^
      -ctk q8_0 -ctv q8_0 ^
      --mmap -sm none -mg 0 ^
      --host 0.0.0.0 --port 8080 ^
      --jinja %REASONING% --timeout 120
    goto :restore_tdr
)

REM ── 7. TUI / web: start server in background (with log) ─────
REM  Kill any stale server from a previous session so port 8080 and the
REM  log file are free before we write headers and start a fresh process.
taskkill /F /IM llama-server.exe >nul 2>&1
REM  Kill any WSL/Linux llama-server, but only if Ubuntu is already running
REM  (avoids a 15-30s cold WSL startup freeze).
for /f "tokens=*" %%s in ('wsl --list --running 2^>nul') do (
    echo %%s | find /I "Ubuntu" >nul 2>&1 && (
        wsl -d Ubuntu -- bash -c "pkill -f llama-server 2>/dev/null" >nul 2>&1
    )
)
timeout /t 1 /nobreak >nul

echo  Starting XPU_Agents server in background...
echo  Server log: %SERVER_LOG%
echo.
echo. >> "%SERVER_LOG%"
echo ====== XPU_Agents server start %DATE% %TIME% ====== >> "%SERVER_LOG%"
echo  Model   : %MODEL% >> "%SERVER_LOG%"
echo  Context : 8192 tokens >> "%SERVER_LOG%"
if defined THINK_FLAG (echo  Thinking: ON >> "%SERVER_LOG%") else (echo  Thinking: OFF >> "%SERVER_LOG%")
echo. >> "%SERVER_LOG%"

start /B "" "%COMSPEC%" /C ""%LLAMA_BIN%\llama-server.exe" -m "%MODEL%" -ngl 99 -c 8192 -np 1 --flash-attn on --no-warmup --no-cache-prompt --cache-reuse 0 -ctk q8_0 -ctv q8_0 --mmap -sm none -mg 0 --host 0.0.0.0 --port 8080 --jinja %REASONING% --timeout 120 >> "%SERVER_LOG%" 2>&1"

REM ── 8. Poll /health until server is ready ────────────────────
echo  Waiting for server to be ready...
set /a WAIT_COUNT=0
:wait_loop
set /a WAIT_COUNT+=1
if %WAIT_COUNT% gtr 60 (
    echo.
    echo  ERROR: Server did not become ready within 2 minutes.
    echo  Last server output:
    echo  ---------------------------------------------------------
    powershell -NoProfile -Command "if (Test-Path '%SERVER_LOG%') { Get-Content '%SERVER_LOG%' -Tail 30 } else { Write-Host '  (no log file found)' }"
    echo  ---------------------------------------------------------
    echo  Full log: %SERVER_LOG%
    echo.
    echo  Launching client anyway ^(it will report an error if server is unreachable^).
    goto :launch_client
)
REM Check every 10s whether the server process already exited (crash / bad args)
set /a "PROC_CHECK=WAIT_COUNT %% 5"
if !PROC_CHECK!==0 (
    tasklist /FI "IMAGENAME eq llama-server.exe" 2>nul | find /I "llama-server.exe" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo  ERROR: llama-server.exe has already exited. Check the log:
        echo  ---------------------------------------------------------
        powershell -NoProfile -Command "if (Test-Path '%SERVER_LOG%') { Get-Content '%SERVER_LOG%' -Tail 30 } else { Write-Host '  (no log file found)' }"
        echo  ---------------------------------------------------------
        echo  Full log: %SERVER_LOG%
        goto :restore_tdr
    )
)
REM Show log tail every 20s (every 10 polls at 2s interval)
set /a "SHOW_LOG=WAIT_COUNT %% 10"
if !SHOW_LOG!==0 (
    set /a ELAPSED_S=WAIT_COUNT*2
    echo  [!ELAPSED_S!s] Recent server output:
    powershell -NoProfile -Command "if (Test-Path '%SERVER_LOG%') { Get-Content '%SERVER_LOG%' -Tail 5 } else { Write-Host '  (no output yet)' }"
    echo.
)
curl -sf --max-time 1 http://127.0.0.1:8080/health >nul 2>&1
if errorlevel 1 ( timeout /t 2 /nobreak >nul & goto :wait_loop )
echo  Server ready.

REM ── 9. Launch TUI or web UI (blocks until user exits) ────────
:launch_client
cd /d %PROJECT%
if /i "%MODE%"=="tui" (
    uv run --project %PROJECT% python -m src.agent_core --tui !PY_ARGS!
)
if /i "%MODE%"=="web" (
    echo  Opening: http://localhost:7860
    uv run --project %PROJECT% python -m src.agent_core --web !PY_ARGS!
)

REM ── 10. Restore TDR (all exit paths land here) ───────────────
:restore_tdr
echo done > "%TDR_DONE%"
if exist "%TDR_HEARTBEAT%" del "%TDR_HEARTBEAT%"
echo  GPU timeout restored to Windows default.

