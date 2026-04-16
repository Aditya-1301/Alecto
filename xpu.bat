@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
REM ============================================================
REM  XPU_Agents - unified launcher
REM  Place: project root  (D:\XPU_Agents\xpu.bat)
REM
REM  Usage:
REM    xpu                          Show help
REM    xpu server                   Start server only (current window)
REM    xpu server --think           Server with thinking mode enabled
REM    xpu monitor [args...]        Start server + monitoring dashboard
REM
REM  Extra flags forwarded to monitor:
REM    --llm-mode local|local-then-gemini|deterministic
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
set MODE=help
if /i "%~1"=="server"  ( set "MODE=server" & shift )
if /i "%~1"=="monitor" ( set "MODE=monitor" & shift )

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

REM ── Dispatch by mode (goto avoids labels-inside-if-blocks bug) ──
if /i "%MODE%"=="monitor" goto :mode_monitor
if /i "%MODE%"=="server"  goto :mode_server
goto :mode_help


REM ================================================================
REM  HELP
REM ================================================================
:mode_help
echo.
echo  XPU_Agents - local monitoring and telemetry CLI for Intel iGPU
echo.
echo  Usage:
echo    xpu server                   Start llama-server (foreground)
echo    xpu server --think           Server with thinking mode
echo    xpu monitor [args...]        Start server + monitoring dashboard
echo.
echo  Monitor example:
echo    xpu monitor --launch python my_script.py --interval 5
echo    xpu monitor --pid 1234 --log output.log --keyword ERROR
echo.
echo  Direct monitor CLI:
echo    python -m src.agent_core --launch python script.py
echo    python -m src.agent_core --pid 1234
echo    python -m src.agent_core --name train.py
echo.
goto :eof


REM ================================================================
REM  TDR + SYCL setup (shared by server and monitor modes)
REM ================================================================
:setup_tdr_and_sycl

REM ── Session-scoped TDR management ────────────────────────
if exist "%TDR_SET%"  del "%TDR_SET%"
if exist "%TDR_DONE%" del "%TDR_DONE%"
if exist "%TDR_HEARTBEAT%" del "%TDR_HEARTBEAT%"

REM ── Check if fix_tdr.bat was already run (TdrDelay >= 60 in registry) ──
set TDR_ALREADY_SET=
for /f "tokens=*" %%v in ('powershell -NoProfile -Command ^
    "try { $v=(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -Name TdrDelay -EA Stop).TdrDelay; if ($v -ge 60) { 'yes' } else { 'no' } } catch { 'no' }"') do (
    set TDR_ALREADY_SET=%%v
)

if /i "%TDR_ALREADY_SET%"=="yes" (
    echo  GPU timeout: 60 s - persistent, set by fix_tdr.bat.
    goto :after_tdr
)

echo.
echo  NOTE: For a permanent fix that avoids this UAC prompt, run once:
echo    scripts\fix_tdr.bat  (as Administrator)  then reboot.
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
echo  GPU timeout: 60 s (session scope - run fix_tdr.bat for a permanent fix).
:after_tdr

REM ── Start background heartbeat ──
start /b powershell -NoProfile -WindowStyle Hidden -Command ^
    "while ($true) { $null = New-Item '%TDR_HEARTBEAT%' -Force; Start-Sleep 10 }"

REM ── SYCL / Level Zero environment ────────────────────────
set ONEAPI_DEVICE_SELECTOR=level_zero:0
set ZES_ENABLE_SYSMAN=1
set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
set SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1
set SYCL_CACHE_PERSISTENT=1

REM ── Reasoning flag (thinking mode off by default) ─────────
set REASONING=--reasoning-format none --reasoning-budget 0
if defined THINK_FLAG set REASONING=

goto :eof


REM ================================================================
REM  MONITOR MODE: start server in background, then run monitor
REM ================================================================
:mode_monitor
call :setup_tdr_and_sycl

echo  Starting XPU_Agents monitor (server + dashboard)...
echo  Model : %MODEL%

REM Kill any stale server
taskkill /F /IM llama-server.exe >nul 2>&1
timeout /t 1 /nobreak >nul

echo. >> "%SERVER_LOG%"
echo ====== XPU_Agents server start %DATE% %TIME% [monitor mode] ====== >> "%SERVER_LOG%"
start /B "" "%COMSPEC%" /C ""%LLAMA_BIN%\llama-server.exe" -m "%MODEL%" -ngl 99 -c 65536 -np 1 --flash-attn on --no-warmup --no-cache-prompt --cache-reuse 0 -ctk q8_0 -ctv q8_0 --mmap -sm none -mg 0 --host 0.0.0.0 --port 8080 --jinja %REASONING% --timeout 120 >> "%SERVER_LOG%" 2>&1"

echo  Waiting for server to be ready...
set /a MON_WAIT=0
:mon_wait_loop
set /a MON_WAIT+=1
if %MON_WAIT% gtr 60 (
    echo  Warning: server did not respond within 2 minutes. Continuing anyway.
    goto :mon_ready
)
curl -sf --max-time 1 http://127.0.0.1:8080/health >nul 2>&1
if errorlevel 1 ( timeout /t 2 /nobreak >nul & goto :mon_wait_loop )
echo  Server ready.
:mon_ready

uv run --project %PROJECT% python -m src.agent_core monitor !PY_ARGS!
taskkill /F /IM llama-server.exe >nul 2>&1
goto :restore_tdr


REM ================================================================
REM  SERVER-ONLY MODE: occupy the current window
REM ================================================================
:mode_server
call :setup_tdr_and_sycl

echo  Starting XPU_Agents server (press Ctrl+C to stop)...
echo  Model : %MODEL%
echo  Context: 65536 tokens    Flash-attention: ON
if defined THINK_FLAG (echo  Thinking: ON) else (echo  Thinking: OFF)
echo.
"%LLAMA_BIN%\llama-server.exe" ^
    -m "%MODEL%" -ngl 99 -c 65536 -np 1 ^
  --flash-attn on --no-warmup ^
  --no-cache-prompt --cache-reuse 0 ^
  -ctk q8_0 -ctv q8_0 ^
  --mmap -sm none -mg 0 ^
  --host 0.0.0.0 --port 8080 ^
  --jinja %REASONING% --timeout 120
goto :restore_tdr


REM ================================================================
REM  TDR RESTORE (all exit paths land here)
REM ================================================================
:restore_tdr
echo done > "%TDR_DONE%"
if exist "%TDR_HEARTBEAT%" del "%TDR_HEARTBEAT%"
echo  GPU timeout restored to Windows default.

