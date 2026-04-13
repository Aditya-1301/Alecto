@echo off
REM ============================================================
REM  fix_tdr.bat — Permanently set Windows GPU timeout to 60 s
REM
REM  Run this ONCE as Administrator, then REBOOT.
REM  After rebooting, the Iris Xe iGPU will allow GPU operations
REM  up to 60 seconds before Windows kills them (default is 2 s).
REM
REM  Without this fix, llama-server will crash on the first long
REM  inference dispatch with UR_RESULT_ERROR_DEVICE_LOST / TDR.
REM
REM  Registry key:
REM    HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers
REM      TdrDelay    = 60   (was 2, or not set = Windows default 2)
REM      TdrDdiDelay = 60   (DDI-level timeout, same recommendation)
REM
REM  Reference: https://learn.microsoft.com/en-us/windows-hardware/
REM             drivers/display/tdr-registry-keys
REM ============================================================

REM ── Verify we are running as Administrator ──────────────────
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo  ERROR: This script must be run as Administrator.
    echo.
    echo  Right-click fix_tdr.bat and choose "Run as administrator".
    echo.
    pause
    exit /b 1
)

echo.
echo  Setting GPU timeout (TDR) to 60 seconds...

reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" ^
    /v TdrDelay /t REG_DWORD /d 60 /f >nul
if %errorlevel% neq 0 (
    echo  ERROR: Failed to set TdrDelay.
    pause
    exit /b 1
)

reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers" ^
    /v TdrDdiDelay /t REG_DWORD /d 60 /f >nul
if %errorlevel% neq 0 (
    echo  ERROR: Failed to set TdrDdiDelay.
    pause
    exit /b 1
)

echo.
echo  Done.
echo.
echo  TdrDelay    = 60 s  (was 2 s)
echo  TdrDdiDelay = 60 s  (was 2 s)
echo.
echo  *** YOU MUST REBOOT for the change to take effect. ***
echo.
echo  After rebooting, llama-server will no longer crash on the
echo  first long inference step.  The xpu.bat session-scope TDR
echo  watcher will also be skipped (no more UAC prompts on start).
echo.
pause
