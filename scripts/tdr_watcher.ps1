# scripts/tdr_watcher.ps1
# Elevated helper — manages Windows TDR for the duration of one xpu session.
#
# Protocol (two signal files in $ProjectRoot):
#   .tdr_set   — written by THIS script after TDR is raised to 60 s.
#                 Main (non-admin) script waits for it before starting server.
#   .tdr_done  — written by main script when the user exits.
#                 THIS script waits for it, then restores TDR and exits.
#   .tdr_heartbeat — touched by main script every ~10 s to prove it's alive.
#                    If this file goes stale (>60 s), watcher restores TDR.
#
# Safety:
#   - If main script signals .tdr_done → immediate TDR restore.
#   - If heartbeat goes stale (parent crashed) → restore after 60 s.
#   - Absolute cap: 6 hours maximum session, then force-restore.

param(
    [string]$ProjectRoot = (Resolve-Path ".").Path
)

$regPath         = "HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
$setSignal       = Join-Path $ProjectRoot ".tdr_set"
$doneSignal      = Join-Path $ProjectRoot ".tdr_done"
$heartbeatFile   = Join-Path $ProjectRoot ".tdr_heartbeat"
$MAX_SESSION_S   = 21600   # 6-hour absolute cap
$STALE_TIMEOUT_S = 60      # consider parent dead if heartbeat older than this

# Clean any stale signals from a previous crashed run
foreach ($f in @($setSignal, $doneSignal, $heartbeatFile)) {
    if (Test-Path $f) { Remove-Item $f -Force }
}

# ── Save original TDR values (null = not set, i.e. Windows default) ──
$origDelay    = (Get-ItemProperty $regPath -Name TdrDelay    -ErrorAction SilentlyContinue).TdrDelay
$origDdiDelay = (Get-ItemProperty $regPath -Name TdrDdiDelay -ErrorAction SilentlyContinue).TdrDdiDelay

# ── Raise TDR to 60 s ──────────────────────────────────────────────────
New-ItemProperty $regPath -Name TdrDelay    -PropertyType DWord -Value 60 -Force | Out-Null
New-ItemProperty $regPath -Name TdrDdiDelay -PropertyType DWord -Value 60 -Force | Out-Null

# ── Signal main script that TDR is active ──────────────────────────────
New-Item $setSignal -ItemType File -Force | Out-Null

# ── Wait for done signal, stale heartbeat, or absolute timeout ─────────
$elapsed = 0
while ($elapsed -lt $MAX_SESSION_S) {
    Start-Sleep -Seconds 2
    $elapsed += 2

    # Explicit shutdown signal from main script
    if (Test-Path $doneSignal) { break }

    # Heartbeat staleness check — if the file exists but is old, parent is dead
    if (Test-Path $heartbeatFile) {
        $age = ((Get-Date) - (Get-Item $heartbeatFile).LastWriteTime).TotalSeconds
        if ($age -gt $STALE_TIMEOUT_S) {
            break
        }
    }
    # If heartbeat file doesn't exist yet (server still starting), don't trigger
}

# ── Restore original TDR values ────────────────────────────────────────
foreach ($f in @($doneSignal, $heartbeatFile, $setSignal)) {
    if (Test-Path $f) { Remove-Item $f -Force -ErrorAction SilentlyContinue }
}

if ($null -eq $origDelay) {
    Remove-ItemProperty $regPath -Name TdrDelay    -ErrorAction SilentlyContinue
} else {
    Set-ItemProperty    $regPath -Name TdrDelay    -Value $origDelay
}

if ($null -eq $origDdiDelay) {
    Remove-ItemProperty $regPath -Name TdrDdiDelay -ErrorAction SilentlyContinue
} else {
    Set-ItemProperty    $regPath -Name TdrDdiDelay -Value $origDdiDelay
}
