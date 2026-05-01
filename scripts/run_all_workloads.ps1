param(
    [ValidateSet("llamacpp", "none")]
    [string]$Backend = "llamacpp",

    [string]$NtfyTopic = "xpu-monitor",

    [string]$NtfyServer = "https://ntfy.sh",

    [double]$Interval = 1.0,

    [string]$ReportsRoot = "reports/workload-runs",

    [switch]$NoDashboard,

    [switch]$AllowNoLocal,

    [int]$InterWorkloadDelaySec = 2,

    [ValidateRange(1, 10)]
    [int]$WorkloadScale = 1
)

$ErrorActionPreference = "Stop"

function Test-LlamaCppHealth {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8080/health" -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    }
    catch {
        return $false
    }
}

$workloads = @(
    "clean_success.py",
    "slow_success.py",
    "slow_failure.py",
    "training_sim.py",
    "sort_large.py",
    "train_xgboost.py",
    "flaky_tests.py",
    "subprocess_spawner.py",
    "network_caller.py",
    "missing_output.py",
    "disk_filler.py",
    "oom_crash.py",
    "long_logger.py"
)

$root = Resolve-Path "$PSScriptRoot\.."
Set-Location $root

Write-Host "Running workloads from $root" -ForegroundColor Cyan
Write-Host "Backend=$Backend  Interval=${Interval}s  ReportsRoot=$ReportsRoot" -ForegroundColor Cyan
Write-Host "ntfy=$NtfyServer/$NtfyTopic" -ForegroundColor Cyan

$effectiveBackend = $Backend
if ($Backend -eq "llamacpp" -and -not (Test-LlamaCppHealth)) {
    if ($AllowNoLocal) {
        Write-Warning "Local llama.cpp backend is unavailable; switching to deterministic mode because -AllowNoLocal is set."
        $effectiveBackend = "none"
    }
    else {
        throw "llama.cpp backend is not healthy at http://127.0.0.1:8080/health. Start it with .\xpu.bat server, or rerun with -AllowNoLocal."
    }
}

Write-Host "EffectiveBackend=$effectiveBackend  WorkloadScale=$WorkloadScale  InterWorkloadDelaySec=$InterWorkloadDelaySec" -ForegroundColor Cyan
if ($effectiveBackend -eq "llamacpp") {
    Write-Host "Strategy: local llama.cpp -> deterministic fallback" -ForegroundColor Cyan
}
else {
    Write-Host "Strategy: deterministic-only" -ForegroundColor Cyan
}

$env:XPU_WORKLOAD_SCALE = "$WorkloadScale"
$env:DISK_FILL_MB = "$(200 * $WorkloadScale)"

$workloadExtraArgs = @{
    "missing_output.py" = @(
        "--expected-output", "tests/workloads/tmp_disk_fill/model_checkpoint.pt",
        "--expected-output", "tests/workloads/tmp_disk_fill/metrics.json"
    )
    "disk_filler.py" = @(
        "--watch-dir", "tests/workloads/tmp_disk_fill",
        "--storage-threshold", "70"
    )
}

for ($idx = 0; $idx -lt $workloads.Count; $idx++) {
    $w = $workloads[$idx]
    $scriptPath = "tests/workloads/$w"
    if (-not (Test-Path $scriptPath)) {
        Write-Warning "Skipping missing workload: $scriptPath"
        continue
    }

    $args = @(
        "run", "python", "-m", "src.agent_core", "monitor",
        "--backend", $effectiveBackend,
        "--ntfy-topic", $NtfyTopic,
        "--ntfy-server", $NtfyServer,
        "--reports-dir", $ReportsRoot,
        "--interval", "$Interval"
    )
    if ($NoDashboard) {
        $args += "--no-dashboard"
    }

    if ($workloadExtraArgs.ContainsKey($w)) {
        $args += $workloadExtraArgs[$w]
    }

    $args += @("--launch", "python", $scriptPath)

    Write-Host "`n=== Workload: $w ===" -ForegroundColor Yellow
    & uv @args

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Workload monitor command failed for $w (exit=$LASTEXITCODE). Continuing."
    }

    $isLast = ($idx -eq ($workloads.Count - 1))
    if (-not $isLast -and $InterWorkloadDelaySec -gt 0) {
        Write-Host "Pausing ${InterWorkloadDelaySec}s before next workload..." -ForegroundColor DarkGray
        Start-Sleep -Seconds $InterWorkloadDelaySec
    }
}

Remove-Item Env:XPU_WORKLOAD_SCALE -ErrorAction SilentlyContinue
Remove-Item Env:DISK_FILL_MB -ErrorAction SilentlyContinue

Write-Host "`nAll workload runs completed." -ForegroundColor Green
