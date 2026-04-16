param(
    [ValidateSet("deterministic", "local", "gemini", "local-then-gemini")]
    [string]$LlmMode = "local-then-gemini",

    [string]$NtfyTopic = "xpu-monitor",

    [string]$NtfyServer = "https://ntfy.sh",

    [double]$Interval = 1.0,

    [string]$ReportsRoot = "reports/workload-runs",

    [switch]$NoDashboard,

    [switch]$AllowNoLocal,

    [switch]$AutoInstallGemini,

    [string]$GeminiModel = "gemini-2.5-flash-lite",

    [int]$InterWorkloadDelaySec = 2,

    [switch]$ContinueOnGeminiLimits,

    [ValidateRange(1, 10)]
    [int]$WorkloadScale = 1
)

$ErrorActionPreference = "Stop"

function Import-DotEnv {
    param([string]$Path = ".env")

    if (-not (Test-Path $Path)) {
        return
    }

    Get-Content $Path | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) {
            return
        }
        $parts = $line -split "=", 2
        if ($parts.Count -ne 2) {
            return
        }
        $name = $parts[0].Trim()
        $value = $parts[1].Trim()
        if (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'"))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        if ($name) {
            [Environment]::SetEnvironmentVariable($name, $value, "Process")
        }
    }
}

function Test-LlamaCppHealth {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8080/health" -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    }
    catch {
        return $false
    }
}

function Test-GeminiPackage {
    try {
        & uv run python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('google.genai') else 1)" *> $null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
}

function Test-GeminiKey {
    return [bool]($env:GOOGLE_API_KEY -or $env:GEMINI_API_KEY)
}

function Get-LatestAuditRecord {
    param([string]$AuditPath = "logs/audit_trail.jsonl")

    if (-not (Test-Path $AuditPath)) {
        return $null
    }

    $lastLine = Get-Content $AuditPath -Tail 1
    if (-not $lastLine) {
        return $null
    }

    try {
        return $lastLine | ConvertFrom-Json
    }
    catch {
        return $null
    }
}

function Get-GeminiLimitCategory {
    param($AuditRecord)

    if ($null -eq $AuditRecord -or -not $AuditRecord.llm_error) {
        return $null
    }

    $err = [string]$AuditRecord.llm_error
    if ($err -match "RESOURCE_EXHAUSTED|quota exceeded|GenerateRequestsPerDay|free_tier_requests") {
        return "quota"
    }
    if ($err -match " 503 |UNAVAILABLE|high demand") {
        return "capacity"
    }
    return $null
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
Import-DotEnv -Path (Join-Path $root ".env")

Write-Host "Running workloads from $root" -ForegroundColor Cyan
Write-Host "RequestedMode=$LlmMode  Interval=${Interval}s  ReportsRoot=$ReportsRoot" -ForegroundColor Cyan
Write-Host "GeminiModel=$GeminiModel" -ForegroundColor Cyan
Write-Host "ntfy=$NtfyServer/$NtfyTopic" -ForegroundColor Cyan

$localHealthy = Test-LlamaCppHealth
$geminiPackage = Test-GeminiPackage

if ($AutoInstallGemini -and $LlmMode -in @("gemini", "local-then-gemini") -and -not $geminiPackage) {
    Write-Host "Gemini package missing. Installing optional dependency set (uv sync --extra gemini)..." -ForegroundColor Yellow
    & uv sync --extra gemini
    if ($LASTEXITCODE -eq 0) {
        $geminiPackage = Test-GeminiPackage
    }
    else {
        Write-Warning "Failed to install Gemini optional dependencies. Continuing with existing environment."
    }
}

$geminiKey = Test-GeminiKey
$geminiReady = $geminiPackage -and $geminiKey

Write-Host "Preflight: local_backend=$localHealthy  gemini_package=$geminiPackage  gemini_key=$geminiKey" -ForegroundColor Cyan

$effectiveMode = $LlmMode

switch ($LlmMode) {
    "local" {
        if (-not $localHealthy) {
            if ($AllowNoLocal) {
                Write-Warning "Local backend is unavailable; switching to deterministic mode because -AllowNoLocal is set."
                $effectiveMode = "deterministic"
            }
            else {
                throw "Local mode requested but llama.cpp backend is not healthy at http://127.0.0.1:8080/health. Start it with .\xpu.bat server, or rerun with -AllowNoLocal."
            }
        }
    }
    "gemini" {
        if (-not $geminiReady) {
            Write-Warning "Gemini mode requested but Gemini is not fully configured (package+key). Switching to deterministic mode."
            $effectiveMode = "deterministic"
        }
    }
    "local-then-gemini" {
        if (-not $geminiReady) {
            Write-Warning "Gemini fallback is not fully configured (missing package and/or key). Using local mode only."
            $effectiveMode = "local"
        }
        if (-not $localHealthy) {
            if ($AllowNoLocal) {
                if ($geminiReady) {
                    Write-Warning "Local backend is unavailable; switching to Gemini-only mode because -AllowNoLocal is set."
                    $effectiveMode = "gemini"
                }
                else {
                    Write-Warning "No local or Gemini backend available; switching to deterministic mode because -AllowNoLocal is set."
                    $effectiveMode = "deterministic"
                }
            }
            else {
                throw "local-then-gemini requested but local llama.cpp backend is unavailable. Start local server with .\xpu.bat server, or rerun with -AllowNoLocal."
            }
        }
    }
    default {}
}

Write-Host "EffectiveMode=$effectiveMode  WorkloadScale=$WorkloadScale  InterWorkloadDelaySec=$InterWorkloadDelaySec" -ForegroundColor Cyan
if (-not $ContinueOnGeminiLimits) {
    Write-Host "Gemini limit handling: stop batch on first quota/capacity limit" -ForegroundColor Cyan
}
else {
    Write-Host "Gemini limit handling: continue through limits (may trigger repeated fallback)" -ForegroundColor DarkYellow
}
switch ($effectiveMode) {
    "local" { Write-Host "Strategy: local llama.cpp -> deterministic fallback" -ForegroundColor Cyan }
    "gemini" { Write-Host "Strategy: Gemini -> deterministic fallback" -ForegroundColor Cyan }
    "local-then-gemini" { Write-Host "Strategy: local llama.cpp -> Gemini -> deterministic fallback" -ForegroundColor Cyan }
    "deterministic" { Write-Host "Strategy: deterministic-only" -ForegroundColor Cyan }
}

$env:XPU_WORKLOAD_SCALE = "$WorkloadScale"
$env:DISK_FILL_MB = "$(200 * $WorkloadScale)"
$env:XPUAGENTS_GEMINI_MODEL = $GeminiModel

# Per-workload extra CLI flags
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

    $reportsDir = $ReportsRoot
    $backendArg = if ($effectiveMode -eq "gemini") { "gemini" } else { "llamacpp" }

    $args = @(
        "run", "python", "-m", "src.agent_core", "monitor",
        "--backend", $backendArg,
        "--ntfy-topic", $NtfyTopic,
        "--ntfy-server", $NtfyServer,
        "--reports-dir", $reportsDir,
        "--interval", "$Interval"
    )
    if ($NoDashboard) {
        $args += "--no-dashboard"
    }

    # Splice in workload-specific flags before --launch
    if ($workloadExtraArgs.ContainsKey($w)) {
        $args += $workloadExtraArgs[$w]
    }

    $args += @("--launch", "python", $scriptPath)

    Write-Host "`n=== Workload: $w ===" -ForegroundColor Yellow
    & uv @args

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Workload monitor command failed for $w (exit=$LASTEXITCODE). Continuing."
    }

    if ($effectiveMode -in @("gemini", "local-then-gemini")) {
        $latestAudit = Get-LatestAuditRecord
        $limitCategory = Get-GeminiLimitCategory -AuditRecord $latestAudit
        if ($limitCategory -and -not $ContinueOnGeminiLimits) {
            if ($limitCategory -eq "quota") {
                Write-Error "Stopping batch: Gemini quota exhausted (429 RESOURCE_EXHAUSTED). Use -ContinueOnGeminiLimits to keep going, or switch to local/deterministic mode."
            }
            elseif ($limitCategory -eq "capacity") {
                Write-Error "Stopping batch: Gemini capacity limit encountered (503 UNAVAILABLE/high demand). Use -ContinueOnGeminiLimits to keep going, or retry later."
            }
            break
        }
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
