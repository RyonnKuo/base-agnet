# run-large-models.ps1 (v2, ASCII-only)
# authority-scale big-model experiment launcher for Windows PowerShell (5.1-safe).
# v2: previous version contained Chinese text; Windows PowerShell 5.1 read it as
# ANSI (cp950) and the file failed to parse. This version is pure ASCII and has
# a UTF-8 BOM, so it parses correctly under both PowerShell 5.1 and 7.
# Usage (in the base-agnet repo directory):  .\run-large-models.ps1 smoke | B1 | B2
# Add -Yes to skip the Y/n prompt. Blocked by execution policy? Use:
#   powershell -ExecutionPolicy Bypass -File .\run-large-models.ps1 smoke

param(
    [Parameter(Position = 0)]
    [ValidateSet("smoke", "B1", "B2")]
    [string]$Stage = "smoke",
    [switch]$Yes
)

# ---------- location / repo checks ----------
$repo   = (Get-Location).Path
$python = Join-Path $repo ".venv\Scripts\python.exe"
foreach ($f in @((Join-Path $repo "experiment_runner.py"),
                 (Join-Path $repo "verify_authority_scale.py"),
                 $python)) {
    if (-not (Test-Path $f)) {
        Write-Host "[FATAL] Missing $f - switch into the base-agnet repo directory first." -ForegroundColor Red
        exit 1
    }
}
$branch = & git branch --show-current 2>$null
if ($branch -ne "authority-scale") {
    Write-Host "[WARN] Current branch is '$branch' (expected: authority-scale)." -ForegroundColor Yellow
    Write-Host "       If not fetched yet:  git fetch;  git checkout authority-scale" -ForegroundColor Yellow
}

# ---------- Ollama preflight (checkpoint before launch) ----------
$ollamaList = & ollama list 2>$null
if ($LASTEXITCODE -ne 0 -or -not $ollamaList) {
    Write-Host "[WARN] 'ollama list' returned nothing (Ollama not installed or not running)." -ForegroundColor Yellow
} else {
    foreach ($m in @("qwen3:30b", "qwen3:14b", "qwen3:8b")) {
        if (-not ($ollamaList | Select-String -SimpleMatch $m)) {
            Write-Host "[WARN] Missing model in list: $m  (ollama pull $m)" -ForegroundColor Yellow
        }
    }
}
Write-Host "[REMIND] If not yet done (once, then fully quit and restart Ollama):"
Write-Host "  setx OLLAMA_NUM_PARALLEL 1 ; setx OLLAMA_MAX_LOADED_MODELS 2 ; setx OLLAMA_KEEP_ALIVE -1"

# ---------- per-stage parameters ----------
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
# 30B think-on may exceed the default 600s per call; raise to 1200s.
$env:EXPERIMENT_MODEL_TIMEOUT_SECONDS = "1200"

$smokeDir = "experiment-smoke-authority-scale-qwen3-30b-authority-result"
switch ($Stage) {
    "smoke" {
        $reps  = 1
        $env:AUTHORITY_SCALE_CASES = "4-1"
        $outDir    = $smokeDir
        $verifyArgs = @($outDir, "--repetitions", "1", "--authority-model", "qwen3:30b")
        $runLine   = "from experiment_runner import run_experiment; run_experiment('authority-scale', repetitions=1, selected_models=['qwen3:30b'], output_dir='$smokeDir')"
        Write-Host "[smoke] authority qwen3:30b x case 4-1 x 1 rep (about 15-30 min) -> $outDir"
    }
    "B1" {
        $reps  = 20
        $env:AUTHORITY_SCALE_CASES = "4-1,5-1,6-1"
        $outDir    = "experiment-authority-scale-qwen3-30b-authority-result"
        $verifyArgs = @($outDir, "--repetitions", "20", "--authority-model", "qwen3:30b")
        $runLine   = "from experiment_runner import run_experiment; run_experiment('authority-scale', repetitions=20, selected_models=['qwen3:30b'])"
        Write-Host "[B1] authority qwen3:30b x 3 cases x 20 reps (est. 10-20 h) -> $outDir"
        Write-Host "[B1] checkpoint saved every run; re-running the same command resumes."
    }
    "B2" {
        $reps  = 20
        $env:AUTHORITY_SCALE_CASES = "4-1,5-1,6-1"
        $outDir    = "experiment-authority-scale-qwen3-14b-authority-result"
        $verifyArgs = @($outDir, "--repetitions", "20", "--authority-model", "qwen3:14b")
        $runLine   = "from experiment_runner import run_experiment; run_experiment('authority-scale', repetitions=20, selected_models=['qwen3:14b'])"
        Write-Host "[B2] authority qwen3:14b x 3 cases x 20 reps (est. 12-24 h) -> $outDir"
    }
}

$stamp  = Get-Date -Format "yyyyMMdd-HHmmss"
$logFile = "run-large-models-$Stage-$stamp.log"

if (-not $Yes) {
    $answer = Read-Host "Start $Stage now? [Y/n]"
    if ($answer -match "^[nN]") { Write-Host "Cancelled."; exit 0 }
}

Write-Host "[log] Full output also written to $logFile (attach its last 50 lines when reporting back)"
& $python -c $runLine 2>&1 | ForEach-Object { Add-Content -LiteralPath $logFile -Value $_ -Encoding UTF8; Write-Host $_ }
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FATAL] Run interrupted (python exit=$LASTEXITCODE). Do not start the next stage; report per RUNBOOK." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "[verify] Post-run verification: $outDir"
& $python verify_authority_scale.py @verifyArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host "[FATAL] Verification did not pass - do not start the next stage; report the verify output." -ForegroundColor Red
    exit 1
}
Write-Host "[OK] $Stage done: $outDir (reps=$reps, verified)" -ForegroundColor Green
