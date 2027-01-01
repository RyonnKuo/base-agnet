# big_run_watchdog.ps1 (v1, ASCII-only)
# Generic stall-killing watchdog for authority-scale runners (big-model arm).
# Not a rewrite of any old script: the M3 watchdog was never committed, so this
# file is self-contained. Behaviour: check the checkpoint every 10 minutes, and
#   - if checkpoint line count reaches DoneLines -> stop everything and quit;
#   - if the runner python exited -> relaunch it (the runner resumes from its
#     per-replication checkpoint);
#   - if checkpoint mtime is idle > StallMinutes -> kill every python process
#     whose command line contains MatchString, then relaunch.
# All log lines go to big_watchdog.log (UTF-8 via Add-Content, PS 5.1 safe).
#
# Usage (from the repo root; fill <runner args> after the smoke test defines
# the run_bigmodel_subject.py command line):
#   powershell -ExecutionPolicy Bypass -File .\big_run_watchdog.ps1 ^
#     -RunnerArgs "<real args>" ^
#     -CheckpointPath experiment-api-claude-sonnet-uniform-result\control\checkpoint.jsonl ^
#     -DoneLines 20
# Defaults: MatchString=run_bigmodel_subject.py, StallMinutes=90, CheckSeconds=600,
#           PythonExe=.venv\Scripts\python.exe

param(
    [Parameter(Mandatory=$true)][string]$RunnerArgs,
    [Parameter(Mandatory=$true)][string]$CheckpointPath,
    [string]$MatchString = "run_bigmodel_subject.py",
    [string]$PythonExe = ".venv\Scripts\python.exe",
    [int]$DoneLines = 20,
    [int]$StallMinutes = 90,
    [int]$CheckSeconds = 600
)

$repo = (Get-Location).Path
$log  = Join-Path $repo "big_watchdog.log"
$pyExe = Join-Path $repo $PythonExe
if (-not (Test-Path $pyExe)) { $pyExe = $PythonExe }   # allow absolute path input

function Write-Log([string]$msg) {
    $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    ("[{0}] {1}" -f $stamp, $msg) | ForEach-Object { Add-Content -Path $log -Value $_ -Encoding UTF8 }
}

$ckpt = if ([System.IO.Path]::IsPathRooted($CheckpointPath)) { $CheckpointPath } else { Join-Path $repo $CheckpointPath }

function Read-Done {
    $n = 0
    if (Test-Path $ckpt) {
        $n = @(Get-Content $ckpt -Encoding UTF8 | Where-Object { $_.Trim().Length -gt 0 }).Count
    }
    return $n
}

if (Read-Done -ge $DoneLines) {
    Write-Log ("already complete {0}/{1}; nothing to do." -f (Read-Done), $DoneLines)
    exit 0
}

function Get-Matching {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -and $_.CommandLine -like ("*" + $MatchString + "*") }
}

# If a runner python is already up, adopt it instead of starting a second one.
$existing = Get-Matching | Select-Object -First 1
if ($existing) {
    Write-Log ("adopting already-running runner PID {0}" -f $existing.ProcessId)
    $proc = Get-Process -Id $existing.ProcessId
} else {
    $proc = Start-Process -FilePath $pyExe -ArgumentList $RunnerArgs -WorkingDirectory $repo -PassThru
    Write-Log ("launched runner PID {0}: {1} {2}" -f $proc.Id, $pyExe, $RunnerArgs)
}

$restarts = 0
while ($true) {
    Start-Sleep -Seconds $CheckSeconds
    $done = Read-Done
    if ($done -ge $DoneLines) {
        Write-Log ("done {0}/{1}: run complete, stopping watchdog." -f $done, $DoneLines)
        break
    }
    $alive = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
    $mtime = $null
    if (Test-Path $ckpt) { $mtime = (Get-Item $ckpt).LastWriteTime }
    $idleMin = 999999.0
    if ($mtime) { $idleMin = ((Get-Date) - $mtime).TotalMinutes }

    if (-not $alive) {
        Write-Log ("runner exited on its own (done {0}/{1}); relaunching (restarts={2})." -f $done, $DoneLines, $restarts)
        $proc = Start-Process -FilePath $pyExe -ArgumentList $RunnerArgs -WorkingDirectory $repo -PassThru
        $restarts++
        Write-Log ("relaunched PID {0}" -f $proc.Id)
        continue
    }
    if ($idleMin -gt $StallMinutes) {
        Write-Log ("stalled: checkpoint idle for {0} minutes (> {1}); killing matching python processes." -f [math]::Round($idleMin, 1), $StallMinutes)
        Get-Matching | ForEach-Object {
            Write-Log ("kill python PID {0}" -f $_.ProcessId)
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Seconds 20
        $proc = Start-Process -FilePath $pyExe -ArgumentList $RunnerArgs -WorkingDirectory $repo -PassThru
        $restarts++
        Write-Log ("relaunched PID {0} (restarts={1})" -f $proc.Id, $restarts)
    } else {
        Write-Log ("ok: done {0}/{1}, checkpoint idle {2} min." -f $done, $DoneLines, [math]::Round($idleMin, 1))
    }
}
