# big_run_watchdog.ps1 (v2, ASCII-only)
# Generic stall-killing watchdog for authority-scale runners (big-model arm).
# v2 fixes two v1 bugs found in review:
#   1) `if (Read-Done -ge $DoneLines)` parsed -ge as an argument to Read-Done,
#      so a 1-line checkpoint could be judged complete. All comparisons now use
#      an explicit variable.
#   2) With no checkpoint file yet (first replication still running), v1 treated
#      idle time as infinite and killed the runner after the first 10-minute
#      check. v2 uses a separate grace window: -FirstWriteMinutes (default 40)
#      counted from watchdog start; after the first write the 90-minute
#      stall rule applies as before.
# Launching is done through a powershell wrapper so multi-word arguments
# survive quoting. The watchdog only ever kills python processes whose command
# line contains MatchString.
#
# Usage (from the repo root; fill after the runner CLI is finalized):
#   powershell -ExecutionPolicy Bypass -File .\big_run_watchdog.ps1 ^
#     -RunnerArgs "<run_bigmodel_subject.py args>" ^
#     -CheckpointPath experiment-api-claude-sonnet-uniform-result\control\checkpoint.jsonl ^
#     -DoneLines 20
# Defaults: MatchString=run_bigmodel_subject.py, PythonExe=.venv\Scripts\python.exe,
#           StallMinutes=90, CheckSeconds=600, FirstWriteMinutes=40, DoneLines=20

param(
    [Parameter(Mandatory=$true)][string]$RunnerArgs,
    [Parameter(Mandatory=$true)][string]$CheckpointPath,
    [string]$MatchString = "run_bigmodel_subject.py",
    [string]$PythonExe = ".venv\Scripts\python.exe",
    [int]$DoneLines = 20,
    [int]$StallMinutes = 90,
    [int]$CheckSeconds = 600,
    [int]$FirstWriteMinutes = 40
)

$repo      = (Get-Location).Path
$log       = Join-Path $repo "big_watchdog.log"
$pyExe     = Join-Path $repo $PythonExe
if (-not (Test-Path $pyExe)) { $pyExe = $PythonExe }   # allow absolute path input
$watchStart = Get-Date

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

$doneNow = Read-Done
if ($doneNow -ge $DoneLines) {
    Write-Log ("already complete {0}/{1}; nothing to do." -f $doneNow, $DoneLines)
    exit 0
}

function Get-Matching {
    Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
        Where-Object { $_.CommandLine -and $_.CommandLine -like ("*" + $MatchString + "*") }
}

function Start-Runner {
    # powershell wrapper keeps multi-word arguments quoted correctly
    $inner = "& '{0}' {1}" -f $pyExe, $RunnerArgs
    return (Start-Process -FilePath "powershell.exe" `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $inner) `
        -WorkingDirectory $repo -PassThru)
}

# If a runner python is already up, adopt it instead of starting a second one.
$existing = Get-Matching | Select-Object -First 1
if ($existing) {
    Write-Log ("adopting already-running runner PID {0}" -f $existing.ProcessId)
    $proc = Get-Process -Id $existing.ProcessId -ErrorAction SilentlyContinue
} else {
    $proc = Start-Runner
    Write-Log ("launched runner wrapper PID {0}: {1} {2}" -f $proc.Id, $pyExe, $RunnerArgs)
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
    $idleNote = "no checkpoint yet (grace {0} min)" -f $FirstWriteMinutes
    if ($mtime) {
        $idleMin = ((Get-Date) - $mtime).TotalMinutes
        $idleNote = "checkpoint idle {0} min" -f [math]::Round($idleMin, 1)
    } else {
        $idleMin = ((Get-Date) - $watchStart).TotalMinutes
    }

    if (-not $alive) {
        Write-Log ("runner exited on its own (done {0}/{1}); relaunching (restarts={2})." -f $done, $DoneLines, $restarts)
        $proc = Start-Runner
        $restarts++
        Write-Log ("relaunched wrapper PID {0}" -f $proc.Id)
        continue
    }
    if ($mtime) {
        if ($idleMin -gt $StallMinutes) {
            Write-Log ("stalled: {0} (>{1} min); killing matching python processes." -f $idleNote, $StallMinutes)
            Get-Matching | ForEach-Object {
                Write-Log ("kill python PID {0}" -f $_.ProcessId)
                Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
            }
            Start-Sleep -Seconds 20
            if (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) {
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            }
            $proc = Start-Runner
            $restarts++
            Write-Log ("relaunched wrapper PID {0} (restarts={1})" -f $proc.Id, $restarts)
        } else {
            Write-Log ("ok: done {0}/{1}, {2}." -f $done, $DoneLines, $idleNote)
        }
    } else {
        # no checkpoint yet: judge by grace window from watchdog start
        if ($idleMin -gt $FirstWriteMinutes) {
            Write-Log ("no first checkpoint after {0} minutes (> {1}); killing matching python processes." -f [math]::Round($idleMin, 1), $FirstWriteMinutes)
            Get-Matching | ForEach-Object {
                Write-Log ("kill python PID {0}" -f $_.ProcessId)
                Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
            }
            Start-Sleep -Seconds 20
            if (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue) {
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            }
            $proc = Start-Runner
            $restarts++
            Write-Log ("relaunched wrapper PID {0} (restarts={1})" -f $proc.Id, $restarts)
        } else {
            Write-Log ("ok: done {0}/{1}, waiting for first checkpoint ({2})." -f $done, $DoneLines, $idleNote)
        }
    }
}
