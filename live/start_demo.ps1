# One command to start the live federated demo and open it in the browser.
#   powershell -ExecutionPolicy Bypass -File live\start_demo.ps1            (Docker: 8 hospital containers + server)
#   powershell -ExecutionPolicy Bypass -File live\start_demo.ps1 -Local     (no Docker: same code as plain processes)
# Options: -NoBrowser (do not open a browser), -Port 8080 (Local mode only; the Docker port is fixed in docker-compose.yml)
# If the Docker engine is not running it is started with start_docker.ps1 (which handles the stale-socket crash). If
# Docker still cannot start, the script falls back to Local mode instead of failing.
param([switch]$Local, [switch]$NoBrowser, [int]$Port = 8080,
      [string]$PythonExe = "C:\Users\tejan\ra-train\venv\Scripts\python.exe")
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot

function Test-Engine {
    # `docker info` blocks while Docker Desktop is starting, so ask it from a job and give up after 15 s
    $j = Start-Job { & docker info --format "{{.ServerVersion}}" 2>$null; $LASTEXITCODE }
    if (-not (Wait-Job $j -Timeout 15)) { Stop-Job $j; Remove-Job $j -Force; return $false }
    $r = @(Receive-Job $j); Remove-Job $j -Force
    return ($r.Count -ge 2 -and $r[-1] -eq 0)
}
function Wait-Hospitals([int]$port, [int]$seconds = 90) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $s = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/state" -TimeoutSec 5
            if ($s.registered -ge $s.expected) { return $true }
        } catch {}
        Start-Sleep 2
    }
    return $false
}

if (-not $Local) {
    if (-not (Test-Engine)) {
        Write-Output "Docker engine is not running; starting Docker Desktop (this can take a minute or two)..."
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $here "start_docker.ps1")
        if ($LASTEXITCODE -ne 0 -or -not (Test-Engine)) {
            Write-Output "Docker did not come up; falling back to Local mode."
            $Local = $true
        }
    }
}

if ($Local) {
    Write-Output "Starting the demo as local processes (no Docker) on port $Port ..."
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "run_local.py" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Start-Process -FilePath $PythonExe -ArgumentList "run_local.py", "--port", $Port, "--latency-ms", 350 -WorkingDirectory $here -WindowStyle Hidden
    $url = "http://localhost:$Port/"
    $ok = Wait-Hospitals $Port
} else {
    Write-Output "Starting 8 hospital containers + server ..."
    Push-Location $here
    & docker compose up -d --build
    $code = $LASTEXITCODE
    Pop-Location
    if ($code -ne 0) { throw "docker compose failed (exit $code); try: start_demo.ps1 -Local" }
    $url = "http://localhost:8080/"
    $ok = Wait-Hospitals 8080
}

if ($ok) { Write-Output "Demo ready: $url  (8/8 hospitals connected)" }
else { Write-Output "Server is up but not all hospitals connected yet: $url" }
if (-not $NoBrowser) { Start-Process $url }
