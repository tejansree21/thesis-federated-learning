# Stops the live demo (containers and/or local processes). Docker Desktop itself is left running.
$here = $PSScriptRoot
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "run_local.py|hospital.py|server.py" -and $_.Name -match "python" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Output "stopped local process $($_.ProcessId)" }
function Test-Engine {
    # `docker info` blocks while Docker Desktop is starting, so ask it from a job and give up after 15 s
    $j = Start-Job { & docker info --format "{{.ServerVersion}}" 2>$null; $LASTEXITCODE }
    if (-not (Wait-Job $j -Timeout 15)) { Stop-Job $j; Remove-Job $j -Force; return $false }
    $r = @(Receive-Job $j); Remove-Job $j -Force
    return ($r.Count -ge 2 -and $r[-1] -eq 0)
}
if (Test-Engine) {
    Push-Location $here; & docker compose down; Pop-Location
} else { Write-Output "Docker engine not running; nothing to stop there." }
