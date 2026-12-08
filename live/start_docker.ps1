# Starts Docker Desktop on this machine despite the "unix socket cannot be removed" crash.
#
# Why: Docker Desktop 4.86 listens on unix sockets under %LOCALAPPDATA%\Docker\run and
# %LOCALAPPDATA%\docker-secrets-engine. If the app was killed or crashed, the leftover socket files cannot be
# deleted on this Windows build (error "The file cannot be accessed by the system"), so the next start aborts with
# "initializing Inference manager / Secrets Engine: listening on unix://...: remove ...: The file cannot be accessed".
# Renaming the PARENT folder works even though the files inside cannot be deleted, and Docker recreates the folder.
# Nothing in Docker's data (docker_data.vhdx, images, volumes) is touched.
#
#   powershell -ExecutionPolicy Bypass -File start_docker.ps1
$ErrorActionPreference = "Stop"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"

Get-Process "Docker Desktop", "com.docker.backend", "com.docker.build" -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 3

foreach ($dir in "$env:LOCALAPPDATA\Docker\run", "$env:LOCALAPPDATA\docker-secrets-engine") {
    if (Test-Path -LiteralPath $dir) {
        $new = "$(Split-Path $dir -Leaf).stale_$stamp"
        Rename-Item -LiteralPath $dir -NewName $new
        Write-Output "moved aside: $dir -> $new"
    }
}

Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
Write-Output "Docker Desktop started; waiting for the engine (up to 5 min)..."
$deadline = (Get-Date).AddMinutes(5)
while ((Get-Date) -lt $deadline) {
    Start-Sleep 5
    $v = & docker info --format "{{.ServerVersion}}" 2>$null
    if ($LASTEXITCODE -eq 0 -and $v) { Write-Output "engine up: Docker $v"; exit 0 }
}
Write-Output "engine did not come up in 5 minutes; see %LOCALAPPDATA%\Docker\log\host\com.docker.backend.exe.log"
exit 1
