# Starts the EchoMind agent service and desktop app together for local development.
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$agentDir = Join-Path $repoRoot "services\agent"
$desktopDir = Join-Path $repoRoot "desktop-app"
$venvPython = Join-Path $agentDir ".venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating Python virtual environment for the agent service..."
    python -m venv (Join-Path $agentDir ".venv")
    & (Join-Path $agentDir ".venv\Scripts\pip.exe") install -r (Join-Path $agentDir "requirements.txt")
}

$agentProcess = Start-Process -PassThru -NoNewWindow `
    -FilePath $venvPython `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8765" `
    -WorkingDirectory $agentDir

Write-Host "Agent service running (pid $($agentProcess.Id)). Starting desktop app..."

try {
    Push-Location $desktopDir
    npm start
} finally {
    Pop-Location
    Stop-Process -Id $agentProcess.Id -Force -ErrorAction SilentlyContinue
}
