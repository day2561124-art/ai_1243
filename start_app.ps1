$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $projectRoot ".venv\Scripts\python.exe"
$appFile = Join-Path $projectRoot "main.py"

if (-not (Test-Path $pythonExe)) {
    Write-Host "Virtual environment Python not found: $pythonExe" -ForegroundColor Red
    exit 1
}

Set-Location $projectRoot
Write-Host "Starting Streamlit app..." -ForegroundColor Cyan
Write-Host "Open http://127.0.0.1:8501 after startup." -ForegroundColor Green

& $pythonExe -m streamlit run $appFile --server.address 127.0.0.1 --server.port 8501 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false
