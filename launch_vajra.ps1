$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Error "Virtual environment not found at .\.venv. Create it before launching."
}

Write-Host "[VAJRA] Starting Offline Tactical Map & Spatial Console v7 on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000"
& ".\.venv\Scripts\python.exe" "src\day14_tactical_map.py"
