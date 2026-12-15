$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Error "Virtual environment not found at .\.venv. Create it before launching."
}

Write-Host "[VAJRA] Starting Authenticated Fleet & Audit Command Console v11 on http://127.0.0.1:8000 (LAN 0.0.0.0:8000) ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:8000"
& ".\.venv\Scripts\python.exe" "src\day18_secure_command.py"
