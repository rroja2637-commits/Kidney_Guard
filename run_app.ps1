# Kidney Guard - PowerShell Launcher
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "              KIDNEY GUARD - MEDICAL AI DASHBOARD" -ForegroundColor White
Write-Host "  AI-Based Kidney Stone Detection & Localization Research Prototype" -ForegroundColor Yellow
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host ""

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$PythonExe = Join-Path $ScriptDir ".venv\Scripts\python.exe"
if (-Not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "[INFO] Starting FastAPI server on http://127.0.0.1:8000..." -ForegroundColor Green
Write-Host "[INFO] Press Ctrl+C in this console to terminate." -ForegroundColor Gray
Write-Host ""

Start-Process "http://127.0.0.1:8000"

& $PythonExe -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend --reload --reload-dir backend --reload-exclude "*uploads*" --reload-exclude "*.db*"
