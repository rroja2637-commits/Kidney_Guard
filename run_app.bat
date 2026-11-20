@echo off
title Kidney Guard AI - Web Application
echo =====================================================================
echo               KIDNEY GUARD - MEDICAL AI DASHBOARD
echo   AI-Based Kidney Stone Detection & Localization Research Prototype
echo =====================================================================
echo.
cd /d "%~dp0"

IF EXIST .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
) ELSE (
    echo [WARNING] .venv not found. Using system Python...
)

echo [INFO] Starting FastAPI server on http://127.0.0.1:8000...
echo [INFO] Press Ctrl+C to stop the server.
echo.

start "" "http://127.0.0.1:8000"

python -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend --reload --reload-dir backend --reload-exclude "*uploads*" --reload-exclude "*.db*"
pause
