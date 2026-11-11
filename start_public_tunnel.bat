@echo off
title Kidney Guard AI - Public HTTPS Tunnel
echo =====================================================================
echo           KIDNEY GUARD - PUBLIC INTERNET TUNNEL LAUNCHER
echo =====================================================================
echo.
echo This script exposes your local Kidney Guard instance to the public
echo internet over secure HTTPS so college reviewers or external users
echo can access it from any browser worldwide.
echo.
echo Make sure Kidney Guard is running (run_app.bat) on port 8000 first!
echo.
pause

echo.
echo [1/2] Checking for Cloudflare tunnel (cloudflared)...
where cloudflared >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [INFO] cloudflared detected. Launching Cloudflare Quick Tunnel...
    cloudflared tunnel --url http://127.0.0.1:8000
    goto end
)

echo [INFO] cloudflared not found in PATH.
echo [2/2] Launching public tunnel using LocalTunnel (npx localtunnel)...
npx -y localtunnel --port 8000

:end
pause
