@echo off
title Kidney Guard AI - Public HTTPS Tunnel
echo =====================================================================
echo           KIDNEY GUARD - PUBLIC INTERNET TUNNEL LAUNCHER
echo =====================================================================
echo.
echo This script exposes your local Kidney Guard instance to the public
echo internet over secure Cloudflare HTTPS so reviewers, examiners, and
echo doctors can access it worldwide without opening ports or firewall.
echo.
cd /d "%~dp0"

IF EXIST "cloudflared.exe" (
    echo [INFO] Found local cloudflared.exe. Launching Cloudflare HTTPS Tunnel...
    cloudflared.exe tunnel --url http://127.0.0.1:8000
    goto end
)

where cloudflared >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [INFO] System cloudflared detected. Launching Cloudflare Tunnel...
    cloudflared tunnel --url http://127.0.0.1:8000
    goto end
)

echo [INFO] Falling back to LocalTunnel (npx localtunnel)...
npx -y localtunnel --port 8000 --subdomain kidney-guard-ai

:end
pause
