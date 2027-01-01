@echo off
setlocal
title Groova Studio (127.0.0.1:7860)
set "ROOT=%~dp0"
if not defined HF_HOME set "HF_HOME=%ROOT%.hf-cache"
if not defined HF_HUB_CACHE set "HF_HUB_CACHE=%ROOT%.hf-cache\hub"
if not defined GROOVA_PORT set "GROOVA_PORT=7860"

set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ========================================================
echo   Groova Studio - Local 48 kHz Music Generator UI
echo   URL: http://127.0.0.1:%GROOVA_PORT%
echo   Binds to localhost only (127.0.0.1)
echo ========================================================
echo.
echo Starting server and opening browser...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:%GROOVA_PORT%"
"%PY%" "%ROOT%studio\server.py"
pause
