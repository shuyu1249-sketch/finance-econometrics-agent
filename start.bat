@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Financial Econometrics Agent - Server
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
  echo [ERROR] .venv not found.
  echo         Run install.bat first, or use 一键启动-local.bat.
  pause
  exit /b 1
)

"%PY%" -c "import fastapi, uvicorn, sqlalchemy, pandas, numpy, scipy, statsmodels, linearmodels, arch, docx, pypdf" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Dependencies are incomplete, usually scipy/statsmodels is missing.
  echo         Run install.bat to install both requirements files, then retry.
  pause
  exit /b 1
)

if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo [INFO] Created .env from .env.example.
)

echo ============================================================
echo   Financial Econometrics Agent - server
echo ============================================================
echo.
echo   Web:    http://127.0.0.1:8000/
echo   API:    http://127.0.0.1:8000/docs
echo   Health: http://127.0.0.1:8000/api/health
echo.
echo   Stop: Ctrl+C, or close this window.
echo ------------------------------------------------------------
echo.

start "" /min "%PY%" open_browser.py 6 http://127.0.0.1:8000/
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000

echo.
echo Server stopped.
pause
exit /b 0
