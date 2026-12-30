@echo off
setlocal EnableExtensions
chcp 65001 >nul
title Financial Econometrics Agent - Local One-Click Start
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
set "NEED_SETUP=0"
set "PYTHON_CMD=python"

if not exist "%PY%" set "NEED_SETUP=1"

if "%NEED_SETUP%"=="0" (
  "%PY%" -c "import fastapi, uvicorn, sqlalchemy, pandas, numpy, scipy, statsmodels, linearmodels, arch, docx, pypdf" >nul 2>nul
  if errorlevel 1 set "NEED_SETUP=1"
)

if "%NEED_SETUP%"=="1" (
  echo.
  echo [SETUP] Python environment is missing or incomplete.
  echo [SETUP] Creating .venv and installing dependencies. First run may take several minutes.
  echo.
  call :setup
  if errorlevel 1 (
    echo.
    echo [ERROR] Environment setup failed.
    echo         1. Install Python 3.10 or newer and add it to PATH.
    echo         2. Run install.bat and check the pip error message.
    echo         3. If scipy/statsmodels has no wheel, use Python 3.13.
    echo.
    pause
    exit /b 1
  )
)

if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo [INFO] Created .env from .env.example. Fill in DEEPSEEK_API_KEY before running a real task.
)

set "EXECUTOR_MODE=local"
set "EXECUTOR_ALLOW_INSECURE_LOCAL=true"

echo ============================================================
echo   Financial Econometrics Agent
echo   Mode: local (NOT a sandbox; trusted local use only)
echo   Web:  http://127.0.0.1:8000/
echo   API:  http://127.0.0.1:8000/docs
echo   Stop: Ctrl+C, or close this window
echo ============================================================
echo.

start "" /min "%PY%" open_browser.py 8 http://127.0.0.1:8000/
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000

echo.
echo Server stopped.
pause
exit /b 0

:setup
where python >nul 2>nul
if errorlevel 1 (
  where py >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    exit /b 1
  )
  set "PYTHON_CMD=py -3"
)

%PYTHON_CMD% -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python 3.10 or newer is required.
  exit /b 1
)

if not exist "%PY%" (
  echo [SETUP] Creating virtual environment...
  %PYTHON_CMD% -m venv .venv
  if errorlevel 1 exit /b 1
)

echo [SETUP] Upgrading pip...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 (
  echo [WARN] pip upgrade failed, continue with the existing pip.
)

echo [SETUP] Installing backend dependencies...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [WARN] Default PyPI failed, retrying Tsinghua mirror...
  "%PY%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 exit /b 1
)

echo [SETUP] Installing executor dependencies (scipy/statsmodels/linearmodels/arch)...
"%PY%" -m pip install -r requirements-executor.txt
if errorlevel 1 (
  echo [WARN] Default PyPI failed, retrying Tsinghua mirror...
  "%PY%" -m pip install -r requirements-executor.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 exit /b 1
)

"%PY%" -c "import fastapi, uvicorn, sqlalchemy, pandas, numpy, scipy, statsmodels, linearmodels, arch, docx, pypdf" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Dependency check still fails after installation.
  "%PY%" -c "import sys; print(sys.version)"
  exit /b 1
)
echo [SETUP] Environment ready.
exit /b 0
