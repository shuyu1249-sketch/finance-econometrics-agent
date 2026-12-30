@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo  Step 1/4  Check Python
echo ============================================
where python >nul 2>nul
if errorlevel 1 (
  where py >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10+ and tick "Add python.exe to PATH".
    pause
    exit /b 1
  )
  set "PYTHON_CMD=py -3"
) else (
  set "PYTHON_CMD=python"
)

%PYTHON_CMD% -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python 3.10 or newer is required.
  pause
  exit /b 1
)

echo ============================================
echo  Step 2/4  Create virtual environment (.venv)
echo ============================================
if not exist ".venv\Scripts\python.exe" (
  %PYTHON_CMD% -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Failed to create .venv.
    pause
    exit /b 1
  )
) else (
  echo .venv already exists, reuse it.
)

echo.
echo ============================================
echo  Step 3/4  Install dependencies
echo ============================================
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 echo [WARN] pip upgrade failed, continue.

echo Installing backend dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [WARN] Default PyPI failed, retrying Tsinghua mirror...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 (
    echo [ERROR] Backend dependency installation failed.
    pause
    exit /b 1
  )
)

echo Installing executor dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements-executor.txt
if errorlevel 1 (
  echo [WARN] Default PyPI failed, retrying Tsinghua mirror...
  ".venv\Scripts\python.exe" -m pip install -r requirements-executor.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 (
    echo [ERROR] Executor dependency installation failed.
    echo         If scipy/statsmodels has no wheel for your Python, use Python 3.13.
    pause
    exit /b 1
  )
)

echo ============================================
echo  Step 4/4  Create .env from .env.example
echo ============================================
if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo .env created. Fill in DEEPSEEK_API_KEY before running a real task.
) else (
  echo .env already exists, keep it.
)

echo.
echo Done. Next: double click 一键启动-local.bat
pause
exit /b 0
