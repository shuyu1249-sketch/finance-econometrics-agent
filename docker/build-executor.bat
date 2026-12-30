@echo off
chcp 65001 >nul
REM A9 执行器镜像构建脚本（Windows）
REM 用法：双击本文件，或在 houduan 目录执行 docker\build-executor.bat
REM 前置条件：已安装并启动 Docker Desktop（右键托盘图标能看到 Running）

cd /d "%~dp0.."

echo [1/3] 检查 Docker 是否可用 ...
docker info --format "{{.ServerVersion}}" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [失败] Docker 守护进程不可用。
    echo        请先启动 Docker Desktop，等托盘图标显示 Running 后重试。
    exit /b 1
)

echo [2/3] 构建镜像 fma-executor:py313 ...
docker build -f docker/executor.Dockerfile -t fma-executor:py313 .
if errorlevel 1 (
    echo [失败] 镜像构建失败，请检查网络（pip 需要能访问 PyPI）。
    exit /b 1
)

echo [3/3] 自检镜像 ...
docker run --rm --network none fma-executor:py313 python -c "import pandas,statsmodels,linearmodels,arch,matplotlib;print('executor image ok')"
if errorlevel 1 (
    echo [失败] 镜像自检未通过。
    exit /b 1
)

echo.
echo 完成。接下来把 .env 里的 EXECUTOR_MODE 改成 docker 并重启后端即可。
