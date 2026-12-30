# A9 Python 执行器镜像：只装分析库，不含后端代码、不含 .env、不含密钥
#
# 构建（在 houduan 目录下）：
#   docker build -f docker/executor.Dockerfile -t fma-executor:py313 .
# 或双击 docker\build-executor.bat
#
# 运行说明：执行器用 --network none / --read-only / 只挂载工作目录 的方式启动，
# 见 docker/README.md。

FROM python:3.13-slim

# 中文字体（模型代码画图时中文标题不至于全是豆腐块）+ 时区
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-wqy-zenhei tzdata \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/.mplconfig \
    HOME=/tmp \
    LANG=C.UTF-8

# 只装执行环境依赖（不含 fastapi / sqlalchemy / httpx 等后端依赖）
COPY requirements-executor.txt /tmp/requirements-executor.txt
RUN pip install --no-cache-dir -r /tmp/requirements-executor.txt \
    && rm -f /tmp/requirements-executor.txt

# 非 root 用户执行（容器里再降一层权限）
RUN useradd -m -u 10001 runner
USER 10001

WORKDIR /work

# 实际执行时由执行器传入：python -X utf8 -I -B /work/main.py
CMD ["python", "-X", "utf8", "-c", "print('fma-executor ready')"]
