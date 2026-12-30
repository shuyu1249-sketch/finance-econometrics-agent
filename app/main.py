"""FastAPI 应用入口。

启动方式（Windows PowerShell）：
    .\\.venv\\Scripts\\Activate.ps1
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

启动后：
- 前端页面：http://127.0.0.1:8000/
- 健康检查：http://127.0.0.1:8000/api/health
- 接口文档：http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import init_db, session_scope
from app.errors import install_error_handlers
from app.routers import admin, auth, evaluations, experiments, files, health, models, rules
from app.seed import seed_all
from app.services import executor
from app.services.runner import reset_stale_experiments, runner

logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
)
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with session_scope() as db:
        seed_all(db)
    interrupted = reset_stale_experiments()
    if interrupted:
        logger.warning("检测到 %s 个未完成任务，已标记为 error（重启中断，不会伪装成功）", interrupted)
    # 验收修复 P2-2：启动时检查执行环境（关键：docker 模式的 Docker 可用性）。
    # 只提示、不自动降级，也不阻止服务启动——前端/历史记录仍可正常访问。
    precheck = executor.startup_precheck()
    app.state.executor_precheck = precheck
    banner = (
        "\n"
        "==================== 执行器启动预检 ====================\n"
        f"模式：{precheck['mode']}\n"
        f"结论：{'不可用（任务会失败）' if precheck['blocking'] else '可用'}\n"
        f"说明：{precheck['message']}\n"
        f"安全差异：{precheck['security']}\n"
        "=======================================================\n"
    )
    if precheck["level"] == "error":
        logger.error(banner)
    elif precheck["level"] == "warning":
        logger.warning(banner)
    else:
        logger.info(banner)
    runner.start()
    logger.info("%s v%s 已启动", settings.app_name, settings.app_version)
    try:
        yield
    finally:
        runner.stop()
        logger.info("服务已停止")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="金融计量分析多模型 Agent 后端（任务接收 / 文件上传 / SSE / 鉴权）",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

install_error_handlers(app)

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(files.router)
app.include_router(experiments.router)
app.include_router(models.router)
app.include_router(rules.router)
app.include_router(admin.router)
app.include_router(evaluations.router)


@app.middleware("http")
async def access_log(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Backend-Version", settings.app_version)
    return response


# --------------------------------------------------------------------------
# 前端静态页面（同源部署，前端里的 /api 相对路径可直接用）
# --------------------------------------------------------------------------
STATIC_INDEX = settings.static_path / "index.html"

if settings.static_path.exists():
    app.mount("/static", StaticFiles(directory=str(settings.static_path)), name="static")


@app.get("/", include_in_schema=False)
def index_page():
    if STATIC_INDEX.exists():
        return FileResponse(str(STATIC_INDEX))
    return JSONResponse(
        {
            "message": "后端已启动，但未找到前端页面",
            "hint": f"请把 index.html 放到 {settings.static_path}，或直接访问 /docs 测试接口",
            "health": "/api/health",
            "docs": "/docs",
        }
    )


@app.get("/index.html", include_in_schema=False)
def index_page_alias():
    return index_page()


@app.get("/api", include_in_schema=False)
def api_root():
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }
