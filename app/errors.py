"""统一错误处理：所有错误都返回 {"detail": "中文说明"}，前端直接展示。"""

from __future__ import annotations

import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


def _detail_of(exc: StarletteHTTPException) -> str:
    detail = exc.detail
    if isinstance(detail, str):
        return detail
    return str(detail)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        resp = JSONResponse(status_code=exc.status_code, content={"detail": _detail_of(exc)})
        if exc.headers:
            for k, v in exc.headers.items():
                resp.headers[k] = v
        return resp

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err.get("loc", []) if x not in ("body", "query", "path"))
            msg = err.get("msg", "参数不合法")
            parts.append(f"{loc or '请求体'}：{msg}" if loc else msg)
        return JSONResponse(
            status_code=422,
            content={"detail": "参数校验失败：" + "；".join(parts[:5])},
        )

    @app.exception_handler(SQLAlchemyError)
    async def _db_error(request: Request, exc: SQLAlchemyError):
        trace_id = uuid.uuid4().hex[:8]
        logger.exception("数据库异常 [%s] %s %s", trace_id, request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": f"数据库操作失败（追踪号 {trace_id}），请查看后端日志"},
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        trace_id = uuid.uuid4().hex[:8]
        logger.exception("未捕获异常 [%s] %s %s", trace_id, request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": f"服务器内部错误（追踪号 {trace_id}），请查看后端日志"},
        )
