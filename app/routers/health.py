"""健康检查：前端用它判断服务、执行器、上传、数据库与模型是否可用。

所有字段都是真实检测结果：
- database：执行一次 SELECT 1
- upload：在 uploads 目录真实写一个临时文件再删除
- executor：真实启动子进程跑一段 Python（结果缓存 30 秒）
- models_online：模型目录里状态为 online 且已启用的数量（没配密钥就是 0）
"""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.config import settings
from app.database import check_database, get_db
from app.services import executor, model_service
from app.utils.time import now_iso

router = APIRouter(prefix="/api", tags=["health"])
logger = logging.getLogger(__name__)


def _upload_writable() -> tuple[bool, str]:
    try:
        root = settings.upload_path
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".health-{uuid.uuid4().hex[:8]}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True, ""
    except Exception as exc:  # pragma: no cover
        return False, str(exc)


@router.get("/health")
def health(db: Session = Depends(get_db)):
    db_ok = check_database()
    upload_ok, upload_err = _upload_writable()
    exec_info = executor.self_test()
    precheck = executor.startup_precheck()
    models_online = model_service.online_count(db) if db_ok else 0
    models_total = len(model_service.admin_list(db)) if db_ok else 0

    status = "ok" if (db_ok and upload_ok and exec_info.get("ok")) else "degraded"

    return {
        "status": status,
        "ok": status == "ok",
        "api": "ok",
        "version": settings.app_version,
        "database": db_ok,
        "upload": upload_ok,
        "upload_error": upload_err,
        "executor": bool(exec_info.get("ok")),
        "executor_info": {
            "python": exec_info.get("python", ""),
            "detail": exec_info.get("detail", ""),
            "duration_ms": exec_info.get("duration_ms"),
            "enabled": settings.executor_enabled,
            # 验收修复 P2-2：模式、启动预检结论与两种模式的安全差异（只增字段，不破坏旧契约）
            "mode": precheck.get("mode", ""),
            "docker_available": precheck.get("docker_available"),
            "security": precheck.get("security", ""),
            "startup": {
                "blocking": bool(precheck.get("blocking")),
                "level": precheck.get("level", ""),
                "message": precheck.get("message", ""),
            },
        },
        "models_online": models_online,
        "models_total": models_total,
        "storage": {
            "upload_dir": str(settings.upload_path),
            "max_upload_mb": settings.max_upload_size_mb,
        },
        "time": now_iso(),
    }
