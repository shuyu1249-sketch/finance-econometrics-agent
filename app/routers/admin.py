"""后台概览接口（仅管理员）：统计全部来自数据库，不做任何估算。"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import check_database, get_db
from app.deps import Principal, require_admin
from app.models import EvalItem, EvalResult, Experiment, ModelConfig, ModelRun, Rule
from app.services import executor
from app.services import experiment_service as exp_svc

router = APIRouter(prefix="/api/admin", tags=["admin"])

FAILED_STATUS = {"failed", "error", "timeout"}


@router.get("/overview")
def overview(_: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    models = db.scalars(select(ModelConfig)).all()
    enabled_models = [m for m in models if m.enabled]

    total_exp = int(db.scalar(select(func.count(Experiment.id))) or 0)
    succeeded = int(
        db.scalar(select(func.count(Experiment.id)).where(Experiment.status == "succeeded")) or 0
    )
    failed = int(
        db.scalar(
            select(func.count(Experiment.id)).where(Experiment.status.in_(list(FAILED_STATUS) + ["cancelled"]))
        )
        or 0
    )
    running = int(
        db.scalar(select(func.count(Experiment.id)).where(Experiment.status.in_(["queued", "running"]))) or 0
    )

    rules = db.scalars(select(Rule)).all()

    eval_items = db.scalars(select(EvalItem)).all()
    eval_total = len(eval_items)
    eval_with_answer = sum(1 for it in eval_items if (it.standard_answer or "").strip())
    eval_with_file = sum(
        1 for it in eval_items if (it.file_id or "").strip() or (it.files_json or [])
    )
    evaluated = int(db.scalar(select(func.count(func.distinct(EvalResult.item_id)))) or 0)

    recent = db.scalars(select(Experiment).order_by(Experiment.id.desc()).limit(10)).all()
    recent_items = []
    for exp in recent:
        ok, fail = exp_svc.count_run_status(db, exp.experiment_id)
        recent_items.append(exp_svc.build_summary(exp, ok, fail))

    exec_info = executor.self_test()
    db_ok = check_database()

    return {
        "models": {
            "total": len(models),
            "enabled": len(enabled_models),
            "online": sum(1 for m in models if m.enabled and m.status == "online"),
        },
        "service": {
            "status": "ok" if (db_ok and exec_info.get("ok")) else "degraded",
            "version": settings.app_version,
            "executor": bool(exec_info.get("ok")),
            "database": db_ok,
        },
        "experiments": {
            "total": total_exp,
            "succeeded": succeeded,
            "failed": failed,
            "running": running,
        },
        "rules": [
            {"key": r.key, "name": r.name, "version": r.version, "updated": r.updated_at} for r in rules
        ],
        "eval": {
            "total": eval_total,
            "with_answer": eval_with_answer,
            "with_file": eval_with_file,
            "evaluated": evaluated,
        },
        "recent_experiments": recent_items,
    }
