"""评测接口（仅管理员）。

诚实的边界：
- 评测题的增删改查、导入、统计：已完整实现并持久化；
- 启动评测：会真实创建任务（queued → running），然后因为“评分执行器尚未接入”
  标记为 failed 并写明原因；不返回任何准确率、得分或模型答案。
"""

from __future__ import annotations

import logging
import threading
import time

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import SessionLocal, get_db
from app.deps import Principal, require_admin
from app.models import EvalItem, EvalResult, EvalTask
from app.schemas import EvalImportIn, EvalItemIn, EvalRunIn
from app.utils.time import now_iso

router = APIRouter(prefix="/api/eval", tags=["evaluations"])
logger = logging.getLogger(__name__)

EVAL_NOT_IMPLEMENTED = (
    "评测执行器尚未接入：本阶段后端未实现模型调用与自动评分逻辑，因此没有产生任何结果与准确率。"
    "评测题、数据文件与配置已保存，可在后续版本接入后直接运行。"
)


def _serialize_item(row: EvalItem) -> dict:
    files = list(row.files_json or [])
    if not files and row.file_id:
        for fid in [x for x in row.file_id.replace("，", ",").split(",") if x.strip()]:
            files.append({"file_id": fid.strip(), "name": "", "format": "", "size": 0})
    return {
        "id": row.id,
        "question": row.question,
        "category": row.category,
        "difficulty": row.difficulty,
        "dataset": row.dataset,
        "file_id": row.file_id,
        "files": files,
        "standard_answer": row.standard_answer,
        "metrics": list(row.metrics_json or []),
        "scoring": row.scoring,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _stats(db: Session) -> dict:
    rows = db.scalars(select(EvalItem)).all()
    return {
        "total": len(rows),
        "with_answer": sum(1 for r in rows if (r.standard_answer or "").strip()),
        "with_file": sum(1 for r in rows if (r.file_id or "").strip() or (r.files_json or [])),
    }


# --------------------------------------------------------------------------
# 评测题
# --------------------------------------------------------------------------
@router.get("/items")
def list_items(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=200),
    q: str = "",
    _: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    stmt = select(EvalItem)
    count_stmt = select(func.count(EvalItem.id))
    keyword = (q or "").strip()
    if keyword:
        like = f"%{keyword}%"
        cond = (
            EvalItem.question.like(like)
            | EvalItem.id.like(like)
            | EvalItem.category.like(like)
            | EvalItem.dataset.like(like)
        )
        stmt = stmt.where(cond)
        count_stmt = count_stmt.where(cond)

    total = int(db.scalar(count_stmt) or 0)
    rows = db.scalars(stmt.order_by(EvalItem.id).offset((page - 1) * size).limit(size)).all()
    return {
        "items": [_serialize_item(r) for r in rows],
        "total": total,
        "page": page,
        "size": size,
        "stat": _stats(db),
    }


@router.post("/items")
def upsert_item(
    payload: EvalItemIn,
    _: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    item_id = payload.id.strip()
    row = db.get(EvalItem, item_id)
    created = now_iso()
    if row is None:
        row = EvalItem(id=item_id, created_at=created, updated_at=created)
        db.add(row)
    row.question = payload.question.strip()
    row.category = payload.category.strip()
    row.difficulty = payload.difficulty.strip()
    row.dataset = payload.dataset.strip()
    row.file_id = payload.file_id.strip()
    row.files_json = [
        {
            "file_id": str(f.get("file_id") or ""),
            "name": str(f.get("name") or ""),
            "format": str(f.get("format") or ""),
            "size": int(f.get("size") or 0),
        }
        for f in payload.files
        if isinstance(f, dict)
    ]
    row.standard_answer = payload.standard_answer.strip()
    row.metrics_json = payload.metrics
    row.scoring = payload.scoring.strip()
    row.updated_at = now_iso()
    db.commit()
    return {"ok": True, "item": _serialize_item(row)}


def _normalize_import(raw: dict, index: int) -> dict | None:
    """兼容多种字段名（题库模板里是 title/text/cat/metrics.k/base）。"""
    item_id = str(raw.get("id") or raw.get("item_id") or raw.get("key") or "").strip()
    question = str(raw.get("question") or raw.get("text") or raw.get("title") or "").strip()
    if not item_id or not question:
        return None

    metrics_raw = raw.get("metrics") or raw.get("kpis") or []
    base = raw.get("base") if isinstance(raw.get("base"), dict) else {}
    metrics: list[dict] = []
    for m in metrics_raw if isinstance(metrics_raw, list) else []:
        if isinstance(m, str):
            metrics.append({"label": m, "value": "", "tolerance": ""})
            continue
        if not isinstance(m, dict):
            continue
        key = str(m.get("k") or m.get("key") or "")
        label = str(m.get("label") or m.get("name") or key or "")
        value = m.get("value")
        if (value is None or value == "") and key and key in base:
            value = base[key]
        metrics.append(
            {
                "label": label,
                "value": "" if value is None else str(value),
                "tolerance": "" if m.get("tolerance") is None else str(m.get("tolerance")),
            }
        )

    file_ids = raw.get("file_id") or ""
    files = raw.get("files") if isinstance(raw.get("files"), list) else []
    if not files and file_ids:
        files = [
            {"file_id": fid.strip(), "name": "", "format": "", "size": 0}
            for fid in str(file_ids).replace("，", ",").split(",")
            if fid.strip()
        ]

    return {
        "id": item_id,
        "question": question,
        "category": str(raw.get("category") or raw.get("cat") or raw.get("type") or ""),
        "difficulty": str(raw.get("difficulty") or raw.get("level") or ""),
        "dataset": str(raw.get("dataset") or raw.get("data") or raw.get("data_file") or ""),
        "file_id": str(file_ids),
        "files": files,
        "standard_answer": str(raw.get("standard_answer") or raw.get("answer") or ""),
        "metrics": metrics,
        "scoring": str(raw.get("scoring") or raw.get("rubric") or ""),
    }


@router.post("/items/import")
def import_items(
    payload: EvalImportIn,
    _: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    imported = 0
    skipped = 0
    errors: list[str] = []
    for idx, raw in enumerate(payload.items):
        if not isinstance(raw, dict):
            skipped += 1
            continue
        data = _normalize_import(raw, idx)
        if data is None:
            skipped += 1
            errors.append(f"第 {idx + 1} 条缺少 id 或 question，已跳过")
            continue
        row = db.get(EvalItem, data["id"])
        created = now_iso()
        if row is None:
            row = EvalItem(id=data["id"], created_at=created)
            db.add(row)
        row.question = data["question"]
        row.category = data["category"]
        row.difficulty = data["difficulty"]
        row.dataset = data["dataset"]
        row.file_id = data["file_id"]
        row.files_json = data["files"]
        row.standard_answer = data["standard_answer"]
        row.metrics_json = data["metrics"]
        row.scoring = data["scoring"]
        row.updated_at = now_iso()
        imported += 1
    db.commit()
    logger.info("导入评测题：成功 %s，跳过 %s", imported, skipped)
    return {"ok": True, "imported": imported, "skipped": skipped, "errors": errors[:10], "stat": _stats(db)}


@router.delete("/items/{item_id}")
def delete_item(item_id: str, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    row = db.get(EvalItem, item_id)
    if row is None:
        raise HTTPException(status_code=404, detail="评测题不存在")
    db.delete(row)
    db.commit()
    return {"ok": True, "id": item_id}


# --------------------------------------------------------------------------
# 评测任务
# --------------------------------------------------------------------------
def _next_task_id(db: Session) -> str:
    rows = db.scalars(select(EvalTask.task_id)).all()
    max_no = 0
    for tid in rows:
        try:
            max_no = max(max_no, int(tid.rsplit("-", 1)[1]))
        except (IndexError, ValueError):
            continue
    return f"EVALTASK-{max_no + 1:04d}"


def _advance_task(task_id: str) -> None:
    """后台推进：running → failed（写明尚未接入，绝不编造准确率）。"""
    time.sleep(0.6)
    db = SessionLocal()
    try:
        task = db.get(EvalTask, task_id)
        if task is None or task.status in {"completed", "failed", "cancelled"}:
            return
        task.status = "running"
        task.updated_at = now_iso()
        db.commit()
    finally:
        db.close()

    time.sleep(1.2)
    db = SessionLocal()
    try:
        task = db.get(EvalTask, task_id)
        if task is None or task.status in {"completed", "cancelled"}:
            return
        task.status = "failed"
        task.error = EVAL_NOT_IMPLEMENTED
        task.accuracy = None
        task.updated_at = now_iso()
        task.finished_at = now_iso()
        db.commit()
    finally:
        db.close()


def _task_dict(task: EvalTask) -> dict:
    return {
        "task_id": task.task_id,
        "system": task.system,
        "status": task.status,
        "total": task.total,
        "done": task.done,
        "failed": task.failed,
        "accuracy": task.accuracy,
        "error": task.error,
        "items": list(task.items_json or []),
        "started_at": task.started_at,
        "updated_at": task.updated_at,
        "finished_at": task.finished_at,
    }


@router.post("/run", status_code=202)
def run_eval(
    payload: EvalRunIn,
    _: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    total = int(db.scalar(select(func.count(EvalItem.id))) or 0)
    if total == 0:
        raise HTTPException(status_code=409, detail="评测集为空，请先导入或新增评测题目后再运行")

    running = db.scalar(
        select(EvalTask).where(EvalTask.status.in_(["queued", "running"])).limit(1)
    )
    if running is not None:
        raise HTTPException(
            status_code=409,
            detail=f"已有评测任务在执行中（{running.task_id}），请等待其结束",
        )

    task = EvalTask(
        task_id=_next_task_id(db),
        system=payload.system,
        status="queued",
        total=total,
        done=0,
        failed=0,
        accuracy=None,
        error="",
        items_json=[],
        started_at=now_iso(),
        updated_at=now_iso(),
    )
    db.add(task)
    db.commit()

    threading.Thread(target=_advance_task, args=(task.task_id,), daemon=True).start()
    return {
        "task_id": task.task_id,
        "status": "queued",
        "system": task.system,
        "total": total,
        # 验收修复 P3：明确标注这是占位功能，202 只代表"任务已创建"，不代表能算出准确率
        "available": False,
        "not_implemented": EVAL_NOT_IMPLEMENTED,
    }


@router.get("/capabilities")
def capabilities(_: Principal = Depends(require_admin)):
    """评测功能的真实可用范围（P3）：让前端/调用方不用猜哪些接口是真能用的。"""
    return {
        "available": False,
        "not_implemented": EVAL_NOT_IMPLEMENTED,
        "ready": ["GET /api/eval/items", "POST /api/eval/items", "POST /api/eval/items/import",
                  "DELETE /api/eval/items/{item_id}"],
        "placeholder": ["POST /api/eval/run", "GET /api/eval/tasks", "GET /api/eval/tasks/{task_id}",
                        "GET /api/eval/results"],
        "note": "评测题库已真实持久化可用；评分执行器未接入，run 只会创建任务并标记 failed，results 永远为空。",
    }


@router.get("/tasks")
def list_tasks(
    system: str = Query(""),
    limit: int = Query(1, ge=1, le=50),
    _: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    stmt = select(EvalTask)
    if system:
        stmt = stmt.where(EvalTask.system == system)
    rows = db.scalars(stmt.order_by(EvalTask.task_id.desc()).limit(limit)).all()
    items = [_task_dict(t) for t in rows]
    return {"items": items, "total": len(items), "task": items[0] if items else None}


@router.get("/tasks/{task_id}")
def get_task(task_id: str, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    task = db.get(EvalTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="评测任务不存在")
    return _task_dict(task)


# --------------------------------------------------------------------------
# 评测结果
# --------------------------------------------------------------------------
@router.get("/results")
def list_results(
    system: str = Query("agent"),
    _: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    rows = db.scalars(
        select(EvalResult).where(EvalResult.system == system).order_by(EvalResult.id.desc()).limit(500)
    ).all()
    items = [
        {
            "item_id": r.item_id,
            "question": r.question,
            "output": r.output,
            "standard_answer": r.standard_answer,
            "score": r.score,
            "passed": r.passed,
            "created_at": r.created_at,
        }
        for r in rows
    ]
    total = len(items)
    passed = sum(1 for i in items if i["passed"] is True)
    accuracy = (passed / total) if total else None
    return {
        "system": system,
        "items": items,
        "total": total,
        "passed": passed if total else None,
        "accuracy": accuracy,
        "updated_at": items[0]["created_at"] if items else None,
        # P3：results 永远是空的——评分执行器未接入，不能让人误以为是"评测全挂了"
        "available": False,
        "not_implemented": EVAL_NOT_IMPLEMENTED,
    }
