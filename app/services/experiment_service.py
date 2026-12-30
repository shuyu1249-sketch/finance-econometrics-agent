"""实验任务服务：编号生成、入库、快照组装、事件写入、取消、列表。"""

from __future__ import annotations

import logging
import threading
from datetime import datetime

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.deps import Principal
from app.models import (
    Experiment,
    ExperimentEvent,
    ExperimentFile,
    ModelRun,
    Rule,
    UploadedFile,
)
from app.services import file_service, result_view
from app.utils import redact
from app.utils.time import now_iso

logger = logging.getLogger(__name__)

TERMINAL_STATUS = {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}
ACTIVE_STATUS = {"queued", "running"}
# 暂停等待用户补充信息：非终态、不计失败，补充后可继续同一个任务
PAUSED_STATUS = {"awaiting_input"}

# 与前端 STEPS 完全一致的步骤定义
STEP_DEFS = [
    ("accept", "接收用户任务"),
    ("read_data", "读取上传数据"),
    ("load_rules", "加载后台规则"),
    ("generate_code", "大模型生成 Python 代码"),
    ("execute_code", "Python 代码执行"),
    ("inspect", "检查运行结果"),
    ("fix_code", "大模型修正代码"),
    ("validate", "结果校验"),
    ("finalize", "输出最终答案"),
]
STEP_LABELS = dict(STEP_DEFS)

_event_lock = threading.Lock()


def new_steps() -> list[dict]:
    return [
        {
            "key": key,
            "label": label,
            "status": "pending",
            "message": "",
            "started_at": "",
            "ended_at": "",
            "duration_ms": None,
        }
        for key, label in STEP_DEFS
    ]


def set_step(steps: list[dict], key: str, status: str, message: str = "", duration_ms: int | None = None) -> None:
    for step in steps:
        if step["key"] == key:
            step["status"] = status
            if message:
                step["message"] = message
            if status == "running" and not step["started_at"]:
                step["started_at"] = now_iso()
            if status in {"done", "err", "skipped"}:
                step["ended_at"] = now_iso()
            if duration_ms is not None:
                step["duration_ms"] = duration_ms
            return


# --------------------------------------------------------------------------
# 编号
# --------------------------------------------------------------------------
def next_experiment_id(db: Session) -> str:
    today = datetime.now().strftime("%Y%m%d")
    prefix = f"EXP{today}-"
    rows = db.scalars(
        select(Experiment.experiment_id).where(Experiment.experiment_id.like(f"{prefix}%"))
    ).all()
    max_no = 0
    for rid in rows:
        try:
            max_no = max(max_no, int(rid.rsplit("-", 1)[1]))
        except (IndexError, ValueError):
            continue
    return f"{prefix}{max_no + 1:04d}"


# --------------------------------------------------------------------------
# 创建
# --------------------------------------------------------------------------
def create_experiment(
    db: Session,
    principal: Principal,
    *,
    question_text: str,
    question_file: UploadedFile | None,
    data_files: list[dict],
    model_ids: list[str],
    options: dict,
) -> Experiment:
    for _ in range(5):
        experiment_id = next_experiment_id(db)
        exp = Experiment(
            experiment_id=experiment_id,
            owner_user_id=principal.id,
            status="queued",
            question_text=question_text,
            question_file_id=question_file.file_id if question_file else None,
            question_file_name=question_file.original_name if question_file else None,
            models_json=list(model_ids),
            options_json=options,
            created_at=now_iso(),
            event_seq=0,
        )
        db.add(exp)
        try:
            db.flush()
        except IntegrityError:
            db.rollback()
            continue

        if question_file is not None:
            db.add(
                ExperimentFile(
                    experiment_id=experiment_id,
                    file_id=question_file.file_id,
                    role="question",
                    name=question_file.original_name,
                    format=question_file.ext,
                    size=question_file.size,
                    rows=question_file.rows,
                    cols=question_file.cols,
                )
            )
        for f in data_files:
            db.add(
                ExperimentFile(
                    experiment_id=experiment_id,
                    file_id=f["file_id"],
                    role="data",
                    name=f.get("name") or "",
                    format=f.get("format") or "",
                    size=int(f.get("size") or 0),
                    rows=f.get("rows"),
                    cols=f.get("cols"),
                )
            )
        for mid in model_ids:
            db.add(
                ModelRun(
                    experiment_id=experiment_id,
                    model_id=mid,
                    model_name="",
                    status="queued",
                    steps_json=new_steps(),
                    attempts_json=[],
                    metrics_json=[],
                )
            )
        db.commit()
        emit_event(db, experiment_id, "snapshot", build_snapshot(db, exp))
        logger.info("任务已创建 %s（用户 %s，模型 %s）", experiment_id, principal.public_id, model_ids)
        return exp
    raise RuntimeError("生成实验编号失败，请稍后重试")


# --------------------------------------------------------------------------
# 事件
# --------------------------------------------------------------------------
def emit_event(db: Session, experiment_id: str, event: str, data: dict) -> ExperimentEvent | None:
    """写入事件日志（事件 id 稳定：<experiment_id>-<6 位序号>），并立即可被 SSE 读到。"""
    with _event_lock:
        for _ in range(5):
            try:
                db.execute(
                    update(Experiment)
                    .where(Experiment.experiment_id == experiment_id)
                    .values(event_seq=Experiment.event_seq + 1)
                )
                seq = db.scalar(
                    select(Experiment.event_seq).where(Experiment.experiment_id == experiment_id)
                )
                if seq is None:
                    db.rollback()
                    return None
                row = ExperimentEvent(
                    experiment_id=experiment_id,
                    seq=int(seq),
                    event=event,
                    data_json=data,
                    created_at=now_iso(),
                )
                db.add(row)
                db.commit()
                return row
            except IntegrityError:
                db.rollback()
                continue
            except Exception:
                db.rollback()
                logger.exception("写入事件失败 %s %s", experiment_id, event)
                return None
    return None


def event_id(experiment_id: str, seq: int) -> str:
    return f"{experiment_id}-{seq:06d}"


# --------------------------------------------------------------------------
# 快照
# --------------------------------------------------------------------------
def _iso_or_none(value: str | None) -> str | None:
    return value or None


def build_snapshot(db: Session, exp: Experiment) -> dict:
    runs = db.scalars(
        select(ModelRun).where(ModelRun.experiment_id == exp.experiment_id).order_by(ModelRun.id)
    ).all()

    files = db.scalars(
        select(ExperimentFile)
        .where(ExperimentFile.experiment_id == exp.experiment_id)
        .order_by(ExperimentFile.id)
    ).all()

    data_files = []
    for f in files:
        if f.role != "data":
            continue
        row = file_service.get_file(db, f.file_id, include_deleted=True)
        data_files.append(
            {
                "file_id": f.file_id,
                "name": f.name or (row.original_name if row else ""),
                "format": f.format or (row.ext if row else ""),
                "size": f.size or (row.size if row else 0),
                "rows": f.rows if f.rows is not None else (row.rows if row else None),
                "cols": f.cols if f.cols is not None else (row.cols if row else None),
                "columns": (row.columns_json if row else []) or [],
                "missing": row.missing if row else None,
            }
        )

    question_file = None
    if exp.question_file_id:
        qrow = file_service.get_file(db, exp.question_file_id, include_deleted=True)
        question_file = {
            "file_id": exp.question_file_id,
            "name": exp.question_file_name or (qrow.original_name if qrow else ""),
            "format": qrow.ext if qrow else "",
            "size": qrow.size if qrow else 0,
        }

    models = []
    validation_models = (exp.validation_json or {}).get("models") or {}
    for r in runs:
        # A13：只读派生（RESULT_JSON 里的结论/指标、A10 最终决策、A11 纠错汇总），
        # 不覆盖原有 answer/metrics 字段，也不写库；没有数据就是空值。
        derived = result_view.derive_run_summary(r)
        item = {
            "model_id": r.model_id,
            "model_name": r.model_name or r.model_id,
            "version": r.version,
            "provider": r.provider,
            "status": r.status,
            "steps": r.steps_json or [],
            "attempts": r.attempts_json or [],
            "answer": r.answer or "",
            "metrics": r.metrics_json or [],
            # A12：该模型最后一次执行的独立校验报告（没有就是 null，前端可忽略）
            "validation": validation_models.get(r.model_id),
            "error": r.error or "",
            "duration_ms": r.duration_ms,
            "retries": max(0, len(r.attempts_json or []) - 1),
            "started_at": r.started_at,
            "finished_at": r.finished_at,
        }
        item.update(derived)
        models.append(item)

    outcome = result_view.derive_outcome(exp, runs, validation_models)

    # Agent 核心能力（只读派生，不改变已有字段语义）：追问状态、长上下文、重规划、运行监控
    clarify_state = dict(exp.clarify_json or {})
    context_meta = dict(exp.context_json or {})
    replan_state = dict(exp.replan_json or {})
    runtime = dict(exp.runtime_json or {})
    agent = {
        "awaiting_input": exp.status in PAUSED_STATUS,
        "clarify": {
            "status": clarify_state.get("status") or "",
            "level": clarify_state.get("level") or "",
            "label": clarify_state.get("label") or "",
            "questions": list(clarify_state.get("questions") or []) if exp.status in PAUSED_STATUS else [],
            "asked_questions": list(clarify_state.get("questions") or []),
            "defaults": list(clarify_state.get("defaults") or []),
            "reasons": list(clarify_state.get("reasons") or []),
            "rounds": int(clarify_state.get("rounds") or 0),
            "history": list(clarify_state.get("history") or []),
        },
        "context": {
            "enabled": bool(context_meta.get("enabled")),
            "total_chars": int(context_meta.get("total_chars") or 0),
            "chunk_count": int(context_meta.get("chunk_count") or 0),
            "chunk_chars": context_meta.get("chunk_chars"),
            "threshold": context_meta.get("threshold"),
            "summary": context_meta.get("summary") or {},
            "uncertain": list(context_meta.get("uncertain") or []),
            "trace_note": context_meta.get("trace_note") or "",
        },
        "replan": {
            "count": int(replan_state.get("count") or 0),
            "max": int(replan_state.get("max_replans") or 0),
            "events": list(replan_state.get("events") or []),
        },
        "runtime": {
            "totals": runtime.get("totals") or {},
            "models": runtime.get("models") or [],
            "strategies": list(runtime.get("strategies") or []),
            "executor": runtime.get("executor") or {},
            "queue": runtime.get("queue") or {},
            "generated_at": runtime.get("generated_at") or "",
        },
    }

    snapshot = {
        "experiment_id": exp.experiment_id,
        "status": exp.status,
        "outcome": outcome,
        "question": {"text": exp.question_text or "", "file": question_file},
        "data_files": data_files,
        "models": models,
        "steps": [],
        "comparison": exp.comparison_json,
        "validation": exp.validation_json,
        "rules": exp.rules_json,
        "agent": agent,
        "error": exp.error or "",
        "options": exp.options_json or {},
        "created_at": exp.created_at,
        "started_at": _iso_or_none(exp.started_at),
        "finished_at": _iso_or_none(exp.finished_at),
        "duration_ms": exp.duration_ms,
    }
    # 验收修复 P2-3：详情/SSE 读取路径统一脱敏——历史数据里可能残留修复前写入的
    # 供应商原文（ak-/org-/proj-/Bearer），不能只在"新写入"时脱敏
    return redact.redact_tree(snapshot)


def build_summary(
    exp: Experiment,
    ok_count: int | None = None,
    fail_count: int | None = None,
    extra: dict | None = None,
) -> dict:
    """列表项。extra 只在调用方显式传入时追加（A14 的标题/结论/校验状态），
    不传时返回结构与 A13 完全一致，老调用方和旧测试不受影响。"""
    models = list(exp.models_json or [])
    item = {
        "experiment_id": exp.experiment_id,
        "created_at": exp.created_at,
        "question_preview": (exp.question_text or "").strip().replace("\n", " ")[:120],
        "models_total": len(models),
        "models": models,
        "status": exp.status,
        "duration_ms": exp.duration_ms,
        "ok_count": ok_count,
        "fail_count": fail_count,
        "user": f"u{exp.owner_user_id}",
    }
    if extra:
        item.update(extra)
    return item


def count_run_status(db: Session, experiment_id: str) -> tuple[int, int]:
    rows = db.scalars(select(ModelRun.status).where(ModelRun.experiment_id == experiment_id)).all()
    ok = sum(1 for s in rows if s == "succeeded")
    fail = sum(1 for s in rows if s in {"failed", "error", "timeout"})
    return ok, fail


# --------------------------------------------------------------------------
# 状态与取消
# --------------------------------------------------------------------------
def finish_experiment(
    db: Session,
    exp: Experiment,
    status: str,
    *,
    error: str = "",
    emit: bool = True,
) -> None:
    exp.status = status
    exp.error = error
    exp.finished_at = now_iso()
    if exp.started_at:
        try:
            started = datetime.fromisoformat(exp.started_at)
            finished = datetime.fromisoformat(exp.finished_at)
            exp.duration_ms = int((finished - started).total_seconds() * 1000)
        except ValueError:
            exp.duration_ms = None
    db.commit()
    if emit:
        emit_event(db, exp.experiment_id, "done", {"experiment_id": exp.experiment_id, "status": status})


def cancel_experiment(db: Session, exp: Experiment) -> dict:
    if exp.status in TERMINAL_STATUS:
        return {"ok": True, "status": exp.status, "message": "任务已结束，无需取消"}
    db.refresh(exp)
    exp.status = "cancelled"
    exp.error = exp.error or "用户取消了任务"
    exp.finished_at = now_iso()
    for run in db.scalars(select(ModelRun).where(ModelRun.experiment_id == exp.experiment_id)):
        if run.status not in {"succeeded", "failed", "error", "timeout", "cancelled"}:
            run.status = "cancelled"
            run.finished_at = now_iso()
    db.commit()
    emit_event(db, exp.experiment_id, "done", {"experiment_id": exp.experiment_id, "status": "cancelled"})
    return {"ok": True, "status": "cancelled"}


def is_cancelled(db: Session, experiment_id: str) -> bool:
    status = db.scalar(select(Experiment.status).where(Experiment.experiment_id == experiment_id))
    return status == "cancelled"


def load_rules_snapshot(db: Session) -> dict:
    rules = db.scalars(select(Rule)).all()
    return {
        r.key: {"key": r.key, "name": r.name, "version": r.version, "updated": r.updated_at}
        for r in rules
    }
