"""实验任务接口：创建、查询、历史列表、取消、删除、SSE 与一次性票据。

A14 只做**新增**：列表增加可选筛选（q/status/model/outcome），并新增
/experiment/{id}/record、/export、/record/verify-files 三个接口。
原有路径、请求字段、响应字段一律不改（新增字段都是追加，旧前端可忽略）。
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy import String, cast, delete as sa_delete
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import Principal, bearer_token, require_admin, require_principal, require_user, resolve_token
from app.models import (
    Experiment,
    ExperimentEvent,
    ExperimentFile,
    ModelRun,
    StreamTicket,
    UploadedFile,
)
from app.schemas import ClarifyRequest, ExperimentCreate
from app.services import clarify
from app.services import experiment_service as exp_svc
from app.services import file_service, model_service, record_service, sse_service
from app.services.runner import runner
from app.utils.time import now_iso

router = APIRouter(prefix="/api", tags=["experiments"])
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# 权限
# --------------------------------------------------------------------------
def _can_access(principal: Principal, exp: Experiment) -> bool:
    if principal.kind == "admin" and principal.is_admin:
        return True
    return principal.kind == "user" and exp.owner_user_id == principal.id


def load_experiment(db: Session, experiment_id: str, principal: Principal) -> Experiment:
    exp = db.scalar(select(Experiment).where(Experiment.experiment_id == experiment_id))
    if exp is None:
        raise HTTPException(status_code=404, detail="任务不存在或已被清理")
    if not _can_access(principal, exp):
        raise HTTPException(status_code=403, detail="无权访问该任务")
    return exp


def _own_file(db: Session, file_id: str, principal: Principal, *, kind: str) -> UploadedFile:
    row = file_service.get_file(db, file_id)
    if row is None:
        raise HTTPException(status_code=400, detail=f"文件 {file_id} 不存在或已被删除")
    if principal.kind == "user" and (row.owner_role != "user" or row.owner_user_id != principal.id):
        raise HTTPException(status_code=403, detail=f"无权使用文件 {file_id}")
    if kind and row.kind != kind:
        raise HTTPException(
            status_code=400,
            detail=f"文件 {row.original_name} 的类型是 {row.kind}，此处需要 {kind} 类型文件",
        )
    return row


# --------------------------------------------------------------------------
# 创建
# --------------------------------------------------------------------------
@router.post("/experiment")
def create_experiment(
    payload: ExperimentCreate,
    principal: Principal = Depends(require_user),
    db: Session = Depends(get_db),
):
    question_text = (payload.question.text or "").strip()
    question_file = None
    if payload.question.file_id:
        question_file = _own_file(db, payload.question.file_id, principal, kind="question")

    if not question_text and question_file is None:
        raise HTTPException(status_code=400, detail="请填写题目内容（至少 8 个字符），或上传题目文件")
    if question_text and len(question_text) < 8 and question_file is None:
        raise HTTPException(status_code=400, detail="题目内容过短：至少需要 8 个字符，或改为上传题目文件")
    if len(question_text) > 20000:
        raise HTTPException(status_code=400, detail="题目内容过长（上限 20000 字符）")

    if not payload.data_files:
        raise HTTPException(status_code=400, detail="请至少上传一个数据文件")

    data_files: list[dict] = []
    for item in payload.data_files:
        row = _own_file(db, item.file_id, principal, kind="data")
        data_files.append(
            {
                "file_id": row.file_id,
                "name": row.original_name,
                "format": row.ext,
                "size": row.size,
                "rows": row.rows,
                "cols": row.cols,
            }
        )

    if not payload.models:
        raise HTTPException(status_code=400, detail="请至少选择一个模型")

    for mid in payload.models:
        cfg = model_service.get(db, mid)
        if cfg is None:
            raise HTTPException(status_code=400, detail=f"模型 {mid} 不存在，请在模型列表中选择")
        if not cfg.enabled:
            raise HTTPException(status_code=400, detail=f"模型 {cfg.name} 已被停用，请更换模型")

    options = {
        "max_retries": payload.options.max_retries,
        "language": payload.options.language,
    }

    exp = exp_svc.create_experiment(
        db,
        principal,
        question_text=question_text,
        question_file=question_file,
        data_files=data_files,
        model_ids=payload.models,
        options=options,
    )
    # A14：实验一创建就写基本信息（标题 / 环境快照 / 提示词模板版本 / 文件哈希），
    # 即使排队中就被中断，也留有可查询的记录。
    record_service.record_experiment_start(exp.experiment_id)
    record_service.refresh_file_meta(exp.experiment_id)
    # 立即触发调度，不必等下一轮轮询
    runner.start()
    return {"experiment_id": exp.experiment_id, "status": exp.status, "created_at": exp.created_at}


# --------------------------------------------------------------------------
# 列表（注意：必须写在 /experiment/{id} 之前没有冲突，因为路径不同）
# --------------------------------------------------------------------------
@router.get("/experiments")
def list_experiments(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=200),
    admin: int = Query(0),
    q: str | None = Query(default=None, description="按题目/实验编号/实验标题搜索（A14 新增，可省略）"),
    status: str | None = Query(default=None, description="按任务状态筛选（A14 新增，可省略）"),
    model: str | None = Query(default=None, description="按模型 ID 筛选（A14 新增，可省略）"),
    outcome: str | None = Query(default=None, description="按任务结论筛选（A14 新增，可省略）"),
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    is_admin = principal.kind == "admin" and principal.is_admin
    if admin and not is_admin:
        raise HTTPException(status_code=403, detail="只有管理员可以查看全部任务")

    stmt = select(Experiment)
    count_stmt = select(func.count(Experiment.id))
    if not is_admin:
        stmt = stmt.where(Experiment.owner_user_id == principal.id)
        count_stmt = count_stmt.where(Experiment.owner_user_id == principal.id)

    # ---- A14：可选筛选（都不传时行为与原来完全一致） ----
    if q and q.strip():
        kw = f"%{q.strip()}%"
        cond = (
            Experiment.question_text.like(kw)
            | Experiment.experiment_id.like(kw)
            | Experiment.title.like(kw)
        )
        stmt = stmt.where(cond)
        count_stmt = count_stmt.where(cond)
    if status and status.strip():
        stmt = stmt.where(Experiment.status == status.strip())
        count_stmt = count_stmt.where(Experiment.status == status.strip())
    if model and model.strip():
        cond = cast(Experiment.models_json, String).like(f'%"{model.strip()}"%')
        stmt = stmt.where(cond)
        count_stmt = count_stmt.where(cond)
    if outcome and outcome.strip():
        # outcome 由 A14 收尾时写进 experiments.outcome_json（历史数据迁移时也已回填）
        cond = func.json_extract(Experiment.outcome_json, "$.code") == outcome.strip()
        stmt = stmt.where(cond)
        count_stmt = count_stmt.where(cond)

    total = int(db.scalar(count_stmt) or 0)
    rows = db.scalars(
        stmt.order_by(Experiment.created_at.desc(), Experiment.id.desc())
        .offset((page - 1) * size)
        .limit(size)
    ).all()

    exp_ids = [r.experiment_id for r in rows]
    counts: dict[str, dict[str, int]] = {}
    if exp_ids:
        for eid, rstatus, num in db.execute(
            select(ModelRun.experiment_id, ModelRun.status, func.count(ModelRun.id))
            .where(ModelRun.experiment_id.in_(exp_ids))
            .group_by(ModelRun.experiment_id, ModelRun.status)
        ).all():
            counts.setdefault(eid, {})[rstatus] = int(num)

    # A14：列表补充“标题 / 结论 / 独立校验状态 / 重试次数 / 记录完整度”
    records = record_service.list_summary(db, rows)
    items = []
    for exp in rows:
        c = counts.get(exp.experiment_id, {})
        ok = c.get("succeeded", 0)
        fail = sum(v for k, v in c.items() if k in {"failed", "error", "timeout"})
        rec = records.get(exp.experiment_id) or {}
        extra = {
            "title": exp.title or "",
            "outcome": exp.outcome_json if isinstance(exp.outcome_json, dict) else None,
            "record_state": exp.record_state or "live",
            "validation_status": rec.get("validation_status") or "",
            "retries": int(rec.get("retries") or 0),
            "model_ids": rec.get("models") or list(exp.models_json or []),
            "record_available": bool(rec.get("records")),
        }
        items.append(exp_svc.build_summary(exp, ok, fail, extra=extra))
    return {"items": items, "total": total, "page": page, "size": size,
            "filters": {"q": q or "", "status": status or "", "model": model or "", "outcome": outcome or ""}}


# --------------------------------------------------------------------------
# 单个任务
# --------------------------------------------------------------------------
@router.get("/experiment/{experiment_id}")
def get_experiment(
    experiment_id: str,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    exp = load_experiment(db, experiment_id, principal)
    return exp_svc.build_snapshot(db, exp)


@router.post("/experiment/{experiment_id}/cancel")
def cancel_experiment(
    experiment_id: str,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    exp = load_experiment(db, experiment_id, principal)
    result = exp_svc.cancel_experiment(db, exp)
    # A14：取消也是“结束”，把已产生的记录收尾（不假装成功，结论为 cancelled）
    record_service.finalize_experiment(experiment_id)
    return result


@router.post("/experiment/{experiment_id}/clarify")
def clarify_experiment(
    experiment_id: str,
    payload: ClarifyRequest,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    """补充关键信息并**继续原任务**（不会新建任务）。

    - 只有停在 awaiting_input 的任务可以补充；
    - 原始题目保留，补充内容以「【用户补充说明（第 N 轮）】」追加；
    - 追问与回答写进 clarify_json，A14 记录/导出可追溯。
    """
    exp = load_experiment(db, experiment_id, principal)
    if exp.status != "awaiting_input":
        raise HTTPException(
            status_code=409,
            detail=f"当前任务状态为 {exp.status}，只有在等待补充信息（awaiting_input）时才能回答追问",
        )

    state = dict(exp.clarify_json or {})
    round_no = int(state.get("rounds") or 0) + 1
    answers = [a.model_dump() for a in payload.answers]
    exp.question_text = clarify.merge_answers(
        exp.question_text or "", answers, round_no=round_no
    )
    history = list(state.get("history") or [])
    history.append(
        {
            "round": round_no,
            "asked_at": state.get("asked_at") or "",
            "questions": list(state.get("questions") or []),
            "checked_at": state.get("checked_at") or "",
            "answers": answers,
            "answered_at": now_iso(),
        }
    )
    state.update(
        {
            "status": "answered",
            "rounds": round_no,
            "questions": [],
            "asked_at": "",
            "history": history,
            "resumed_at": now_iso(),
        }
    )
    exp.clarify_json = state
    exp.status = "queued"
    exp.error = ""
    exp.finished_at = None
    exp.record_state = "live"
    db.commit()

    exp_svc.emit_event(
        db,
        experiment_id,
        "clarify",
        {
            "status": "resumed",
            "round": round_no,
            "answers": answers,
            "message": "已收到补充信息，正在继续原任务",
        },
    )
    record_service.record_clarification(experiment_id, state)
    runner.start()
    logger.info("任务 %s 收到第 %s 轮补充说明并继续执行", experiment_id, round_no)
    return {
        "ok": True,
        "experiment_id": experiment_id,
        "status": exp.status,
        "round": round_no,
    }


# --------------------------------------------------------------------------
# A14 运行记录：完整记录 / 导出 / 文件校验
# 权限规则与详情接口完全一致（load_experiment：404 / 403）
# --------------------------------------------------------------------------
@router.get("/experiment/{experiment_id}/record")
def get_record(
    experiment_id: str,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    """一次实验的完整运行记录（题目、文件、模型、提示词、规则、代码、执行、决策、修复、校验、输出）。"""
    exp = load_experiment(db, experiment_id, principal)
    return record_service.build_record(db, exp)


@router.post("/experiment/{experiment_id}/record/verify-files")
def verify_record_files(
    experiment_id: str,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    """重算实验数据文件的 SHA-256 并与记录比对（ok / mismatch / missing）。"""
    load_experiment(db, experiment_id, principal)
    items = record_service.verify_experiment_files(experiment_id)
    return {
        "ok": True,
        "experiment_id": experiment_id,
        "items": items,
        "checked": len(items),
        "mismatch": sum(1 for i in items if i.get("status") == "mismatch"),
        "missing": sum(1 for i in items if i.get("status") == "missing"),
    }


@router.get("/experiment/{experiment_id}/export")
def export_record(
    experiment_id: str,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    """导出单次实验记录为 JSON（结构化，不含任何密钥/绝对路径）。"""
    exp = load_experiment(db, experiment_id, principal)
    record = record_service.build_record(db, exp)
    payload = record_service.export_payload(record)
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    filename = f"{experiment_id}-record.json"
    return Response(
        content=body.encode("utf-8"),
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@router.delete("/experiment/{experiment_id}")
def delete_experiment(
    experiment_id: str,
    principal: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    exp = db.scalar(select(Experiment).where(Experiment.experiment_id == experiment_id))
    if exp is None:
        raise HTTPException(status_code=404, detail="任务不存在或已被清理")
    db.execute(sa_delete(ModelRun).where(ModelRun.experiment_id == experiment_id))
    db.execute(sa_delete(ExperimentFile).where(ExperimentFile.experiment_id == experiment_id))
    db.execute(sa_delete(ExperimentEvent).where(ExperimentEvent.experiment_id == experiment_id))
    db.execute(sa_delete(StreamTicket).where(StreamTicket.experiment_id == experiment_id))
    db.delete(exp)
    db.commit()
    logger.info("管理员 %s 删除了任务 %s", principal.public_id, experiment_id)
    return {"ok": True, "experiment_id": experiment_id}


# --------------------------------------------------------------------------
# SSE 票据与长连接
# --------------------------------------------------------------------------
@router.post("/experiment/{experiment_id}/stream-ticket")
def stream_ticket(
    experiment_id: str,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    load_experiment(db, experiment_id, principal)
    return sse_service.create_ticket(db, experiment_id, principal)


@router.get("/experiment/{experiment_id}/stream")
async def stream_experiment(
    experiment_id: str,
    request: Request,
    ticket: str | None = Query(default=None, description="一次性票据（EventSource 降级用）"),
    db: Session = Depends(get_db),
):
    exp = db.scalar(select(Experiment).where(Experiment.experiment_id == experiment_id))
    if exp is None:
        raise HTTPException(status_code=404, detail="任务不存在或已被清理")

    principal = resolve_token(db, bearer_token(request))
    if ticket:
        ok, reason, ticket_principal = sse_service.consume_ticket(db, ticket, experiment_id)
        if not ok:
            raise HTTPException(status_code=401, detail=f"连接票据无效：{reason}")
        principal = ticket_principal

    if principal is None:
        raise HTTPException(status_code=401, detail="未提供有效凭证")
    if not _can_access(principal, exp):
        raise HTTPException(status_code=403, detail="无权访问该任务")

    headers = {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        sse_service.event_stream(request, experiment_id),
        media_type="text/event-stream; charset=utf-8",
        headers=headers,
    )
