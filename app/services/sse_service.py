"""SSE：事件格式化、一次性票据、长连接生成器。

事件格式（前端按 id 去重，id 必须稳定唯一）：
    id: EXP20261219-0001-000012
    event: snapshot
    data: {...}

    <- 空行分隔

设计：
- 事件先落库（experiment_events），再推给客户端，因此断线重连不会丢、id 也不会变；
- 连接建立时先补一条“当前快照”事件，客户端拿到的一定是最新状态；
- 任务进入终止态后推送 done 并结束响应，客户端不会无限等待。
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.deps import Principal
from app.models import Experiment, ExperimentEvent, StreamTicket
from app.services import experiment_service as exp_svc
from app.utils import redact
from app.utils.security import new_ticket
from app.utils.time import is_expired, now_iso, seconds_later_iso

logger = logging.getLogger(__name__)

KEEPALIVE_SECONDS = 15
POLL_SECONDS = 0.4
MAX_STREAM_SECONDS = 60 * 30


def format_event(experiment_id: str, seq: int, event: str, data: dict) -> str:
    # 验收修复 P2-3：SSE 重放历史事件时同样脱敏（旧事件可能含供应商原文账号标识）
    payload = json.dumps(redact.redact_tree(data), ensure_ascii=False, separators=(",", ":"))
    return f"id: {exp_svc.event_id(experiment_id, seq)}\nevent: {event}\ndata: {payload}\n\n"


def format_row(row: ExperimentEvent) -> str:
    return format_event(row.experiment_id, row.seq, row.event, row.data_json or {})


# --------------------------------------------------------------------------
# 一次性票据
# --------------------------------------------------------------------------
def create_ticket(db, experiment_id: str, principal: Principal) -> dict:
    # 顺手清理过期票据，避免表无限增长
    for row in db.scalars(select(StreamTicket).where(StreamTicket.expires_at < now_iso())).all():
        db.delete(row)
    db.commit()

    ticket = new_ticket()
    db.add(
        StreamTicket(
            ticket=ticket,
            experiment_id=experiment_id,
            principal_type=principal.kind,
            principal_id=principal.id,
            created_at=now_iso(),
            expires_at=seconds_later_iso(settings.stream_ticket_ttl_seconds),
            used_at=None,
        )
    )
    db.commit()
    return {"ticket": ticket, "expires_in": settings.stream_ticket_ttl_seconds}


def consume_ticket(db, ticket: str, experiment_id: str) -> tuple[bool, str, Principal | None]:
    """校验并立即作废票据。返回 (是否通过, 失败原因, 等价身份)。"""
    row = db.get(StreamTicket, ticket)
    if row is None:
        return False, "票据不存在", None
    if row.used_at:
        return False, "票据已被使用", None
    if is_expired(row.expires_at):
        return False, "票据已过期", None
    if row.experiment_id != experiment_id:
        return False, "票据与任务不匹配", None

    row.used_at = now_iso()
    db.commit()

    if row.principal_type == "admin":
        return True, "", Principal("admin", row.principal_id, f"a{row.principal_id}", "管理员", "admin", "")
    return True, "", Principal("user", row.principal_id, f"u{row.principal_id}", "访客", "user", "")


# --------------------------------------------------------------------------
# 长连接
# --------------------------------------------------------------------------
async def event_stream(request, experiment_id: str) -> AsyncIterator[str]:
    started = asyncio.get_event_loop().time()
    last_keepalive = started
    last_seq = 0

    # 1) 连接建立：写入并推送当前快照（事件 id 稳定保存在库里）
    db = SessionLocal()
    try:
        exp = db.scalar(select(Experiment).where(Experiment.experiment_id == experiment_id))
        if exp is None:
            yield format_event(
                experiment_id,
                0,
                "error",
                {"message": "任务不存在或已被清理"},
            )
            return
        snapshot = exp_svc.build_snapshot(db, exp)
        row = exp_svc.emit_event(db, experiment_id, "snapshot", snapshot)
        if row is not None:
            last_seq = row.seq
            yield format_row(row)

        terminal = exp.status in exp_svc.TERMINAL_STATUS
        done_row = db.scalar(
            select(ExperimentEvent)
            .where(ExperimentEvent.experiment_id == experiment_id, ExperimentEvent.event == "done")
            .order_by(ExperimentEvent.seq.desc())
            .limit(1)
        )
        if terminal:
            if done_row is None:
                done_row = exp_svc.emit_event(
                    db,
                    experiment_id,
                    "done",
                    {"experiment_id": experiment_id, "status": exp.status},
                )
            if done_row is not None:
                last_seq = max(last_seq, done_row.seq)
                yield format_row(done_row)
            return
    finally:
        db.close()

    # 2) 之后持续把新事件推给客户端
    while True:
        if await request.is_disconnected():
            return
        if asyncio.get_event_loop().time() - started > MAX_STREAM_SECONDS:
            yield ": stream timeout, please reconnect\n\n"
            return

        db = SessionLocal()
        try:
            rows = db.scalars(
                select(ExperimentEvent)
                .where(ExperimentEvent.experiment_id == experiment_id, ExperimentEvent.seq > last_seq)
                .order_by(ExperimentEvent.seq)
                .limit(200)
            ).all()
            status = db.scalar(select(Experiment.status).where(Experiment.experiment_id == experiment_id))
        finally:
            db.close()

        if rows:
            for row in rows:
                last_seq = max(last_seq, row.seq)
                yield format_row(row)
                if row.event == "done":
                    return
            continue

        if status in exp_svc.TERMINAL_STATUS:
            # 状态已终止但还没有 done 事件：补一条，保证客户端能收尾
            db = SessionLocal()
            try:
                row = exp_svc.emit_event(
                    db, experiment_id, "done", {"experiment_id": experiment_id, "status": status}
                )
            finally:
                db.close()
            if row is not None:
                last_seq = max(last_seq, row.seq)
                yield format_row(row)
            return

        now_loop = asyncio.get_event_loop().time()
        if now_loop - last_keepalive >= KEEPALIVE_SECONDS:
            last_keepalive = now_loop
            yield ": keep-alive\n\n"

        await asyncio.sleep(POLL_SECONDS)
