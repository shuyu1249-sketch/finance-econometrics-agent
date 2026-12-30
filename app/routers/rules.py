"""规则接口：四类规则正文与版本历史（仅管理员可读写）。

规则由管理员通过页面维护，任务执行时后端读取当前版本；普通用户不返回任何规则正文。
"""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import Principal, require_admin
from app.models import Rule, RuleVersion
from app.schemas import RuleUpdate
from app.utils.time import now_iso

router = APIRouter(prefix="/api/rules", tags=["rules"])

RULE_META = {
    "answer": "答题规则",
    "data": "数据处理规范",
    "calc": "计算要求",
    "verify": "答案验证标准",
}


def _next_version(current: str) -> str:
    m = re.search(r"(\d+)", current or "")
    if not m:
        return "v1"
    return f"v{int(m.group(1)) + 1}"


@router.get("")
def list_rules(_: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    rows = {r.key: r for r in db.scalars(select(Rule)).all()}
    out: dict[str, dict] = {}
    for key, name in RULE_META.items():
        row = rows.get(key)
        history = []
        if row is not None:
            history = [
                {"version": h.version, "updated": h.created_at, "note": h.note, "by": h.by}
                for h in db.scalars(
                    select(RuleVersion)
                    .where(RuleVersion.key == key)
                    .order_by(RuleVersion.id.desc())
                    .limit(30)
                ).all()
            ]
        out[key] = {
            "key": key,
            "name": row.name if row else name,
            "version": row.version if row else "",
            "updated": row.updated_at if row else "",
            "text": row.text if row else "",
            "history": history,
            "missing": row is None,
        }
    return out


@router.put("/{key}")
def update_rule(
    key: str,
    payload: RuleUpdate,
    principal: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    if key not in RULE_META:
        raise HTTPException(status_code=404, detail="规则不存在，只支持 answer / data / calc / verify")
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="规则正文不能为空")

    row = db.get(Rule, key)
    if row is None:
        row = Rule(key=key, name=RULE_META[key], version="v0", text="", updated_at=now_iso())
        db.add(row)
        db.flush()

    new_version = _next_version(row.version)
    row.version = new_version
    row.text = text
    row.updated_at = now_iso()
    db.add(
        RuleVersion(
            key=key,
            version=new_version,
            text=text,
            note=(payload.note or "").strip()[:400],
            by=principal.name or "admin",
            created_at=now_iso(),
        )
    )
    db.commit()
    return {"ok": True, "key": key, "version": new_version, "updated": row.updated_at}


@router.get("/{key}")
def get_rule(key: str, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    if key not in RULE_META:
        raise HTTPException(status_code=404, detail="规则不存在")
    row = db.get(Rule, key)
    if row is None:
        raise HTTPException(status_code=404, detail="规则尚未初始化")
    return {
        "key": row.key,
        "name": row.name,
        "version": row.version,
        "updated": row.updated_at,
        "text": row.text,
    }
