"""模型目录服务。

要点：
- 模型名称/版本/服务商/启用状态存数据库，管理员可改；
- API Key 与 base_url 只从环境变量读取，数据库里不存密钥，前端更看不到；
- status 由真实探测决定：unconfigured（未配置密钥）/ online / offline / unknown。
  前端只禁止选择 status==="offline" 的模型，unconfigured 仍可提交（提交后会在
  generate_code 阶段明确报错“未配置密钥”），避免“没配密钥就完全不能测试任务链路”。
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import ModelConfig
from app.utils.time import now_iso

logger = logging.getLogger(__name__)

SEEDS = [
    {
        "id": "doubao",
        "name": "豆包",
        "version": "Doubao-pro",
        "provider": "字节跳动",
        "sort": 10,
        "env": "DOUBAO_API_KEY",
    },
    {
        "id": "kimi",
        "name": "Kimi",
        "version": "Moonshot-v1",
        "provider": "月之暗面",
        "sort": 20,
        "env": "KIMI_API_KEY",
    },
    {
        "id": "deepseek",
        "name": "DeepSeek",
        "version": "DeepSeek-V3",
        "provider": "深度求索",
        "sort": 30,
        "env": "DEEPSEEK_API_KEY",
    },
    {
        "id": "qwen",
        "name": "通义千问",
        "version": "qwen-max",
        "provider": "阿里云",
        "sort": 40,
        "env": "QWEN_API_KEY",
    },
]


def env_name(model_id: str) -> str:
    return f"{model_id.upper()}_API_KEY"


def refresh_status(row: ModelConfig) -> None:
    if not settings.model_api_key(row.id):
        row.status = "unconfigured"
        row.latency_ms = None
        row.note = f"未配置 API Key（环境变量 {env_name(row.id)}），提交任务后会在生成代码阶段明确报错"
    elif row.status == "unconfigured":
        row.status = "unknown"
        row.note = "已配置 API Key，尚未探测连通性"


def seed_models(db: Session) -> None:
    for seed in SEEDS:
        row = db.get(ModelConfig, seed["id"])
        if row is None:
            row = ModelConfig(
                id=seed["id"],
                name=seed["name"],
                version=seed["version"],
                provider=seed["provider"],
                enabled=True,
                status="unknown",
                latency_ms=None,
                note="",
                base_url=settings.model_base_url(seed["id"]),
                sort=seed["sort"],
                updated_at=now_iso(),
            )
            db.add(row)
        if not row.base_url:
            row.base_url = settings.model_base_url(seed["id"])
        refresh_status(row)
    db.commit()


def serialize(row: ModelConfig, *, admin: bool = False) -> dict:
    data = {
        "id": row.id,
        "name": row.name,
        "version": row.version,
        "provider": row.provider,
        "enabled": bool(row.enabled),
        "status": row.status,
        "latency_ms": row.latency_ms,
        "note": row.note,
    }
    if admin:
        data["base_url"] = row.base_url
        data["key_configured"] = bool(settings.model_api_key(row.id))
        data["env_name"] = env_name(row.id)
        data["updated_at"] = row.updated_at
    return data


def public_list(db: Session) -> list[dict]:
    rows = db.scalars(
        select(ModelConfig).where(ModelConfig.enabled.is_(True)).order_by(ModelConfig.sort, ModelConfig.id)
    ).all()
    return [serialize(r) for r in rows]


def refresh_all(db: Session) -> None:
    """列表读取前校正一次状态（密钥被加上/去掉后能立刻反映）。"""
    for row in db.scalars(select(ModelConfig)).all():
        refresh_status(row)
    db.commit()


def admin_list(db: Session) -> list[dict]:
    rows = db.scalars(select(ModelConfig).order_by(ModelConfig.sort, ModelConfig.id)).all()
    return [serialize(r, admin=True) for r in rows]


def online_count(db: Session) -> int:
    rows = db.scalars(select(ModelConfig).where(ModelConfig.enabled.is_(True))).all()
    return sum(1 for r in rows if r.status == "online")


def get(db: Session, model_id: str) -> ModelConfig | None:
    return db.get(ModelConfig, model_id)


def is_configured(model_id: str) -> bool:
    return bool(settings.model_api_key(model_id))


def mark_call_result(
    db: Session,
    model_id: str,
    *,
    ok: bool,
    latency_ms: int | None = None,
    offline: bool = False,
    note: str = "",
) -> None:
    """把一次真实调用的结果回写到模型状态（第二阶段新增）。

    - 成功：置 online 并记录延迟；
    - 鉴权失败（offline=True）：置 offline，前端会禁用这个模型，避免反复撞墙；
    - 超时 / 限流 / 格式异常：**不动状态**，只更新备注，
      避免一次网络抖动就把模型永久置灰。
    """
    row = db.get(ModelConfig, model_id)
    if row is None:
        return
    if ok:
        row.status = "online"
        row.latency_ms = latency_ms
        row.note = (note or f"最近一次调用成功（{latency_ms} ms）")[:400]
    elif offline:
        row.status = "offline"
        row.latency_ms = None
        row.note = (note or "最近一次调用鉴权失败")[:400]
    elif note:
        row.note = note[:400]
    row.updated_at = now_iso()
    db.commit()


def create(db: Session, payload) -> ModelConfig:
    if db.get(ModelConfig, payload.id):
        raise HTTPException(status_code=409, detail=f"模型 {payload.id} 已存在")
    max_sort = max([r.sort for r in db.scalars(select(ModelConfig)).all()] or [100])
    row = ModelConfig(
        id=payload.id,
        name=payload.name,
        version=payload.version,
        provider=payload.provider,
        enabled=bool(payload.enabled),
        note=payload.note or "",
        base_url=settings.model_base_url(payload.id),
        sort=max_sort + 10,
        updated_at=now_iso(),
    )
    refresh_status(row)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def update(db: Session, model_id: str, payload) -> ModelConfig:
    row = db.get(ModelConfig, model_id)
    if row is None:
        raise HTTPException(status_code=404, detail="模型不存在")
    for field in ("name", "version", "provider", "note"):
        value = getattr(payload, field, None)
        if value is not None:
            setattr(row, field, value)
    # 第二阶段新增：管理端可以改接口地址（留空 = 回落到 .env 的默认地址）。
    # 密钥仍然只能在 .env 里改，不接受通过接口写入。
    base_url = getattr(payload, "base_url", None)
    if base_url is not None:
        row.base_url = base_url.strip()
    if payload.enabled is not None:
        row.enabled = bool(payload.enabled)
    refresh_status(row)
    row.updated_at = now_iso()
    db.commit()
    db.refresh(row)
    return row


def delete(db: Session, model_id: str) -> None:
    row = db.get(ModelConfig, model_id)
    if row is None:
        raise HTTPException(status_code=404, detail="模型不存在")
    db.delete(row)
    db.commit()


def check(db: Session, model_id: str) -> dict:
    """真实探测：未配置密钥直接返回 unconfigured；配置了就对 /models 发一次请求。"""
    row = db.get(ModelConfig, model_id)
    if row is None:
        raise HTTPException(status_code=404, detail="模型不存在")

    key = settings.model_api_key(model_id)
    base = (row.base_url or settings.model_base_url(model_id)).rstrip("/")
    if not key:
        row.status = "unconfigured"
        row.latency_ms = None
        row.note = f"未配置 API Key（环境变量 {env_name(model_id)}）"
        row.updated_at = now_iso()
        db.commit()
        return {"id": row.id, "status": row.status, "latency_ms": None, "note": row.note}

    url = f"{base}/models"
    started = time.time()
    status = "offline"
    note = ""
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=8) as resp:  # noqa: S310 - 地址来自后端配置
            body = resp.read(4096)
            status = "online" if resp.status == 200 else "offline"
            note = f"HTTP {resp.status}"
            if body:
                try:
                    info = json.loads(body.decode("utf-8", errors="replace"))
                    count = len(info.get("data", [])) if isinstance(info, dict) else 0
                    if count:
                        note = f"HTTP {resp.status}，可用模型 {count} 个"
                except json.JSONDecodeError:
                    pass
    except urllib.error.HTTPError as exc:
        status = "online" if exc.code in (401, 403) else "offline"
        note = f"HTTP {exc.code}（凭证被拒绝或接口不可用）"
    except Exception as exc:  # 网络不可达等
        status = "offline"
        note = f"连接失败：{type(exc).__name__}"
    latency = int((time.time() - started) * 1000)

    row.status = status
    row.latency_ms = latency if status == "online" else None
    row.note = note
    row.updated_at = now_iso()
    db.commit()
    logger.info("模型探测 %s -> %s (%s ms)", model_id, status, latency)
    return {"id": row.id, "status": status, "latency_ms": row.latency_ms, "note": note}
