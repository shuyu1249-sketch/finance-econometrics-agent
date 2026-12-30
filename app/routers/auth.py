"""身份接口：普通用户会话、管理员登录、当前身份、退出。"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.deps import Principal, bearer_token, require_principal, resolve_token
from app.models import AdminToken, AdminUser, User, UserToken
from app.schemas import LoginRequest, SessionRequest
from app.utils.security import new_admin_token, new_user_token, verify_password
from app.utils.time import days_later_iso, hours_later_iso, now_iso

router = APIRouter(prefix="/api/auth", tags=["auth"])
logger = logging.getLogger(__name__)


@router.post("/session")
def create_session(payload: SessionRequest | None = None, db: Session = Depends(get_db)):
    """普通用户会话：签发访客凭证。

    前端强制要求这里必须返回 token，否则会阻断上传与提交；
    服务端保存 token → user_id 映射，任务归属以此为准。
    """
    user = User(public_id="tmp", name="访客", role="user", created_at=now_iso(), last_seen_at=now_iso())
    db.add(user)
    db.flush()
    user.public_id = f"u{user.id}"
    user.name = f"访客 u{user.id}"

    token = new_user_token()
    db.add(
        UserToken(
            token=token,
            user_id=user.id,
            created_at=now_iso(),
            expires_at=days_later_iso(settings.user_token_ttl_days),
        )
    )
    db.commit()
    logger.info("已签发用户会话 %s（用户 u%s）", token[:8] + "***", user.id)
    return {
        "token": token,
        "expires_in": settings.user_token_ttl_days * 86400,
        "user": {"id": user.public_id, "name": user.name, "role": "user"},
    }


@router.post("/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    admin = db.scalar(select(AdminUser).where(AdminUser.username == payload.username.strip()))
    if admin is None or not verify_password(payload.password, admin.password_hash):
        raise HTTPException(status_code=401, detail="账号或密码错误")

    token = new_admin_token()
    db.add(
        AdminToken(
            token=token,
            admin_id=admin.id,
            created_at=now_iso(),
            expires_at=hours_later_iso(settings.admin_token_ttl_hours),
        )
    )
    admin.last_login_at = now_iso()
    db.commit()
    return {
        "token": token,
        "user": {
            "id": admin.public_id,
            "name": admin.name,
            "username": admin.username,
            "role": admin.role,
            "roles": [admin.role],
        },
    }


@router.get("/me")
def me(principal: Principal = Depends(require_principal)):
    if principal.kind == "admin":
        return {
            "user": {
                "id": principal.public_id,
                "name": principal.name,
                "username": principal.name,
                "role": principal.role,
                "roles": [principal.role],
            }
        }
    return {
        "user": {
            "id": principal.public_id,
            "name": principal.name,
            "role": "user",
            "roles": ["user"],
        }
    }


@router.post("/logout")
def logout(request: Request, db: Session = Depends(get_db)):
    token = bearer_token(request)
    if token:
        if token.startswith("adm_"):
            row = db.get(AdminToken, token)
            if row:
                row.revoked = True
                db.commit()
        elif token.startswith("usr_"):
            row = db.get(UserToken, token)
            if row:
                row.revoked = True
                db.commit()
    return {"ok": True}
