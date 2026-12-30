"""身份识别与权限校验（每个接口都真正校验，不依赖前端隐藏按钮）。

两类凭证完全分离：
- 普通用户：POST /api/auth/session 签发的 usr_xxx，只能访问自己创建的任务与文件
- 管理员：  POST /api/auth/login 签发的 adm_xxx，可访问全部任务与管理接口

401 = 没有凭证 / 凭证无效（前端会重新申请会话）
403 = 有凭证但无权访问（前端只提示，不重试）
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import AdminToken, AdminUser, User, UserToken
from app.utils.time import days_later_iso, is_expired, now_iso, parse_iso


@dataclass
class Principal:
    kind: str  # "user" | "admin"
    id: int
    public_id: str
    name: str
    role: str
    token: str

    @property
    def is_admin(self) -> bool:
        return self.kind == "admin" and self.role in {"admin", "superadmin", "super_admin", "administrator"}

    def public(self) -> dict:
        return {"id": self.public_id, "name": self.name, "role": self.role}


def bearer_token(request: Request) -> str | None:
    raw = request.headers.get("authorization") or ""
    if not raw:
        return None
    parts = raw.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def _touch_user_token(db: Session, row: UserToken) -> None:
    """滑动续期：剩余不足一半有效期时自动延长，避免用户丢历史任务。"""
    expires = parse_iso(row.expires_at)
    if expires is None:
        row.expires_at = days_later_iso(settings.user_token_ttl_days)
        return
    remaining = (expires - parse_iso(now_iso())).total_seconds()  # type: ignore[operator]
    ttl = settings.user_token_ttl_days * 86400
    if remaining < ttl / 2:
        row.expires_at = days_later_iso(settings.user_token_ttl_days)


def resolve_token(db: Session, token: str | None) -> Principal | None:
    if not token:
        return None

    if token.startswith("usr_"):
        row = db.get(UserToken, token)
        if not row or row.revoked or is_expired(row.expires_at):
            return None
        user = db.get(User, row.user_id)
        if not user:
            return None
        _touch_user_token(db, row)
        row.last_used_at = now_iso()
        user.last_seen_at = now_iso()
        db.commit()
        return Principal("user", user.id, user.public_id, user.name, user.role, token)

    if token.startswith("adm_"):
        row = db.get(AdminToken, token)
        if not row or row.revoked or is_expired(row.expires_at):
            return None
        admin = db.get(AdminUser, row.admin_id)
        if not admin:
            return None
        return Principal("admin", admin.id, admin.public_id, admin.name, admin.role, token)

    # 未知前缀一律视为无效，不做兼容猜测
    return None


def optional_principal(request: Request, db: Session = Depends(get_db)) -> Principal | None:
    return resolve_token(db, bearer_token(request))


def require_principal(
    request: Request, db: Session = Depends(get_db)
) -> Principal:
    principal = resolve_token(db, bearer_token(request))
    if principal is None:
        raise HTTPException(status_code=401, detail="未提供有效凭证")
    return principal


def require_user(principal: Principal = Depends(require_principal)) -> Principal:
    if principal.kind != "user":
        raise HTTPException(status_code=403, detail="该操作需要普通用户会话凭证，管理员凭证不能代替")
    return principal


def require_admin(principal: Principal = Depends(require_principal)) -> Principal:
    """管理员接口：未登录 401（前端会提示重新登录），非管理员 403（前端只提示）。

    注意：这里对“普通用户令牌访问管理接口”返回 403，而不是 401，
    否则前端会误以为管理员登录失效并清空管理员凭证。
    """
    if principal.kind != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="当前账号没有管理员权限")
    return principal
