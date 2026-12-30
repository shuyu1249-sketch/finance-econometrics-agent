"""模型目录接口：公开读取列表；增删改与连通性探测仅管理员。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import Principal, bearer_token, require_admin, resolve_token
from app.schemas import ModelCreate, ModelUpdate
from app.services import model_service

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
def list_models(
    request: Request,
    admin: int = Query(0),
    db: Session = Depends(get_db),
):
    """前端公开读取（不带凭证）。带 admin=1 时需要管理员凭证，返回密钥配置情况。"""
    if admin:
        principal = resolve_token(db, bearer_token(request))
        if principal is None:
            raise HTTPException(status_code=401, detail="未提供有效凭证")
        if principal.kind != "admin" or not principal.is_admin:
            raise HTTPException(status_code=403, detail="需要管理员权限")
        model_service.refresh_all(db)
        return {"models": model_service.admin_list(db)}

    model_service.refresh_all(db)
    return {"models": model_service.public_list(db)}


@router.post("")
def create_model(payload: ModelCreate, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    row = model_service.create(db, payload)
    return model_service.serialize(row, admin=True)


@router.patch("/{model_id}")
def update_model(
    model_id: str,
    payload: ModelUpdate,
    _: Principal = Depends(require_admin),
    db: Session = Depends(get_db),
):
    row = model_service.update(db, model_id, payload)
    return model_service.serialize(row, admin=True)


@router.delete("/{model_id}")
def delete_model(model_id: str, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    model_service.delete(db, model_id)
    return {"ok": True, "id": model_id}


@router.post("/{model_id}/check")
def check_model(model_id: str, _: Principal = Depends(require_admin), db: Session = Depends(get_db)):
    return model_service.check(db, model_id)
