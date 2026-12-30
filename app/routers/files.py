"""文件接口：真实上传、元数据、预览、删除。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import Principal, require_principal
from app.services import file_service

router = APIRouter(prefix="/api/files", tags=["files"])


def _ensure_can_access(principal: Principal, file) -> None:
    if principal.kind == "admin":
        return
    if file.owner_role != "user" or file.owner_user_id != principal.id:
        raise HTTPException(status_code=403, detail="无权访问该文件")


@router.post("")
async def upload_file(
    file: UploadFile = File(..., description="真实文件二进制"),
    kind: str = Form("data", description="question | data | eval"),
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    row = await file_service.save_upload(db, file, kind, principal)
    return file_service.serialize(row)


@router.get("/{file_id}")
def get_file(
    file_id: str,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    row = file_service.get_file(db, file_id)
    if row is None:
        raise HTTPException(status_code=404, detail="文件不存在或已被删除")
    _ensure_can_access(principal, row)
    return file_service.serialize(row)


@router.delete("/{file_id}")
def delete_file(
    file_id: str,
    principal: Principal = Depends(require_principal),
    db: Session = Depends(get_db),
):
    row = file_service.get_file(db, file_id)
    if row is None:
        raise HTTPException(status_code=404, detail="文件不存在或已被删除")
    _ensure_can_access(principal, row)
    return file_service.delete_file(db, row)
