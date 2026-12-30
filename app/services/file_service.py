"""文件服务：真实落盘、元数据解析、安全删除。

三条硬规则：
1. 服务器上的文件名只由 file_id + 扩展名决定，绝不使用用户提交的文件名拼路径；
2. 读取上传流时按块计数，超过上限立刻中断并删除临时文件；
3. 删除文件前检查是否已被实验任务 / 评测题引用，被引用时拒绝删除，避免历史数据断链。
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import HTTPException, UploadFile
from sqlalchemy import String, or_, select
from sqlalchemy.orm import Session

from app.config import settings
from app.deps import Principal
from app.models import EvalItem, Experiment, ExperimentFile, UploadedFile
from app.utils.security import new_file_id
from app.utils.text import ext_of, safe_ext, sanitize_filename, truncate
from app.utils.time import now_iso

logger = logging.getLogger(__name__)

DATA_EXTS = {"csv", "xlsx", "xls", "dta", "txt", "json"}
DOC_EXTS = {"pdf", "docx", "doc", "txt", "md"}
PREVIEW_ROWS = 30
CHUNK_SIZE = 1024 * 1024


def allowed_exts(kind: str) -> set[str]:
    return DOC_EXTS if kind == "question" else DATA_EXTS


def upload_root() -> Path:
    root = settings.upload_path.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def owner_dir(principal: Principal) -> Path:
    sub = f"u{principal.id}" if principal.kind == "user" else f"admin{principal.id}"
    path = upload_root() / sub
    path.mkdir(parents=True, exist_ok=True)
    return path


def _validate_name_and_ext(raw_name: str | None, kind: str) -> tuple[str, str]:
    display = sanitize_filename(raw_name, fallback="upload")
    ext = ext_of(display)
    if not ext:
        raise HTTPException(status_code=400, detail="文件缺少扩展名，无法识别格式")
    try:
        ext = safe_ext(ext)
    except Exception:
        raise HTTPException(status_code=400, detail="文件扩展名不合法")
    allowed = allowed_exts(kind)
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式 .{ext}；{kind_label(kind)}仅支持 {', '.join(sorted(allowed))}",
        )
    return display, ext


def kind_label(kind: str) -> str:
    return {"question": "题目文件", "data": "数据文件", "eval": "评测数据文件"}.get(kind, "该类型文件")


async def save_upload(db: Session, upload: UploadFile, kind: str, principal: Principal) -> UploadedFile:
    if kind not in {"question", "data", "eval"}:
        raise HTTPException(status_code=400, detail="kind 只支持 question / data / eval")

    display_name, ext = _validate_name_and_ext(upload.filename, kind)

    file_id = new_file_id()
    while db.scalar(select(UploadedFile.id).where(UploadedFile.file_id == file_id)):
        file_id = new_file_id()

    target_dir = owner_dir(principal)
    stored_name = f"{file_id}.{ext}"
    final_path = target_dir / stored_name
    tmp_path = target_dir / f"{file_id}.{ext}.part"

    # 校验最终路径确实落在 uploads 目录内（防路径穿越，双保险）
    root = upload_root()
    if root not in final_path.resolve().parents:
        raise HTTPException(status_code=500, detail="文件保存路径非法")

    size = 0
    digest = hashlib.sha256()
    limit = settings.max_upload_bytes
    try:
        with tmp_path.open("wb") as fh:
            while True:
                chunk = await upload.read(CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件超过大小上限（{settings.max_upload_size_mb} MB）",
                    )
                digest.update(chunk)
                fh.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="上传的文件内容为空")
        tmp_path.replace(final_path)
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        logger.exception("保存文件失败：%s", exc)
        raise HTTPException(status_code=500, detail="文件保存失败，请检查磁盘空间与目录权限")
    finally:
        await upload.close()

    meta = parse_file(final_path, ext, kind)

    row = UploadedFile(
        file_id=file_id,
        owner_user_id=principal.id,
        owner_role=principal.kind,
        kind=kind,
        original_name=display_name,
        stored_name=stored_name,
        relative_path=str(final_path.relative_to(upload_root())).replace("\\", "/"),
        ext=ext,
        size=size,
        sha256=digest.hexdigest(),
        rows=meta.get("rows"),
        cols=meta.get("cols"),
        missing=meta.get("missing"),
        columns_json=meta.get("columns"),
        preview_json=meta.get("preview"),
        sheet=meta.get("sheet"),
        encoding=meta.get("encoding"),
        text_preview=meta.get("text_preview"),
        pages=meta.get("pages"),
        parse_note=meta.get("note"),
        created_at=now_iso(),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    logger.info("文件已保存 file_id=%s name=%s size=%s kind=%s", file_id, display_name, size, kind)
    return row


# --------------------------------------------------------------------------
# 解析
# --------------------------------------------------------------------------
def _native(value: Any) -> Any:
    """把 numpy / pandas 的标量转成可 JSON 序列化的 Python 原生类型。"""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _frame_meta(df: pd.DataFrame, note: str = "", encoding: str | None = None, sheet: str | None = None) -> dict:
    headers = [str(c) for c in df.columns]
    head = df.head(PREVIEW_ROWS)
    rows = [[_native(v) for v in rec] for rec in head.astype(object).itertuples(index=False, name=None)]
    try:
        missing = int(df.isna().sum().sum())
    except Exception:
        missing = None
    return {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "missing": missing,
        "columns": headers,
        "preview": {"headers": headers, "rows": rows},
        "sheet": sheet or "",
        "encoding": encoding or "",
        "note": note,
    }


def _read_text(path: Path) -> tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1"):
        try:
            return path.read_text(encoding=enc), enc
        except (UnicodeDecodeError, LookupError):
            continue
    return path.read_bytes().decode("utf-8", errors="replace"), "unknown"


def parse_file(path: Path, ext: str, kind: str) -> dict:
    try:
        if kind == "question":
            return _parse_document(path, ext)
        return _parse_data(path, ext)
    except Exception as exc:  # 解析失败不影响文件本身可用
        logger.warning("解析文件失败 %s：%s", path.name, exc)
        return {"note": f"文件已保存，但内容解析失败：{exc}"}


def _parse_document(path: Path, ext: str) -> dict:
    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = len(reader.pages)
        text = "\n".join((p.extract_text() or "") for p in reader.pages[:20])
        return {"pages": pages, "text_preview": truncate(text, 3000), "note": f"已解析 PDF，共 {pages} 页"}
    if ext == "docx":
        import docx

        doc = docx.Document(str(path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return {"text_preview": truncate(text, 3000), "note": "已解析 DOCX 正文"}
    if ext in {"txt", "md"}:
        text, enc = _read_text(path)
        return {"text_preview": truncate(text, 3000), "encoding": enc, "note": "已读取文本正文"}
    if ext == "doc":
        return {"note": "旧版 .doc 二进制格式暂不解析正文，文件已保存，可转为 .docx 后重新上传"}
    return {"note": "该格式暂不解析正文"}


def _parse_data(path: Path, ext: str) -> dict:
    if ext == "csv":
        return _parse_csv(path)
    if ext in {"xlsx", "xls"}:
        return _parse_excel(path, ext)
    if ext == "dta":
        df = pd.read_stata(str(path), convert_categoricals=False)
        return _frame_meta(df, note="已解析 Stata .dta")
    if ext == "json":
        return _parse_json(path)
    if ext == "txt":
        text, enc = _read_text(path)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            return {"note": "文本文件内容为空", "encoding": enc}
        # 先按分隔符尝试当表格读
        try:
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            if df.shape[1] > 1:
                meta = _frame_meta(df, note="已按分隔符解析为表格", encoding=enc)
                return meta
        except Exception:
            pass
        headers = ["text"]
        rows = [[ln] for ln in lines[:PREVIEW_ROWS]]
        return {
            "rows": len(lines),
            "cols": 1,
            "missing": 0,
            "columns": headers,
            "preview": {"headers": headers, "rows": rows},
            "encoding": enc,
            "note": "纯文本按行读取",
        }
    raise ValueError(f"未支持的格式 {ext}")


def _parse_csv(path: Path) -> dict:
    last_error = ""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, sep=None, engine="python", skip_blank_lines=True)
            return _frame_meta(df, note="已解析 CSV", encoding=enc)
        except UnicodeDecodeError as exc:
            last_error = str(exc)
            continue
        except Exception as exc:
            last_error = str(exc)
            break
    # 最后兜底：按文本行读取，仍然让文件可用
    text, enc = _read_text(path)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    headers = ["text"]
    return {
        "rows": len(lines),
        "cols": 1,
        "missing": 0,
        "columns": headers,
        "preview": {"headers": headers, "rows": [[ln] for ln in lines[:PREVIEW_ROWS]]},
        "encoding": enc,
        "note": f"CSV 解析失败（{last_error[:120]}），已按纯文本预览",
    }


def _parse_excel(path: Path, ext: str) -> dict:
    engine = "openpyxl" if ext == "xlsx" else "xlrd"
    with pd.ExcelFile(str(path), engine=engine) as xls:
        sheet_names = list(xls.sheet_names)
        sheet = sheet_names[0] if sheet_names else ""
        df = xls.parse(sheet_name=sheet)
    meta = _frame_meta(df, note=f"已解析 Excel，共 {len(sheet_names)} 个工作表", sheet=str(sheet))
    meta["sheets"] = sheet_names
    return meta


def _parse_json(path: Path) -> dict:
    text, enc = _read_text(path)
    data = json.loads(text)
    payload = data
    if isinstance(data, dict):
        for key in ("data", "items", "records", "rows"):
            if isinstance(data.get(key), list):
                payload = data[key]
                break
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        df = pd.DataFrame(payload)
        return _frame_meta(df, note="已解析 JSON 记录数组", encoding=enc)
    if isinstance(data, dict):
        df = pd.DataFrame([data])
        return _frame_meta(df, note="JSON 为单个对象，已按一行展示", encoding=enc)
    if isinstance(payload, list):
        df = pd.DataFrame({"value": payload})
        return _frame_meta(df, note="JSON 为标量数组", encoding=enc)
    return {"note": "JSON 结构不是记录数组，未生成表格预览", "encoding": enc}


# --------------------------------------------------------------------------
# 读取 / 序列化 / 删除
# --------------------------------------------------------------------------
def absolute_path(file: UploadedFile) -> Path:
    root = upload_root()
    candidate = (root / file.relative_path).resolve()
    if root not in candidate.parents and candidate != root:
        raise HTTPException(status_code=400, detail="文件路径非法")
    return candidate


def serialize(file: UploadedFile) -> dict:
    preview = file.preview_json or None
    return {
        "file_id": file.file_id,
        "name": file.original_name,
        "size": file.size,
        "format": file.ext,
        "kind": file.kind,
        "rows": file.rows,
        "cols": file.cols,
        "columns": file.columns_json or [],
        "missing": file.missing,
        "sheet": file.sheet or "",
        "encoding": file.encoding or "",
        "sha256": file.sha256,
        "preview": preview,
        "pages": file.pages,
        "text_preview": file.text_preview or "",
        "note": file.parse_note or "",
        "created_at": file.created_at,
    }


def get_file(db: Session, file_id: str, *, include_deleted: bool = False) -> UploadedFile | None:
    row = db.scalar(select(UploadedFile).where(UploadedFile.file_id == file_id))
    if row is None:
        return None
    if row.deleted_at and not include_deleted:
        return None
    return row


def is_referenced(db: Session, file_id: str) -> bool:
    if db.scalar(select(Experiment.id).where(Experiment.question_file_id == file_id).limit(1)):
        return True
    if db.scalar(select(ExperimentFile.id).where(ExperimentFile.file_id == file_id).limit(1)):
        return True
    like = f"%{file_id}%"
    if db.scalar(
        select(EvalItem.id)
        .where(or_(EvalItem.file_id.like(like), EvalItem.files_json.cast(String).like(like)))
        .limit(1)
    ):
        return True
    return False


def delete_file(db: Session, file: UploadedFile) -> dict:
    if is_referenced(db, file.file_id):
        raise HTTPException(
            status_code=409,
            detail="该文件已被实验任务或评测题引用，不能删除（可先解除关联）",
        )
    path = absolute_path(file)
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        logger.warning("删除物理文件失败 %s：%s", path, exc)
        raise HTTPException(status_code=500, detail="删除服务器文件失败")
    file.deleted_at = now_iso()
    db.commit()
    return {"ok": True, "file_id": file.file_id}


def clean_tmp_dir() -> None:
    tmp = upload_root() / "_tmp"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
