"""为提示词准备“数据结构画像”。

为什么需要这个文件：
数据库（files 表）里只存了列名、行列数、缺失总数和 30 行预览，**没有字段类型**；
而第二阶段要求把「文件名称、字段名称、数据类型、样本量」一起交给模型。

所以这里在上传文件上重新读前 2000 行，用 pandas 推断 dtype；读失败就退回数据库里的
既有元信息（只有列名、没有类型），**绝不让画像失败阻断模型调用**。

本模块只读文件、不写数据库、不拼提示词（拼提示词在 llm/prompts.py）。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from app.models import Experiment, UploadedFile
from app.services import file_service

logger = logging.getLogger(__name__)

SAMPLE_ROWS = 2000     # 只读这么多行来推断类型（够用且快）
PREVIEW_ROWS = 2       # 给模型看的样例行数
MAX_COLUMNS = 80       # 列太多会撑爆 token
MAX_FILES = 5          # 一次最多描述 5 个数据文件
CELL_MAX = 40          # 单个样例值最长字符数

_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1")


def _dtype_label(dtype) -> str:
    """把 pandas dtype 压成中文短标签，省 token。"""
    name = str(dtype)
    if name.startswith(("int", "uint")):
        return "整数"
    if name.startswith("float"):
        return "浮点"
    if name.startswith("bool"):
        return "布尔"
    if "datetime" in name or "date" in name:
        return "日期时间"
    if name.startswith("category"):
        return "分类"
    if name in {"object", "string", "str"}:
        return "文本/混合"
    return name


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value).replace("\n", " ").strip()
    return text[:CELL_MAX]


def _read_head(row: UploadedFile) -> pd.DataFrame:
    """读前 SAMPLE_ROWS 行；失败直接抛异常，由调用方降级。"""
    path = file_service.absolute_path(row)
    ext = (row.ext or "").lower()

    if ext == "csv":
        last: Exception | None = None
        for enc in _TEXT_ENCODINGS:
            try:
                return pd.read_csv(
                    path, encoding=enc, sep=None, engine="python",
                    nrows=SAMPLE_ROWS, skip_blank_lines=True,
                )
            except UnicodeDecodeError as exc:
                last = exc
                continue
            except Exception as exc:
                last = exc
                break
        raise last or RuntimeError("CSV 读取失败")

    if ext in {"xlsx", "xls"}:
        engine = "openpyxl" if ext == "xlsx" else "xlrd"
        sheet = row.sheet or 0
        return pd.read_excel(path, sheet_name=sheet, nrows=SAMPLE_ROWS, engine=engine)

    if ext == "dta":
        return pd.read_stata(path, convert_categoricals=False).head(SAMPLE_ROWS)

    if ext == "json":
        text = path.read_text(encoding="utf-8", errors="replace")
        data = json.loads(text)
        payload = data
        if isinstance(data, dict):
            for key in ("data", "items", "records", "rows"):
                if isinstance(data.get(key), list):
                    payload = data[key]
                    break
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            return pd.DataFrame(payload).head(SAMPLE_ROWS)
        if isinstance(payload, list):
            return pd.DataFrame({"value": payload}).head(SAMPLE_ROWS)
        raise ValueError("JSON 不是记录数组")

    if ext == "txt":
        for enc in _TEXT_ENCODINGS:
            try:
                return pd.read_csv(
                    path, encoding=enc, sep=None, engine="python",
                    nrows=SAMPLE_ROWS, skip_blank_lines=True,
                )
            except Exception:
                continue
        raise ValueError("文本文件无法按表格读取")

    raise ValueError(f"不支持的格式 {ext}")


def _profile_from_frame(df: pd.DataFrame) -> dict:
    columns: list[dict] = []
    for col in list(df.columns)[:MAX_COLUMNS]:
        series = df[col]
        samples = [_cell(v) for v in series.dropna().head(3).tolist()]
        columns.append(
            {
                "name": str(col),
                "dtype": _dtype_label(series.dtype),
                "missing": int(series.isna().sum()),
                "sample": " | ".join([s for s in samples if s]),
            }
        )
    preview: list[dict] = []
    for _, record in df.head(PREVIEW_ROWS).iterrows():
        preview.append({str(k): _cell(v) for k, v in record.items()})
    return {
        "columns": columns,
        "preview": preview,
        "cols_total": int(len(df.columns)),
        "sampled_rows": int(len(df)),
    }


def _profile_from_meta(row: UploadedFile) -> dict:
    """降级：用上传时解析出来的列名与预览（没有字段类型）。"""
    names = [str(c) for c in (row.columns_json or [])][:MAX_COLUMNS]
    columns = [{"name": n, "dtype": "", "missing": None, "sample": ""} for n in names]
    preview: list[dict] = []
    raw = row.preview_json or {}
    headers = [str(h) for h in (raw.get("headers") or [])]
    for values in (raw.get("rows") or [])[:PREVIEW_ROWS]:
        preview.append({headers[i]: _cell(v) for i, v in enumerate(values) if i < len(headers)})
    return {
        "columns": columns,
        "preview": preview,
        "cols_total": row.cols or len(names),
        "sampled_rows": None,
    }


def profile_file(row: UploadedFile) -> dict:
    """单个文件的结构画像。永远返回 dict，不抛异常。"""
    profile = {
        "file_id": row.file_id,
        "name": row.original_name,
        "format": row.ext,
        "size": row.size,
        "rows": row.rows,
        "cols": row.cols,
        "missing": row.missing,
        "columns": [],
        "preview": [],
        "note": "",
    }
    try:
        df = _read_head(row)
    except Exception as exc:
        logger.warning("数据画像读取失败 %s：%s", row.original_name, exc)
        profile.update(_profile_from_meta(row))
        profile["note"] = f"未能重新读取文件（{type(exc).__name__}），字段类型缺失，以下结构来自上传时的解析结果"
        return profile

    profile.update(_profile_from_frame(df))
    profile["note"] = f"字段类型与缺失数基于前 {SAMPLE_ROWS} 行样本推断"
    return profile


def profile_experiment_files(
    db: Session, exp: Experiment, *, max_files: int = MAX_FILES
) -> list[dict]:
    """一次任务的全部数据文件画像（按任务里的关联顺序，最多 max_files 个）。"""
    profiles: list[dict] = []
    relations = [rel for rel in exp.files if rel.role == "data"][:max_files]
    for rel in relations:
        row = file_service.get_file(db, rel.file_id, include_deleted=True)
        if row is None:
            profiles.append(
                {
                    "file_id": rel.file_id,
                    "name": rel.name,
                    "format": rel.format,
                    "rows": rel.rows,
                    "cols": rel.cols,
                    "columns": [],
                    "preview": [],
                    "note": "该文件在服务器上已不存在，无法读取",
                }
            )
            continue
        profiles.append(profile_file(row))
    return profiles
