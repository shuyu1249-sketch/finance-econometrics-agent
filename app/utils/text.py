"""文本与文件名工具：所有用户提交的文件名只作为“展示名”，绝不参与服务器路径拼接。"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

# 允许的字符：中英文、数字、空格、点、下划线、连字符、括号
_SAFE_NAME_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff ._\-()（）\[\]]+")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class FilenameError(ValueError):
    pass


def sanitize_filename(raw: str | None, *, fallback: str = "upload") -> str:
    """把客户端提交的文件名清洗成安全的展示名。

    - 只保留最后一段（去掉 C:\\path\\to、../../ 之类的路径成分）
    - 去掉控制字符与路径分隔符
    - 长度限制 120 字符
    """
    name = (raw or "").strip()
    if not name:
        return fallback
    # Windows 与 POSIX 分隔符都处理，防止路径穿越
    name = name.replace("\\", "/").split("/")[-1]
    name = unicodedata.normalize("NFKC", name)
    name = _CONTROL_RE.sub("", name)
    name = _SAFE_NAME_RE.sub("_", name).strip(" .")
    if not name or name in {".", ".."}:
        return fallback
    if len(name) > 120:
        stem, dot, suffix = name.rpartition(".")
        if dot and len(suffix) <= 10:
            name = stem[: 120 - len(suffix) - 1] + "." + suffix
        else:
            name = name[:120]
    return name


def ext_of(name: str) -> str:
    return Path(name).suffix.lower().lstrip(".")


def safe_ext(ext: str) -> str:
    e = (ext or "").lower().lstrip(".")
    if not re.fullmatch(r"[a-z0-9]{1,8}", e or ""):
        raise FilenameError("文件扩展名不合法")
    return e


def truncate(text: str, limit: int = 2000) -> str:
    if text is None:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…（已截断，共 %d 字符）" % len(text)
