"""敏感信息脱敏（验收修复 P2-3）。

供应商的错误原文里常常带回账号/项目标识（`ak-…`、`org-…`、`proj-…`）、
Bearer Token 或 API Key。这些内容一旦落库、出现在 `/record`、导出 JSON 或页面上，
就等于把凭证泄漏给使用者。

本模块是**唯一**的脱敏入口，规则集中在此处维护：
- `redact_secrets(text, extra=...)`：把敏感片段替换成 `******`，其余文字（错误码、
  状态描述、建议）保持原样，保证错误仍然可读；
- `redact_tree(obj, extra=...)`：对 dict / list 递归脱敏，供 `/record` 与导出使用；
- `register_secret(value)`：把运行时真正在用的 Key 登记进来，即使它没有
  `ak-` 之类前缀也能被替换掉。

注意：脱敏不是截断。截断只保留首尾若干字符，中间的真实报错原因会丢；这里只替换凭证片段。
"""

from __future__ import annotations

import re
import threading
from typing import Any, Iterable

MASK = "******"

# 供应商常见凭证/账号标识前缀：ak-(火山) org-/proj-(组织/项目) ep-(豆包接入点) sk-(OpenAI/Moonshot)
_PREFIXED_RE = re.compile(r"(?i)\b(ak|org|proj|ep|sk|ms)-([A-Za-z0-9_\-]{6,})")
# Authorization: Bearer xxx
_BEARER_RE = re.compile(r"(?i)\b(bearer)(\s+)([A-Za-z0-9\-\._~\+/=]{8,})")
# api_key = "xxx" / "apiKey": "xxx" / access_token: xxx / authorization: xxx / x-api-key: xxx
# 值的第一个字符不能是 *（已经打过码的不要再打一遍），也不能是 Bearer 关键字本身
# （authorization: Bearer <token> 由 _BEARER_RE 处理，保留 Bearer 字样便于阅读）
_KV_RE = re.compile(
    r"(?i)((?:api[_-]?key|apikey|access[_-]?token|secret[_-]?key|authorization|auth[_-]?token)"
    r"\s*[:=]\s*[\"']?)(?!(?:bearer)\b)([^\s\"',;}\)\*]{6,})"
)

_lock = threading.Lock()
_registered: set[str] = set()


def register_secret(value: str | None) -> None:
    """登记一个真实在用的凭证值（没有前缀也能脱敏）。"""
    text = (value or "").strip()
    if len(text) < 8:
        return
    with _lock:
        _registered.add(text)


def register_secrets(values: Iterable[str | None]) -> None:
    for v in values:
        register_secret(v)


def known_secrets() -> set[str]:
    with _lock:
        return set(_registered)


def _mask_registered(text: str) -> str:
    """已知凭证值按长度倒序替换，避免短值先替换把长值切碎。"""
    for secret in sorted(known_secrets(), key=len, reverse=True):
        if secret and secret in text:
            text = text.replace(secret, MASK)
    return text


def redact_secrets(text: str | None, *, extra: Iterable[str | None] = ()) -> str:
    """把文本里的凭证/账号标识替换成 `******`，其余内容保持可读。"""
    raw = "" if text is None else str(text)
    if not raw:
        return ""
    out = _mask_registered(raw)
    for value in extra:
        v = (value or "").strip()
        if len(v) >= 6 and v in out:
            out = out.replace(v, MASK)
    out = _BEARER_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", out)
    out = _PREFIXED_RE.sub(lambda m: f"{m.group(1)}-{MASK}", out)
    out = _KV_RE.sub(lambda m: f"{m.group(1)}{MASK}", out)
    return out


def redact_tree(obj: Any, *, extra: Iterable[str | None] = ()) -> Any:
    """对 dict / list / str 递归脱敏（数字、布尔、None 原样返回）。"""
    if isinstance(obj, str):
        return redact_secrets(obj, extra=extra)
    if isinstance(obj, dict):
        return {k: redact_tree(v, extra=extra) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_tree(v, extra=extra) for v in obj]
    return obj


__all__ = [
    "MASK",
    "known_secrets",
    "redact_secrets",
    "redact_tree",
    "register_secret",
    "register_secrets",
]
