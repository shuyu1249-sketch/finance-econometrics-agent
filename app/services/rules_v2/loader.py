"""V2.0 规则配置加载器。

规则正文来自同学整理的《金融计量 AI Agent 任务执行规则 V2.0》，
这里把它落成**一份只读的结构化配置**（`rules_v2.json`）：
- 任务类型 T1—T9、四项条件判断、默认参数表（表3-3）、12 个方法模块（七要素）、
  库映射（表7-1）、错误分类（表8-1）、输出要素（表9-1）、终止条件（第十章）、声明清单（9.5）。

设计原则：
1. 配置与代码分离：改规则口径只改 JSON，不改执行逻辑；
2. 只读 + 带指纹：加载时算 SHA-256，写进运行记录，事后可核对“这次用的是哪一版规则”；
3. 加载失败不静默：JSON 坏了直接抛错（启动自检会暴露），不悄悄退化成“没有规则”。
"""

from __future__ import annotations

import hashlib
import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_PATH = Path(__file__).with_name("rules_v2.json")

# 规则引擎自身版本：与规则文档版本分开，便于记录“引擎实现版本”
ENGINE_VERSION = "rules-v2.0-engine-1"

_lock = threading.Lock()


class RuleConfigError(RuntimeError):
    """规则配置无法加载（缺文件 / JSON 语法错 / 缺关键字段）。"""


@lru_cache(maxsize=1)
def _load_cached(path: str) -> dict[str, Any]:
    file = Path(path)
    if not file.exists():
        raise RuleConfigError(f"规则配置文件不存在：{file}")
    raw = file.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - 配置写坏时才会走到
        raise RuleConfigError(f"规则配置 JSON 解析失败：{exc}") from exc
    for key in ("meta", "task_types", "defaults", "methods", "errors", "outputs", "termination"):
        if key not in data:
            raise RuleConfigError(f"规则配置缺少必需字段：{key}")
    data["_sha256"] = hashlib.sha256(raw).hexdigest()
    data["_bytes"] = len(raw)
    return data


def load() -> dict[str, Any]:
    """返回规则配置（同一进程内缓存；测试可用 clear_cache() 重载）。"""
    with _lock:
        return _load_cached(str(DATA_PATH))


def clear_cache() -> None:
    _load_cached.cache_clear()


def version() -> str:
    return str(load().get("meta", {}).get("version") or "")


def digest() -> str:
    return str(load().get("_sha256") or "")


def engine_version() -> str:
    return ENGINE_VERSION


def defaults_map() -> dict[str, dict]:
    return {str(item["key"]): item for item in load().get("defaults", [])}


def task_types() -> list[dict]:
    return list(load().get("task_types", []))


def task_type(code: str) -> dict | None:
    for item in task_types():
        if str(item.get("code")) == str(code):
            return item
    return None


def methods() -> list[dict]:
    return list(load().get("methods", []))


def method(key: str) -> dict | None:
    for item in methods():
        if str(item.get("key")) == str(key):
            return item
    return None


def errors() -> list[dict]:
    return list(load().get("errors", []))


def error(code: str) -> dict | None:
    for item in errors():
        if str(item.get("code")) == str(code):
            return item
    return None


def outputs() -> dict[str, dict]:
    return dict(load().get("outputs", {}))


def termination() -> dict:
    return dict(load().get("termination", {}))


def declarations() -> list[str]:
    return list(load().get("declarations", []))


def libraries() -> list[dict]:
    return list(load().get("libraries", []))


def allowed_imports() -> set[str]:
    return {str(x).lower() for x in load().get("allowed_imports", [])}


def process() -> list[dict]:
    return list(load().get("process", []))


def success_levels() -> list[dict]:
    return list(load().get("success_levels", []))
