"""错误回退与重新规划（Agent 核心能力优化 · 能力一）。

A11 只解决“代码写错/跑不通”，但有些失败是**路线错**：
    - 把面板数据当普通横截面（改多少遍代码都不会对）；
    - 题目要的是 CAPM，却按描述统计在算；
    - 数据列名/结构没看清，模型一直引用不存在的列。

本模块负责在 A11 之后做一次“错误归因”，把失败分成：
    infra          执行环境/基础设施故障 —— 不重规划、不改代码，直接如实报错；
    code           语法/运行错误 —— 交给 A11（已达上限则不重规划）；
    data_structure 列名/格式/读取方式错 —— 重新检查数据结构后重规划；
    method         方法/模型选择错 —— 回到规则与方法选择重规划；
    task           任务理解/变量定义错 —— 重梳理需求后重规划；
    output         必输出要素缺失 —— 补输出要求后重规划；
    calculation    计算结果错 —— 属于 A11 范畴，不在本模块反复重规划。

硬约束：
    - 自动重新规划最多 `MAX_REPLANS` 次（默认 2），超过必须停止并说明原因；
    - 每次重规划都记录：触发原因、原方案、新方案、证据、执行结果；
    - 原方案没问题（校验通过/没有失败项）时绝不重规划。
"""

from __future__ import annotations

import re
from datetime import datetime

MAX_REPLANS = 2

# 错误类型
ERR_INFRA = "infra"
ERR_CODE = "code"
ERR_DATA = "data_structure"
ERR_METHOD = "method"
ERR_TASK = "task"
ERR_OUTPUT = "output"
ERR_CALC = "calculation"
ERR_NONE = "none"

ERROR_LABELS = {
    ERR_INFRA: "执行环境故障",
    ERR_CODE: "代码语法/运行错误",
    ERR_DATA: "数据结构/列名错误",
    ERR_METHOD: "分析方法选择错误",
    ERR_TASK: "任务理解/变量定义错误",
    ERR_OUTPUT: "输出要素缺失",
    ERR_CALC: "计算结果错误",
    ERR_NONE: "未发现问题",
}

REPLANNABLE = {ERR_DATA, ERR_METHOD, ERR_TASK, ERR_OUTPUT}

_METHOD_WORDS = ("方法", "模型", "固定效应", "随机效应", "面板", "GARCH", "VAR", "CAPM", "事件研究", "工具变量")
_TASK_WORDS = ("任务", "题目", "要求", "变量角色", "研究", "假设")
_DATA_WORDS = ("变量存在", "读取文件", "列", "字段", "数据类型", "无法读取", "缺少列")

_ID_HINTS = ("id", "code", "ticker", "symbol", "stkcd", "firm", "company")
_TIME_HINTS = ("date", "time", "year", "month", "quarter", "day")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def structure_of(entries: list[dict]) -> dict:
    """读取本次真实数据文件的结构（列名/类型/行数/面板键），失败时降级为 unknown。"""
    info: dict = {"files": [], "columns": [], "numeric": [], "rows": {}, "panel_candidate": False,
                  "has_id": False, "has_time": False, "groups": {}, "note": ""}
    try:
        import pandas as pd  # 局部导入，避免无数据任务也加载
    except Exception as exc:  # pragma: no cover
        info["note"] = f"pandas 不可用：{exc}"
        return info

    for entry in entries or []:
        path = str(entry.get("path") or "")
        name = str(entry.get("name") or "")
        if not path:
            continue
        try:
            if path.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(path, nrows=5000)
            elif path.lower().endswith(".dta"):
                df = pd.read_stata(path, convert_categoricals=False).head(5000)
            else:
                df = None
                for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1"):
                    try:
                        df = pd.read_csv(path, nrows=5000, encoding=enc, sep=None, engine="python")
                        break
                    except UnicodeDecodeError:
                        continue
                    except Exception:
                        df = pd.read_csv(path, nrows=5000, encoding=enc)
                        break
                if df is None:
                    raise RuntimeError("CSV 读取失败")
        except Exception as exc:
            info["note"] = f"{name} 读取失败：{type(exc).__name__}"
            continue

        cols = [str(c) for c in df.columns]
        numeric = [str(c) for c in df.select_dtypes("number").columns]
        info["files"].append({"name": name, "columns": cols, "rows": int(len(df))})
        info["columns"].extend(c for c in cols if c not in info["columns"])
        info["numeric"].extend(c for c in numeric if c not in info["numeric"])
        info["rows"][name] = int(len(df))

    lowered = [c.lower() for c in info["columns"]]
    info["has_id"] = any(any(h in c for h in _ID_HINTS) for c in lowered)
    info["has_time"] = any(any(h in c for h in _TIME_HINTS) for c in lowered)
    info["panel_candidate"] = bool(info["has_id"] and info["has_time"])
    if info["panel_candidate"]:
        info["panel_keys_note"] = "检测到个体标识列与时间列，可按面板数据读取（个体×时间）"
    return info


def _failed_checks(validation: dict | None) -> list[dict]:
    if not validation:
        return []
    out = []
    for c in validation.get("checks") or []:
        if str(c.get("status")) != "failed":
            continue
        # “方法落地：X”是 A12 对代码做静态痕迹检查（没看到专用调用）。
        # 这只能说明代码写法可能不合规，属于 A11/实现层问题，不能据此断定“分析路线错”；
        # 真正的方法路线问题由 A12 的实质性检查失败或 A10 的决策理由来判定。
        if str(c.get("name") or "").startswith("方法落地"):
            continue
        out.append(c)
    return out


def classify_failure(
    *,
    attempt: dict | None,
    validation: dict | None = None,
    profile=None,
    structure: dict | None = None,
    decision: dict | None = None,
) -> dict:
    """把一次失败归因。返回 {error_type, needs_replan, action, reason, evidence}。"""
    attempt = attempt or {}
    structure = structure or {}
    exec_status = str(attempt.get("status") or "")
    if exec_status in {"infra_error", "disabled"}:
        return {
            "error_type": ERR_INFRA,
            "needs_replan": False,
            "action": "stop",
            "reason": "执行器/环境故障，属于基础设施问题，改代码或重规划都无效",
            "evidence": str(attempt.get("error") or exec_status)[:300],
        }

    # 代码根本没跑通（执行失败/超时）：属于 A11 修复范围。即使 A10/错误文本里出现
    # “列不存在”这类字眼，也不能凭执行失败就判定“分析路线错”——A11 已达上限就如实失败，
    # 只有 A12 的**校验结论**（下面 failed checks）才作为重规划证据。
    if exec_status in {"failed", "error", "timeout"} and not _failed_checks(validation):
        return {
            "error_type": ERR_CODE,
            "needs_replan": False,
            "action": "repair",
            "reason": "代码执行未通过，属于 A11 修复范围；不能靠重规划掩盖执行错误",
            "evidence": str(attempt.get("error") or attempt.get("stderr") or "")[-300:],
        }

    failed = _failed_checks(validation)
    if failed:
        cats = {str(c.get("category") or "") for c in failed}
        names = "；".join(str(c.get("name") or "") for c in failed)[:500]
        expected = "；".join(str(c.get("expected") or "") for c in failed)[:400]
        if "variable" in cats or "data" in cats:
            return {
                "error_type": ERR_DATA,
                "needs_replan": True,
                "action": "replan",
                "reason": "独立校验发现变量/数据读取与真实数据不一致，需要重新检查数据结构与读取方案",
                "evidence": names,
                "failed_checks": failed,
            }
        if any(w in names for w in _METHOD_WORDS):
            return {
                "error_type": ERR_METHOD,
                "needs_replan": True,
                "action": "replan",
                "reason": "独立校验显示分析方法/模型与任务要求不匹配，需要回到规则与方法选择重规划",
                "evidence": names,
                "failed_checks": failed,
            }
        if "requirement" in cats or any(w in names for w in _TASK_WORDS):
            return {
                "error_type": ERR_TASK,
                "needs_replan": True,
                "action": "replan",
                "reason": "独立校验显示题目要求/变量定义未被满足，需要重梳理需求",
                "evidence": (names + ("｜" + expected if expected else ""))[:600],
                "failed_checks": failed,
            }
        if "calculation" in cats or "metric" in cats:
            return {
                "error_type": ERR_CALC,
                "needs_replan": False,
                "action": "repair",
                "reason": "失败集中在计算结果本身，属于 A11 修复范围；A11 已达上限则停止，不用重规划掩盖计算错误",
                "evidence": names,
                "failed_checks": failed,
            }
        return {
            "error_type": ERR_OUTPUT,
            "needs_replan": True,
            "action": "replan",
            "reason": "校验未通过但无法归类到具体环节，按输出要求重新生成一次（有次数上限）",
            "evidence": names,
            "failed_checks": failed,
        }

    # A10 判断“需要修正”且 A11 已经修不动时，再看错误文本
    dec = decision or attempt.get("decision") or {}
    if dec and str(dec.get("decision") or "") == "needs_revision":
        text = " ".join(
            [
                str(dec.get("reason") or ""),
                " ".join(str(x) for x in (dec.get("missing_requirements") or [])),
                str(attempt.get("stderr") or "")[-2000:],
                str(attempt.get("error") or ""),
            ]
        )
        low = text.lower()
        if any(w in low for w in ("keyerror", "no such column", "not in index", "column", "columns", "列", "字段")):
            return {
                "error_type": ERR_DATA,
                "needs_replan": True,
                "action": "replan",
                "reason": "执行或决策显示列名/字段与数据不一致，需要重新检查数据结构",
                "evidence": text[:300],
            }
        if any(w in low for w in ("syntaxerror", "indentationerror", "traceback")):
            return {
                "error_type": ERR_CODE,
                "needs_replan": False,
                "action": "repair",
                "reason": "仍是代码语法/运行错误，属于 A11 修复范围",
                "evidence": text[:300],
            }
        if any(w.lower() in low for w in _METHOD_WORDS):
            return {
                "error_type": ERR_METHOD,
                "needs_replan": True,
                "action": "replan",
                "reason": "决策认为方法/模型与任务不匹配，需要重新规划分析路线",
                "evidence": text[:300],
            }
        if any(w in low for w in _TASK_WORDS):
            return {
                "error_type": ERR_TASK,
                "needs_replan": True,
                "action": "replan",
                "reason": "决策认为题目要求/变量关系未被正确理解",
                "evidence": text[:300],
            }

    return {
        "error_type": ERR_NONE,
        "needs_replan": False,
        "action": "none",
        "reason": "没有发现需要重新规划的失败证据",
        "evidence": "",
    }


def build_adjustment(
    *,
    error_type: str,
    structure: dict,
    profile=None,
    validation: dict | None = None,
    previous_methods: list[str] | None = None,
) -> dict:
    """生成新的分析方案（确定性规则，不让模型自己“决定换路线”）。"""
    old = list(previous_methods or getattr(profile, "methods", []) or [])
    new = list(old)
    changes: list[str] = []
    data_notes: list[str] = []
    extra_outputs: list[str] = []
    columns = list(structure.get("columns") or [])
    numeric = list(structure.get("numeric") or [])

    if columns:
        data_notes.append("数据实际列名（只允许使用这些列，不得编造）：" + "、".join(columns[:30]))
    if structure.get("panel_candidate"):
        data_notes.append(
            "已检测到个体标识与时间列，必须按面板结构读取并构造 (个体, 时间) 索引；"
            "若方法为面板回归，标准误按个体聚类并说明"
        )

    if error_type in {ERR_METHOD, ERR_TASK}:
        if structure.get("panel_candidate") and "panel_fe" not in new:
            new = new + ["panel_fe"]
            changes.append("加入面板固定效应（panel_fe）：数据结构含个体+时间维度")
        if error_type == ERR_TASK:
            changes.append("重新核对题目要求的变量角色与样本范围，删除题目未要求的额外模型")
        if not changes:
            changes.append("按规则第六章的替代方法重新选择，并降低模型复杂度以避免再次误配")
    elif error_type == ERR_DATA:
        changes.append("按真实列名重写数据读取与变量映射；缺列时明确报缺失，不得用近似列硬凑")
        if numeric:
            data_notes.append("可用数值列：" + "、".join(numeric[:20]))
    elif error_type == ERR_OUTPUT:
        for check in _failed_checks(validation):
            if str(check.get("expected") or "").strip():
                extra_outputs.append(str(check.get("expected")).strip()[:200])
        changes.append("补齐未通过的输出要素（结论/样本范围/诊断/局限），不得只给代码不解释")
    else:
        changes.append("按当前证据重新生成一次，保持方法不变但修正实现")

    return {
        "old_methods": old,
        "new_methods": new,
        "changes": changes,
        "data_notes": data_notes,
        "extra_outputs": extra_outputs[:6],
        "column_count": len(columns),
    }


def prompt_block(event: dict, *, max_replans: int = MAX_REPLANS) -> str:
    adj = event.get("adjustment") or {}
    lines = [
        f"【自动重新规划 · 第 {event.get('round')}/{max_replans} 次】",
        f"触发原因：{event.get('reason') or ''}",
        f"错误类型：{ERROR_LABELS.get(event.get('error_type'), event.get('error_type') or '')}",
        f"原方案方法：{'、'.join(adj.get('old_methods') or []) or '（未记录）'}",
        f"新方案方法：{'、'.join(adj.get('new_methods') or []) or '（保持原方法）'}",
    ]
    for change in adj.get("changes") or []:
        lines.append(f"- 调整：{change}")
    for note in adj.get("data_notes") or []:
        lines.append(f"- 数据口径：{note}")
    if adj.get("extra_outputs"):
        lines.append("- 必须补齐的输出：" + "；".join(adj["extra_outputs"]))
    if event.get("evidence"):
        lines.append(f"- 上次失败证据：{str(event.get('evidence'))[:300]}")
    lines.append(
        "硬约束：这是一次**换路线**的重写，不是把上一份代码小修；必须重新读取数据、核对变量角色、"
        "按新方案实现，并在代码注释中说明与上一版的差异。禁止输出与上一版相同的代码。"
    )
    return "\n".join(lines)


def new_state(max_replans: int = MAX_REPLANS) -> dict:
    return {
        "version": "replan-v1",
        "max_replans": int(max_replans),
        "count": 0,
        "events": [],
        "created_at": _now(),
    }


def append_event(state: dict | None, event: dict) -> dict:
    data = dict(state or new_state())
    events = list(data.get("events") or [])
    events.append(event)
    data["events"] = events
    data["count"] = len(
        {
            int(e.get("round") or 0)
            for e in events
            if e.get("status") in {"executed", "succeeded", "failed"}
        }
    )
    data["updated_at"] = _now()
    return data


def remaining(state: dict | None, max_replans: int = MAX_REPLANS) -> int:
    used = int((state or {}).get("count") or 0)
    return max(0, int(max_replans) - used)


def summary_line(state: dict | None) -> str:
    if not state or not state.get("events"):
        return "未触发重新规划"
    last = state["events"][-1]
    return (
        f"重新规划 {state.get('count', 0)}/{state.get('max_replans')} 次"
        f"｜最近原因：{last.get('reason') or ''}"
    )
