"""A13 结果输出：只读派生层。

职责边界（重要）：
- 本模块**不写数据库、不改任务状态、不重新计算任何统计结果**；
- 只从已落库的真实记录里读出 A8—A12 的产物，整理成前端结果页直接可用的结构；
- 所有展示字段都能追溯到具体字段（attempts_json / validation_json / status），
  没有数据就返回空值，绝不补默认的“成功”。

两件事：
1. `derive_final_output(attempts)`：从最后一次执行记录里取模型自己打印的
   `RESULT_JSON:` 行，解析出结论与指标（数值原样搬运，不做换算、不补缺）。
2. `derive_outcome(...)`：把 status / A10 决策 / A11 纠错 / A12 校验组合成一个
   “任务结论”，明确区分成功、校验未通过、最大重试、环境错误、无法验证等。
"""

from __future__ import annotations

import json
import math
from typing import Any

from app.services.validation import metrics as metrics_mod
from app.services.validation import rules as rules_mod

# 任务结论码 -> 中文标签
OUTCOME_LABELS: dict[str, str] = {
    "running": "仍在执行",
    "awaiting_input": "等待补充信息",
    "completed": "任务成功完成",
    "partial": "部分完成",
    "validation_failed": "独立校验未通过",
    "unverifiable": "无法验证",
    "max_retries": "达到最大纠错次数仍未完成",
    "exec_failed": "执行失败",
    "needs_revision": "任务未完成（模型判断需要修正）",
    "infra_error": "执行环境错误",
    "cancelled": "任务已取消",
    "failed": "任务失败",
}

# 语气：ok / warn / bad / run / unk —— 前端据此选样式，但文字标签始终同时显示
OUTCOME_TONES: dict[str, str] = {
    "running": "run",
    "awaiting_input": "warn",
    "completed": "ok",
    "partial": "warn",
    "validation_failed": "bad",
    "unverifiable": "warn",
    "max_retries": "bad",
    "exec_failed": "bad",
    "needs_revision": "warn",
    "infra_error": "bad",
    "cancelled": "unk",
    "failed": "bad",
}

EXECUTED = {"success", "failed", "timeout", "infra_error"}
TERMINAL = {"succeeded", "failed", "partial", "error", "cancelled"}

# RESULT_JSON 里可能承载“结论”的键，按优先级取第一个非空字符串
CONCLUSION_KEYS = ("conclusion", "answer", "summary", "analysis", "result_text")
MISSING_KEYS = ("missing", "missing_note", "limitations", "notes")


def _last_executed(attempts: list[dict]) -> dict | None:
    """最后一次真正执行过的 attempt（有 stdout 或状态属于已执行）。

    优先使用 runner 标记的 `selected_for_final`：成功基线保护会把最终选择指回
    真实成功的那一次，失败的修复尝试仍留在 attempts 里供追溯。
    """
    for att in reversed(attempts or []):
        if isinstance(att, dict) and att.get("selected_for_final"):
            return att
    for att in reversed(attempts or []):
        if not isinstance(att, dict):
            continue
        if att.get("status") in EXECUTED or (att.get("stdout") or "").strip():
            return att
    return None


def _conclusion_of(payload: dict) -> str:
    for key in CONCLUSION_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _missing_of(payload: dict) -> str:
    for key in MISSING_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list) and value:
            return "；".join(str(v) for v in value if str(v).strip())
    return ""


def _metric_label(canonical: str, raw_key: str) -> str:
    spec = rules_mod.METRIC_CATALOG.get(canonical)
    if spec is not None and spec.label:
        return spec.label
    return raw_key


def _metric_rows(bundle: metrics_mod.MetricsBundle) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    for canonical, mv in (bundle.by_canonical or {}).items():
        if canonical in seen:
            continue
        seen.add(canonical)
        value: Any = mv.value if mv.value is not None else mv.text
        label = _metric_label(canonical, mv.raw_key)
        ddof = getattr(mv, "ddof", None)
        if canonical == "std" and ddof is not None:
            # 指标卡上直接标出口径，避免样本/总体标准差被看成同一个数
            label = f"{label}（{'样本' if ddof == 1 else '总体'}，ddof={ddof}）"
        rows.append(
            {
                "key": canonical,
                "raw_key": mv.raw_key,
                "label": label,
                "value": value,
                "text": mv.text,
                "percent": bool(mv.percent),
                "robust": bool(mv.robust),
                "ddof": ddof,
                "source": mv.source,
            }
        )
    return rows


def _robust_extra_rows(payload: dict | None, existing: list[dict]) -> list[dict]:
    """稳健口径（hc1/robust/hac/cluster）单独补一行。

    A12 的 `metrics._put` 在同一指标出现普通口径与稳健口径时只保留普通口径
    （独立重算用的是经典标准误）。A13 展示层两头都要给用户看，所以把
    RESULT_JSON.metrics 里被丢掉的稳健口径单独列出来，并标明“稳健口径”。
    """
    if not isinstance(payload, dict):
        return []
    obj = payload.get("metrics")
    if not isinstance(obj, dict):
        return []
    have = {r.get("raw_key") for r in existing}
    rows: list[dict] = []
    for raw_key, value in obj.items():
        key = str(raw_key)
        if key in have or not metrics_mod.ROBUST_KEY_RE.search(key):
            continue
        canonical = rules_mod.match_key(key)
        if not canonical:
            continue
        num, text, percent = metrics_mod._to_float(value)
        if num is None:
            continue
        rows.append(
            {
                "key": canonical + "_robust",
                "raw_key": key,
                "label": _metric_label(canonical, key) + " · 稳健口径",
                "value": num,
                "text": text,
                "percent": percent,
                "robust": True,
                "source": "result_json",
            }
        )
    return rows


def _scalar_metrics(payload: dict | None, prefix: str = "", depth: int = 0) -> list[tuple[str, str]]:
    """把 RESULT_JSON.metrics 展平成“键：可读数值”，保留多模型/多变量的全部结果。

    最终回答以前只取 conclusion；模型有时只写一句概括，导致“算出来了但答案里
    没有”。A13 在这里追加结构化指标附录，保证用户看到的答案覆盖全部计算值。
    """
    if not isinstance(payload, dict) or depth > 3:
        return []
    out: list[tuple[str, str]] = []
    metrics = payload.get("metrics") if depth == 0 else payload
    if not isinstance(metrics, dict):
        return []
    for key, value in metrics.items():
        if key in {"task", "missing", "conclusion"}:
            continue
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.extend(_scalar_metrics(value, prefix=f"{name}.", depth=depth + 1))
        elif isinstance(value, (list, tuple)):
            # 只展示短小的系数/日期列表；长数组（逐月 AUC、预测序列）不进最终回答。
            if 0 < len(value) <= 12 and all(isinstance(v, (int, float, str)) for v in value):
                out.append((name, "、".join(str(v) for v in value)))
        elif isinstance(value, bool):
            out.append((name, "是" if value else "否"))
        elif isinstance(value, (int, float)):
            if math.isfinite(float(value)):
                out.append((name, f"{float(value):.6g}"))
        elif isinstance(value, str) and value.strip() and value.lower() not in {"nan", "none", "null"}:
            out.append((name, value.strip()[:120]))
    return out


def _with_metric_appendix(answer: str, payload: dict | None) -> str:
    rows = _scalar_metrics(payload)
    if not rows:
        return answer
    # 最多 80 行，避免把逐月/逐日序列灌进最终回答；优先保留前面的核心指标。
    rows = rows[:80]
    body = "\n".join(f"{k}：{v}" for k, v in rows)
    appendix = "关键指标（结构化结果）：\n" + body
    text = (answer or "").strip()
    if not text:
        return "计算已完成。\n\n" + appendix
    return text + "\n\n" + appendix


def derive_final_output(attempts: list[dict] | None) -> dict:
    """从 attempts 里派生「最终输出」。

    返回字段：
    - final_answer / final_answer_source：结论文本及来源（result_json / ""）
    - result_metrics：模型 RESULT_JSON（及 stdout 的 `名称: 数值` 行）里解析出的指标
    - result_json_ok / result_json_error / result_attempt_index
    - result_missing_note / sample_size：模型自述的缺失项与样本量
    - result_payload：RESULT_JSON 原始对象（可能为 None）
    全部来自模型输出；没有 RESULT_JSON 时 final_answer 为空、result_metrics 可能来自 stdout。
    """
    empty = {
        "final_answer": "",
        "final_answer_source": "",
        "result_metrics": [],
        "result_json_ok": False,
        "result_json_error": "",
        "result_attempt_index": None,
        "result_missing_note": "",
        "sample_size": None,
        "result_payload": None,
    }
    att = _last_executed(attempts or [])
    if att is None:
        return empty

    stdout = str(att.get("stdout") or "")
    bundle = metrics_mod.extract_metrics(stdout)
    payload = bundle.result_json
    answer = _conclusion_of(payload) if isinstance(payload, dict) else ""
    answer = _with_metric_appendix(answer, payload if isinstance(payload, dict) else None)

    out = dict(empty)
    rows = _metric_rows(bundle)
    rows.extend(_robust_extra_rows(payload, rows))
    out.update(
        {
            "final_answer": answer,
            "final_answer_source": "result_json" if answer else "",
            "result_metrics": rows,
            "result_json_ok": bool(isinstance(payload, dict)),
            "result_json_error": bundle.result_json_error or ("" if payload else "脚本没有输出 RESULT_JSON 行"),
            "result_attempt_index": att.get("index"),
            "result_missing_note": (bundle.missing_note or (_missing_of(payload) if isinstance(payload, dict) else "")),
            "sample_size": bundle.sample_size,
            "result_payload": payload if isinstance(payload, dict) else None,
        }
    )
    return out


def _attempt_flag(attempts: list[dict], key: str, values: set[str]) -> bool:
    for att in attempts or []:
        if not isinstance(att, dict):
            continue
        if att.get(key) in values:
            return True
        corr = att.get("correction")
        if isinstance(corr, dict) and corr.get("status") in values:
            return True
    return False


def _correction_summary(attempts: list[dict]) -> dict:
    """取最后一次执行里 runner 写入的 correction 段（A11 汇总）。"""
    for att in reversed(attempts or []):
        if isinstance(att, dict) and isinstance(att.get("correction"), dict):
            return att["correction"]
    return {}


def _last_decision(attempts: list[dict]) -> dict:
    for att in reversed(attempts or []):
        if isinstance(att, dict) and isinstance(att.get("decision"), dict):
            return att["decision"]
    return {}


def derive_run_summary(run: Any) -> dict:
    """单模型的 A13 派生字段（不覆盖任何已有字段）。"""
    attempts = list(getattr(run, "attempts_json", None) or [])
    derived = derive_final_output(attempts)
    decision = _last_decision(attempts)
    correction = _correction_summary(attempts)
    stored_answer = str(getattr(run, "answer", "") or "")
    if stored_answer.strip() and not derived["final_answer"]:
        derived["final_answer"] = stored_answer
        derived["final_answer_source"] = "db"
    return {
        "final_answer": derived["final_answer"],
        "final_answer_source": derived["final_answer_source"],
        "result_metrics": derived["result_metrics"],
        "result_json_ok": derived["result_json_ok"],
        "result_json_error": derived["result_json_error"],
        "result_attempt_index": derived["result_attempt_index"],
        "result_missing_note": derived["result_missing_note"],
        "sample_size": derived["sample_size"],
        "decision": decision,
        "correction": correction,
    }


def _validation_status(validation: dict | None) -> str:
    if not isinstance(validation, dict):
        return ""
    return str(validation.get("validation_status") or validation.get("status") or "")


def derive_outcome(exp: Any, runs: list[Any], validation_models: dict | None = None) -> dict:
    """把任务状态、A10、A11、A12 组合成“任务结论”。

    返回 {code, label, tone, detail}。code 取自 OUTCOME_LABELS。
    判定顺序（前面的优先级更高）：
    running → cancelled → infra_error → max_retries → validation_failed
    → unverifiable → needs_revision → completed → partial/failed
    """
    status = str(getattr(exp, "status", "") or "")
    runs = list(runs or [])
    vm = validation_models or {}
    total = len(runs)
    ok_runs = [r for r in runs if getattr(r, "status", "") == "succeeded"]
    failed_runs = [r for r in runs if getattr(r, "status", "") in {"failed", "error", "timeout", "cancelled"}]

    def result(code: str, detail: str) -> dict:
        return {
            "code": code,
            "label": OUTCOME_LABELS.get(code, code),
            "tone": OUTCOME_TONES.get(code, "unk"),
            "detail": detail,
        }

    if status == "awaiting_input":
        return result("awaiting_input", "任务已暂停，等待你补充关键信息后继续（不是失败，也不是仍在计算）")

    if status not in TERMINAL:
        return result("running", "任务尚未结束，页面内容会随事件流更新")

    if status == "cancelled":
        return result("cancelled", "任务被取消，结果不完整")

    infra_hits = [
        getattr(r, "model_name", "") or getattr(r, "model_id", "")
        for r in runs
        if _attempt_flag(list(getattr(r, "attempts_json", None) or []), "status", {"infra_error", "disabled"})
        or getattr(r, "status", "") == "error"
    ]
    if infra_hits:
        return result("infra_error", "执行环境出错（" + "、".join(infra_hits) + "），不是代码逻辑错误")

    max_retry = [
        getattr(r, "model_name", "") or getattr(r, "model_id", "")
        for r in runs
        if _attempt_flag(list(getattr(r, "attempts_json", None) or []), "status", {"max_retries"})
    ]
    if max_retry:
        return result("max_retries", "达到最大纠错次数仍未完成：" + "、".join(max_retry))

    val_items = []
    for r in runs:
        rep = vm.get(getattr(r, "model_id", ""))
        st = _validation_status(rep)
        if st:
            val_items.append((getattr(r, "model_name", "") or getattr(r, "model_id", ""), st, rep))

    fail_val = [f"{name}（{rep.get('failed_count', 0)} 项失败）" for name, st, rep in val_items if st == "failed"]
    if fail_val:
        return result("validation_failed", "独立校验未通过：" + "；".join(fail_val))

    if val_items and all(st == "unverifiable" for _, st, _ in val_items) and not ok_runs:
        return result("unverifiable", "缺少可核对的数据或计算依据，独立校验无法判定")

    if not val_items:
        # 没有 A12 报告：不能推断为“通过”
        pass

    decisions = []
    for r in runs:
        dec = _last_decision(list(getattr(r, "attempts_json", None) or []))
        decisions.append(getattr(r, "model_name", "") or getattr(r, "model_id", ""))
        if dec and dec.get("decision") and dec.get("decision") != "completed":
            return result(
                "needs_revision",
                "模型判断任务未完成：" + "、".join(decisions) + "；原因见 A10 决策",
            )

    if not runs:
        return result("failed", "没有模型执行记录")

    if failed_runs and not ok_runs:
        return result("exec_failed", "全部模型执行失败，失败原因见执行日志")

    if len(ok_runs) == total and len(val_items) == total:
        if all(st == "unverifiable" for _, st, _ in val_items):
            return result("unverifiable", "脚本执行成功，但缺少数据或计算依据，独立校验无法判定")
        if all(st == "passed" for _, st, _ in val_items):
            return result(
                "completed",
                "全部模型执行成功，A10 判断完成，A12 独立校验通过（" + "、".join(f"{n} {st}" for n, st, _ in val_items) + "）",
            )
        partial_val = [n for n, st, _ in val_items if st == "partial"]
        if partial_val:
            return result("partial", "脚本执行成功，独立校验部分通过：" + "、".join(partial_val))

    if len(ok_runs) == total and not val_items:
        return result("partial", "全部模型执行成功，但没有独立校验结果（A12 未产出），不能判定为通过")

    if len(ok_runs) == total:
        return result("partial", "全部模型执行成功，独立校验未全部通过")

    if ok_runs:
        return result("partial", f"{len(ok_runs)} / {total} 个模型执行成功")

    return result("failed", "任务未成功完成，失败原因见执行日志")


__all__ = [
    "OUTCOME_LABELS",
    "derive_final_output",
    "derive_outcome",
    "derive_run_summary",
]
