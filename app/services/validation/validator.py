"""A12 独立结果校验：统一入口。

调用位置：runner 在 A11 自动纠错结束（成功或停止）之后、写最终任务状态之前，
对**每个模型各自最后一次真实执行**调用一次 `validate_run()`。

与 A10 的分工（务必分清）：
- A10 是“让模型看日志判完成度”，服务于 A11 是否需要再改代码；
- A12 不看模型意见，用确定性规则检查：题目要求拆解 → 变量 → 指标 → 独立重算 → 内部一致性 → 数据一致性。
  即使 A10 说 completed、exit_code=0，A12 也可能判 failed。

本模块**不调用任何大模型、不修改代码、不重新执行代码、不触发新的纠错循环**。
"""

from __future__ import annotations

import logging
import time
import traceback

from app.services import task_contract
from app.services.validation import calculations, contract as contract_mod
from app.services.validation import datacheck, dataset as dataset_mod, metrics as metrics_mod
from app.services.validation import requirements as req_mod
from app.services.validation import variables as var_mod
from app.services.validation.models import (
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PASSED,
    STATUS_UNVERIFIABLE,
    Check,
    ValidationReport,
)
from app.utils.time import now_iso

logger = logging.getLogger(__name__)

VALIDATION_VERSION = "v2"


def tolerances_from_settings() -> calculations.rules.Tolerances:
    """把配置里的容差读成 Tolerances（配置写错时回退默认值，绝不因此中断校验）。"""
    from app.config import settings

    default = calculations.rules.DEFAULT_TOL

    def _f(name: str, fallback: float) -> float:
        try:
            value = float(getattr(settings, name))
            return value if value > 0 else fallback
        except Exception:  # pragma: no cover
            return fallback

    return calculations.rules.Tolerances(
        coef_rel=_f("validation_coef_rel_tol", default.coef_rel),
        coef_abs=_f("validation_coef_abs_tol", default.coef_abs),
        stat_rel=_f("validation_stat_rel_tol", default.stat_rel),
        p_abs=_f("validation_p_abs_tol", default.p_abs),
        fit_abs=_f("validation_fit_abs_tol", default.fit_abs),
        desc_rel=_f("validation_desc_rel_tol", default.desc_rel),
        risk_rel=_f("validation_risk_rel_tol", default.risk_rel),
    )


def final_attempt(attempts: list) -> tuple[dict | None, int]:
    """取最后一次**真正执行过**的尝试（不取“只是生成、没跑”的记录）。

    若 runner 因“成功基线保护”标记了 `selected_for_final`，优先校验那一次真实成功结果；
    失败的最新尝试仍保留在 attempts 里，不会被删除或篡改。
    """
    for idx in range(len(attempts or []) - 1, -1, -1):
        att = attempts[idx] or {}
        if att.get("selected_for_final") and str(att.get("code") or "").strip():
            return att, int(att.get("index") or idx + 1)
    # 若最后一次执行失败、但前面有真实成功，优先校验最后一次成功结果。
    # 这对应 runner 的“成功基线保护”；即使 selected_for_final 在记录同步中丢失，
    # 也不能拿一次失败的空结果去否定已经算出来的真实结果。
    for idx in range(len(attempts or []) - 1, -1, -1):
        att = attempts[idx] or {}
        if str(att.get("status")) == "success" and str(att.get("code") or "").strip():
            return att, int(att.get("index") or idx + 1)
    for idx in range(len(attempts or []) - 1, -1, -1):
        att = attempts[idx] or {}
        if att.get("executed_at") and str(att.get("code") or "").strip():
            return att, int(att.get("index") or idx + 1)
    return (attempts[-1] if attempts else None), len(attempts or [])


def validate_run(
    *,
    attempts: list,
    question_text: str = "",
    question_doc: str = "",
    data_entries: list[dict] | None = None,
    model_id: str = "",
    model_name: str = "",
    tol=None,
    rule_checks: list[dict] | None = None,
) -> ValidationReport:
    """对一个模型的执行记录做独立校验，返回结构化报告（永不抛异常）。"""
    started = time.time()
    tol = tol or tolerances_from_settings()
    report = ValidationReport(
        model_id=model_id,
        model_name=model_name or model_id,
        version=VALIDATION_VERSION,
        checked_at=now_iso(),
        question_sources="文本 + 文件" if question_text and question_doc else
                         ("题目文件" if question_doc else ("文本" if question_text else "无题目")),
        data_files=[str(e.get("name") or "") for e in (data_entries or [])],
    )

    attempt, index = final_attempt(attempts or [])
    report.attempt_index = index
    if attempt is None:
        report.summary = "无法校验：该模型没有任何执行记录"
        report.finalize(blocked_reason="没有执行记录，无法校验")
        report.duration_ms = int((time.time() - started) * 1000)
        return report

    code = str(attempt.get("code") or "")
    stdout = str(attempt.get("stdout") or "")
    report.exec_status = str(attempt.get("status") or "")
    report.exit_code = attempt.get("exit_code")
    correction = attempt.get("correction") or {}
    report.correction_status = str(correction.get("status") or "")
    report.retry_count = int(correction.get("retry_count") or 0)
    report.max_retries = int(correction.get("max_retries") or 0)
    decision = attempt.get("decision") or {}
    if isinstance(decision, dict):
        report.decision = str(decision.get("decision") or "")
        report.decision_ok = bool(decision.get("ok"))

    if not code.strip():
        report.summary = "无法校验：最终一次尝试没有可执行代码"
        report.finalize(blocked_reason="没有最终代码，无法校验")
        report.duration_ms = int((time.time() - started) * 1000)
        return report

    # 基础设施错误：可以记录，但绝不假装做过正常计算校验
    blocked = ""
    if report.exec_status in {"infra_error", "disabled"}:
        blocked = f"最终执行是执行环境故障（{attempt.get('error_type') or report.exec_status}），无法校验计算结果"
    elif not attempt.get("executed_at"):
        blocked = "最终代码没有真正执行过，没有可校验的执行结果"

    # ---- 解析题目 ----
    try:
        reqs = req_mod.analyze(question_text, question_doc)
    except Exception as exc:  # pragma: no cover - 解析器自身异常
        logger.exception("A12 题目解析失败 %s", model_id)
        reqs = req_mod.RequirementSet()
        reqs.notes.append(f"题目解析异常：{exc}")

    # ---- 装载数据 ----
    try:
        bundle = dataset_mod.load_bundle(data_entries or [])
    except Exception as exc:  # pragma: no cover
        logger.exception("A12 数据装载失败 %s", model_id)
        bundle = dataset_mod.DatasetBundle()
        bundle.errors.append(f"数据装载异常：{exc}")

    # ---- 解析指标 ----
    try:
        result_json_text = _result_json_text(stdout)
        metrics_bundle = metrics_mod.extract_metrics(stdout, result_json_text)
    except Exception as exc:  # pragma: no cover
        logger.exception("A12 指标解析失败 %s", model_id)
        metrics_bundle = metrics_mod.MetricsBundle(result_json_error=f"指标解析异常：{exc}")

    # 任务契约：把题面明确写出的样本、期间、代码、单位、诊断抽成硬约束。
    # 解析失败时不阻断其他检查，只是没有契约项。
    try:
        contract_obj = task_contract.extract(question_text, question_doc)
    except Exception as exc:  # pragma: no cover
        logger.exception("A12 任务契约解析失败 %s", model_id)
        contract_obj = task_contract.TaskContract(notes=[f"任务契约解析异常：{exc}"])

    # ---- 分块检查（每块单独兜底，一个块炸了不影响其它块）----
    sections = (
        ("任务要求检查", lambda: datacheck.check_requirements(reqs, bundle, code, metrics_bundle)),
        ("变量检查", lambda: var_mod.check_variables(reqs, bundle, code, list(attempt.get("exec_files") or []))),
        ("指标检查", lambda: metrics_mod.check_metrics(reqs, metrics_bundle, stdout=stdout)),
        (
            "独立计算与一致性",
            lambda: calculations.check_calculations(
                reqs, bundle, metrics_bundle, code, tol=tol or calculations.rules.DEFAULT_TOL
            )
            + calculations.check_consistency(
                metrics_bundle, reqs, tol or calculations.rules.DEFAULT_TOL
            ),
        ),
        (
            "数据一致性",
            lambda: datacheck.check_data(
                reqs, bundle, code, metrics_bundle,
                exec_status=report.exec_status,
                exec_files=list(attempt.get("exec_files") or []),
                exit_code=report.exit_code,
            ),
        ),
        (
            "任务契约",
            lambda: contract_mod.check_contract(contract_obj, code, metrics_bundle),
        ),
    )
    for title, fn in sections:
        try:
            for check in fn():
                report.add(check)
        except Exception as exc:  # pragma: no cover - 防御：单块失败降级为“无法验证”
            logger.exception("A12 %s 失败 %s", title, model_id)
            report.add(
                Check(
                    category="requirement",
                    name=f"{title}：内部异常",
                    status=STATUS_UNVERIFIABLE,
                    expected=f"{title}正常完成",
                    actual=f"{exc}",
                    evidence=traceback.format_exc(limit=2)[:400],
                    message="校验器自身异常，按无法验证处理（不冒充通过）",
                    fatal=False,
                )
            )

    # ---- 规则 V2.0：把 7.5/8.3/9.2 的确定性核对并入 A12 报告（在判定前加入，参与最终状态）----
    if rule_checks:
        for item in rule_checks:
            status = str(item.get("status") or "")
            if status not in {STATUS_PASSED, STATUS_FAILED, STATUS_PARTIAL, STATUS_UNVERIFIABLE}:
                status = STATUS_UNVERIFIABLE
            report.add(
                Check(
                    category="requirement",
                    name=f"规则核对：{item.get('name') or item.get('id') or '未命名'}",
                    status=status,
                    expected=str(item.get("expected") or ""),
                    actual=str(item.get("actual") or ""),
                    evidence=f"规则 {item.get('rule') or ''}".strip(),
                    message=str(item.get("message") or ""),
                    # 只有 hard 级失败才影响整体校验结论；soft 项给提示
                    fatal=(status == STATUS_FAILED and str(item.get("severity") or "") == "hard"),
                )
            )

    report.finalize(blocked_reason=blocked, no_requirements=not reqs.metrics)
    report.summary = _summary(report, reqs, blocked)
    report.duration_ms = int((time.time() - started) * 1000)
    logger.info(
        "A12 校验完成 experiment_model=%s attempt=%s status=%s checks=%s（P%s/F%s/Pa%s/U%s）",
        model_id, index, report.validation_status, len(report.checks),
        report.counts["passed_count"], report.counts["failed_count"],
        report.counts["partial_count"], report.counts["unverifiable_count"],
    )
    return report


def _result_json_text(stdout: str) -> str:
    """取最后一条 RESULT_JSON 行，供 A12 指标检查使用。

    不能用 A10 的 extract_result_json：那是给决策提示词看的，会截到 4000 字符；
    30 题实测中 Q002 的 RESULT_JSON 超过 4000 字符，被截断后 JSON 解析失败，
    A12 于是把所有指标都判成“没有真实计算结果”。A12 需要完整原文。
    """
    lines = [ln.strip() for ln in (stdout or "").replace("\r\n", "\n").splitlines()]
    for line in reversed(lines):
        if line.startswith("RESULT_JSON:"):
            return line[len("RESULT_JSON:"):].strip()
    return ""


def _summary(report: ValidationReport, reqs, blocked: str) -> str:
    counts = report.counts
    if blocked:
        return f"无法校验：{blocked}"
    if report.validation_status == STATUS_PASSED:
        return (
            f"独立校验通过：{counts['passed_count']} 项检查全部通过"
            f"（题目识别为{reqs.family_labels}；指标已核对，可重算项已用原始数据独立重算一致）"
        )
    if report.validation_status == STATUS_FAILED:
        # P3（验收修复）：必须先区分"程序没跑通"和"跑通了但结果不对"，
        # 否则用户会把执行失败误读成计算结果被判错。
        if report.exec_status and report.exec_status != "success":
            return (
                f"程序执行未成功（exec_status={report.exec_status}"
                f"，exit_code={report.exit_code}），因此校验结论为不通过——"
                "这属于『程序没有跑通』，不是『计算结果被算错』"
                f"；可核对的检查里 {counts['passed_count']} 项通过、{counts['failed_count']} 项失败"
            )
        fails = [c.name for c in report.checks if c.status == STATUS_FAILED][:4]
        head = "；".join(fails) or "存在关键错误"
        return (
            f"独立校验未通过：{counts['failed_count']} 项失败（{head}）"
            f"，另有 {counts['partial_count']} 项部分通过、{counts['unverifiable_count']} 项无法验证"
        )
    if report.validation_status == STATUS_PARTIAL:
        return (
            f"独立校验部分通过：{counts['passed_count']} 项通过，"
            f"{counts['partial_count']} 项部分通过，{counts['unverifiable_count']} 项无法验证"
            "（存在未完全满足或缺少证据的要求）"
        )
    return "无法校验：缺少题目、数据或执行结果"


def validate_many(
    runs: list[dict],
    *,
    question_text: str = "",
    question_doc: str = "",
    data_entries: list[dict] | None = None,
) -> dict[str, dict]:
    """多模型逐个独立校验：runs = [{"model_id","model_name","attempts"}]。

    各模型只拿自己的 attempts 与数据，绝不复用别的模型的代码/日志/结果。
    """
    out: dict[str, dict] = {}
    for run in runs or []:
        model_id = str(run.get("model_id") or "")
        report = validate_run(
            attempts=run.get("attempts") or [],
            question_text=question_text,
            question_doc=question_doc,
            data_entries=data_entries,
            model_id=model_id,
            model_name=str(run.get("model_name") or ""),
        )
        out[model_id] = report.as_dict()
    return out
