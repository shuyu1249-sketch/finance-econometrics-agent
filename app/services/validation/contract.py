"""A12 任务契约硬校验。

与 `requirements.py` 的区别：
- requirements 关心“题目问了哪些指标/方法”，回答“有没有算”；
- 本模块关心“算的是不是题目指定的那一套样本/期间/单位/诊断”，回答“算对对象没有”。

只对题面能确定的事实做硬判断；题面没写的信息不补、不猜。拿不到证据时给
partial（提示）而不是 failed，只有“实际输出与题面明确约束冲突”才 fatal。
"""

from __future__ import annotations

import math
import re
from typing import Any

from app.services import task_contract
from app.services.validation import metrics as metrics_mod
from app.services.validation.models import (
    CAT_CALCULATION,
    CAT_REQUIREMENT,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PASSED,
    Check,
)

SAMPLE_KEYS = ("sample_size", "nobs", "n_obs", "n")
N_STOCK_KEYS = ("n_stocks", "n_stock", "n_assets", "n_etf", "stock_count", "num_stocks")
START_KEYS = ("sample_start", "start_date", "sample_period_start", "period_start")
END_KEYS = ("sample_end", "end_date", "sample_period_end", "period_end")
PRE_TREND_KEYS = (
    "pre_trend_joint_stat", "pretrend_joint_stat", "pre_trend_p", "pretrend_p",
    "pre_trend_joint_p", "pretrend_joint_p",
    "event_study_coefs", "event_study_coef", "event_study", "parallel_trend",
)
MAX_ROOT_KEYS = ("max_root", "max_abs_root", "max_root_modulus", "max_root_mod", "max_eigen", "max_ar_root")
STABLE_KEYS = ("stable", "is_stable", "var_stable")
FIRST_STAGE_F_KEYS = ("first_stage_f", "first_stage_f_stat", "weak_iv_f", "partial_f")
FIRST_STAGE_COEF_KEYS = ("first_stage_coef", "first_stage_beta", "iv_coef", "first_stage_coefficient")
SMD_MAX_KEYS = ("smd_max_after", "smd_max_post", "max_smd_after", "balance_smd_max")
RMSPE_PRE_KEYS = ("rmspe_pre", "pre_rmspe", "rmspe_before")
RMSPE_POST_KEYS = ("rmspe_post", "post_rmspe", "rmspe_after")
RMSPE_RATIO_KEYS = ("rmspe_ratio", "rmspe_post_pre_ratio")
WEIGHT_SUM_KEYS = ("weight_sum", "weights_sum", "sum_weights")
SIGMA_KEYS = ("sigma", "tobit_sigma", "σ", "scale")
LOGLIK_KEYS = ("loglik", "log_likelihood", "tobit_logl", "tobit_log_lik", "llf", "logl", "对数似然")
LR_KEYS = ("lr_stat", "tobit_lr_stat", "lr", "lr_test", "似然比")
SPEARMAN_KEYS = (
    "spearman_size", "size_monotonicity_rho", "spearman_bm", "value_monotonicity_rho",
    "spearman", "monotonicity",
)
ADF_P_KEYS = ("adf_p", "adf_p_ret", "adf_p_dy", "adf_pvalue", "p_adf")
RMSE_KEYS = ("rmse", "rmse_test", "oos_rmse", "rmse_log", "rmse_price", "rmse_level")
AUC_KEYS = ("auc", "test_auc", "auc_mean")
MONTHS_KEYS = ("n_months", "n_months_cs", "months", "n_cross_sections", "n_periods")
MIN_STOCKS_KEYS = ("min_stocks", "min_stocks_per_month", "min_cross_section", "min_n_stocks")

CODE_ALIASES = {
    "000300": ("沪深300", "沪深 300"),
    "600519": ("贵州茅台",),
    "399976": ("国证新能源汽车", "新能源汽车指数"),
    "510300": ("沪深300ETF", "沪深 300ETF"),
}



def _check(
    name: str,
    status: str,
    *,
    expected: str = "",
    actual: str = "",
    evidence: str = "",
    message: str = "",
    category: str = CAT_REQUIREMENT,
    fatal: bool = True,
) -> Check:
    return Check(
        category=category,
        name=name,
        status=status,
        expected=expected,
        actual=actual,
        evidence=evidence,
        message=message,
        fatal=fatal,
    )


def _raw_items(bundle: metrics_mod.MetricsBundle) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, mv in (bundle.metrics or {}).items():
        out[str(key).lower()] = mv.value if mv.value is not None else mv.text
    for key, mv in (bundle.by_canonical or {}).items():
        out.setdefault(str(key).lower(), mv.value if mv.value is not None else mv.text)
    return out


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        out = float(str(value).replace(",", "").rstrip("%"))
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _value(bundle: metrics_mod.MetricsBundle, aliases: tuple[str, ...]) -> float | None:
    items = _raw_items(bundle)
    for alias in aliases:
        low = alias.lower()
        if low in items:
            value = _to_float(items[low])
            if value is not None:
                return value
        for key, raw in items.items():
            if key == low or key.endswith("_" + low) or key.endswith("." + low) or (
                len(low) >= 3 and (key.startswith(low + "_") or key.startswith(low + "."))
            ):
                value = _to_float(raw)
                if value is not None:
                    return value
    return None


def _has_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        return bool(text) and text not in {"none", "null", "nan", "{}", "[]"}
    if isinstance(value, (list, dict, tuple, set)):
        return bool(value)
    return True


def _payload_get(payload: Any, aliases: tuple[str, ...]) -> Any:
    """在 RESULT_JSON 里递归找键，返回第一个非空值（含嵌套 metrics/results）。"""
    if not isinstance(payload, dict):
        return None
    stack = [payload]
    while stack:
        obj = stack.pop()
        if not isinstance(obj, dict):
            continue
        for key, value in obj.items():
            low = str(key).lower()
            if any(low == a.lower() or low.endswith("_" + a.lower()) for a in aliases) and _has_value(value):
                return value
            if isinstance(value, dict):
                stack.append(value)
    return None


def _metric_or_payload(
    bundle: metrics_mod.MetricsBundle, aliases: tuple[str, ...]
) -> tuple[float | None, bool]:
    value = _value(bundle, aliases)
    if value is not None:
        return value, True
    raw = _payload_get(bundle.result_json, aliases)
    if raw is not None:
        value = _to_float(raw)
        if value is not None:
            return value, True
    return None, False


def _period_tokens(period: task_contract.Period) -> set[str]:
    tokens = {str(period.start_year), str(period.end_year)}
    if period.start_month:
        tokens.add(f"{period.start_year}-{period.start_month:02d}")
        tokens.add(f"{period.start_year}/{period.start_month:02d}")
    if period.end_month:
        tokens.add(f"{period.end_year}-{period.end_month:02d}")
        tokens.add(f"{period.end_year}/{period.end_month:02d}")
    return tokens


def check_contract(
    contract: task_contract.TaskContract,
    code: str,
    bundle: metrics_mod.MetricsBundle,
) -> list[Check]:
    """按任务契约核对最终代码与输出；没有可抽约束时返回空列表。"""
    if contract.empty:
        return []
    code_text = code or ""
    out: list[Check] = []

    # 1) 排除代码：题面明确说“不得与 510300 混淆”，代码还出现就是硬错误
    if contract.excluded_codes:
        hit = [c for c in contract.excluded_codes if c in code_text]
        out.append(
            _check(
                "任务契约：排除代码",
                STATUS_FAILED if hit else STATUS_PASSED,
                expected=f"不得使用 {'、'.join(contract.excluded_codes)}",
                actual=f"出现 {'、'.join(hit)}" if hit else "未出现",
                evidence="题面排除项",
                message="代码使用了题目明确排除的代码/标的" if hit else "",
            )
        )

    # 2) 股票池：题面给了代码，代码必须出现并筛选
    if contract.stock_codes:
        missing = [
            c for c in contract.stock_codes
            if c not in code_text and not any(alias in code_text for alias in CODE_ALIASES.get(c, ()))
        ]
        out.append(
            _check(
                "任务契约：股票/标的代码",
                STATUS_FAILED if missing else STATUS_PASSED,
                expected=f"代码中显式使用 {'、'.join(contract.stock_codes)}",
                actual=f"缺少 {'、'.join(missing)}" if missing else "全部出现",
                evidence="题面股票代码",
                message="代码没有按题目指定代码筛选，样本对象不是题目要求" if missing else "",
            )
        )
        n_value, n_ok = _metric_or_payload(bundle, N_STOCK_KEYS)
        if n_ok and n_value is not None and len(contract.stock_codes) > 1:
            if abs(n_value - len(contract.stock_codes)) > 0.5:
                out.append(
                    _check(
                        "任务契约：标的数量",
                        STATUS_FAILED,
                        expected=f"{len(contract.stock_codes)} 只",
                        actual=f"n_stocks={n_value:g}",
                        evidence="RESULT_JSON",
                        message="输出的标的数量与题面给定代码数量不一致",
                        category=CAT_CALCULATION,
                    )
                )

    # 3) 样本期：题面给了年月，代码里必须出现对应年份/年月
    if contract.periods:
        missing_periods: list[str] = []
        for period in contract.periods:
            tokens = _period_tokens(period)
            # 只要代码里出现起始年和结束年，就认为做了时间过滤；精确月份再要求一次
            if not any(str(period.start_year) in code_text for _ in [0]) or not any(
                str(period.end_year) in code_text for _ in [0]
            ):
                missing_periods.append(period.text())
                continue
            if period.start_month and not any(
                t in code_text for t in (f"{period.start_year}-{period.start_month:02d}",
                                         f"{period.start_year}/{period.start_month:02d}",
                                         f"{period.start_year}年{period.start_month}月")
            ):
                missing_periods.append(period.text())
        out.append(
            _check(
                "任务契约：样本期",
                STATUS_FAILED if missing_periods else STATUS_PASSED,
                expected="；".join(p.text() for p in contract.periods),
                actual=f"代码未体现 {'；'.join(missing_periods)}" if missing_periods else "代码包含起止年份/月份",
                evidence="题面样本期 + 代码日期过滤",
                message="代码没有按题面样本期过滤，可能用了全样本或另一段期间" if missing_periods else "",
            )
        )

    # 4) 样本量：题面给出数字时，输出的 sample_size 必须对得上
    if contract.sample_size:
        value, ok = _metric_or_payload(bundle, SAMPLE_KEYS)
        if ok and value is not None:
            tol = max(2.0, contract.sample_size * 0.01)
            bad = abs(value - contract.sample_size) > tol
            out.append(
                _check(
                    "任务契约：样本量",
                    STATUS_FAILED if bad else STATUS_PASSED,
                    expected=f"{contract.sample_size}",
                    actual=f"sample_size={value:g}",
                    evidence="RESULT_JSON",
                    message="实际样本量与题面给定样本量不一致" if bad else "",
                    category=CAT_CALCULATION,
                )
            )
        else:
            out.append(
                _check(
                    "任务契约：样本量",
                    STATUS_PARTIAL,
                    expected=f"输出 sample_size={contract.sample_size}",
                    actual="未解析到 sample_size",
                    evidence="RESULT_JSON",
                    message="题面给了样本量，但结果没有输出可核对的 sample_size",
                    category=CAT_CALCULATION,
                    fatal=False,
                )
            )

    # 5) 股票数量：题面给出“5 只/8 只”时核对 n_stocks
    if contract.n_stocks and not contract.stock_codes:
        value, ok = _metric_or_payload(bundle, N_STOCK_KEYS)
        if ok and value is not None:
            bad = abs(value - contract.n_stocks) > 0.5
            out.append(
                _check(
                    "任务契约：股票数量",
                    STATUS_FAILED if bad else STATUS_PASSED,
                    expected=f"{contract.n_stocks} 只",
                    actual=f"n_stocks={value:g}",
                    evidence="RESULT_JSON",
                    message="样本股票数与题面不一致" if bad else "",
                    category=CAT_CALCULATION,
                )
            )
        else:
            out.append(
                _check(
                    "任务契约：股票数量",
                    STATUS_PARTIAL,
                    expected=f"输出 n_stocks={contract.n_stocks}",
                    actual="未解析到 n_stocks",
                    evidence="RESULT_JSON",
                    message="题面给了股票数量，但结果没有输出可核对的 n_stocks",
                    category=CAT_CALCULATION,
                    fatal=False,
                )
            )

    # 6) 年化因子：题面写 √21 就不能用 √252
    if contract.annual_factor:
        factor = contract.annual_factor
        other = [n for n in (12, 21, 52, 252) if n != factor and re.search(rf"sqrt\s*\(\s*{n}\s*\)", code_text)]
        correct = bool(re.search(rf"sqrt\s*\(\s*{factor}\s*\)", code_text)) or bool(
            re.search(rf"√\s*{factor}", code_text)
        )
        if other:
            out.append(
                _check(
                    "任务契约：年化因子",
                    STATUS_FAILED,
                    expected=f"√{factor}",
                    actual=f"代码使用 √{'、√'.join(str(n) for n in other)}",
                    evidence="题面年化因子 + 代码",
                    message="年化因子与题面不一致，波动率/IVOL 会被整体放大或缩小",
                    category=CAT_CALCULATION,
                )
            )
        elif not correct:
            out.append(
                _check(
                    "任务契约：年化因子",
                    STATUS_PARTIAL,
                    expected=f"√{factor}",
                    actual="代码未直接出现该因子",
                    evidence="题面年化因子 + 代码",
                    message="未能从代码确认年化因子，需人工核对",
                    category=CAT_CALCULATION,
                    fatal=False,
                )
            )

    # 7) 引用其他题的样本
    if contract.requires_reference_sample:
        pooled = bool(re.search(r"pooled|全市场|全部股票|全样本|all[_ ]?stocks", code_text, re.IGNORECASE))
        sample_value, has_size = _metric_or_payload(bundle, SAMPLE_KEYS)
        has_start, _ = _metric_or_payload(bundle, START_KEYS)
        has_end, _ = _metric_or_payload(bundle, END_KEYS)
        identity_ok = bool(has_size and (has_start or has_end))
        # 单票/单指数题被引用时，样本量突然变成十万级，几乎可以确定换成了全市场 pooled；
        # 这不是“没证据”，而是与题面“相同样本”直接冲突。
        suspicious_scale = bool(
            not contract.stock_codes
            and has_size
            and sample_value is not None
            and sample_value > 10000
        )
        bad = pooled or not identity_ok or suspicious_scale
        out.append(
            _check(
                "任务契约：引用题样本",
                STATUS_FAILED if bad else STATUS_PASSED,
                expected="复用被引用题的股票池、月份区间和样本量，并输出 sample_size/sample_start/sample_end",
                actual=(
                    "代码使用 pooled/全市场样本" if pooled
                    else (f"sample_size={sample_value:g}，疑似全市场 pooled" if suspicious_scale and sample_value is not None
                          else ("已输出 sample_size 与起止期间" if identity_ok else "未输出完整样本身份"))
                ),
                evidence=f"引用 {'、'.join(contract.reference_questions)}",
                message=(
                    "题目要求沿用另一题样本，代码却改成全市场 pooled" if pooled
                    else ("引用题的样本量级与单票/单指数题不符，疑似全市场 pooled" if suspicious_scale
                          else ("" if identity_ok else "无法核对是否真正复用了被引用题样本：缺少 sample_start/sample_end"))
                ),
                fatal=False,  # 引用题样本属于“可核对性”提示：当前题文本未必带被引用题的完整样本信息
            )
        )

    # 8) 必做诊断
    out.extend(_required_checks(contract, code_text, bundle))
    return out


def _required_checks(
    contract: task_contract.TaskContract, code: str, bundle: metrics_mod.MetricsBundle
) -> list[Check]:
    out: list[Check] = []
    wanted = set(contract.required_checks or [])

    if "parallel" in wanted:
        value, ok = _metric_or_payload(bundle, PRE_TREND_KEYS)
        out.append(
            _check(
                "任务契约：平行趋势",
                STATUS_PASSED if ok else STATUS_FAILED,
                expected="输出事件研究系数与处理前联合检验",
                actual="已输出" if ok else "未输出有效 pre_trend/event_study 结果",
                evidence="RESULT_JSON",
                message="" if ok else "题目明确要求平行趋势检验，但结果里没有可核对的联合检验/事件研究系数",
                category=CAT_CALCULATION,
            )
        )

    if "var_stability" in wanted:
        root, root_ok = _metric_or_payload(bundle, MAX_ROOT_KEYS)
        stable, stable_ok = _metric_or_payload(bundle, STABLE_KEYS)
        if root_ok and root is not None:
            if root > 1.0 + 1e-6 and stable_ok and stable is not None and stable >= 0.5:
                out.append(
                    _check(
                        "任务契约：VAR 稳定性（特征根）",
                        STATUS_FAILED,
                        expected="特征根模最大值 ≤ 1 与 stable=True 一致",
                        actual=f"max_root={root:.6g}、stable=True",
                        evidence="RESULT_JSON",
                        message="自报稳定但特征根模大于 1，稳定性结论与数值矛盾",
                        category=CAT_CALCULATION,
                    )
                )
            elif root > 1.0 + 1e-6:
                out.append(
                    _check(
                        "任务契约：VAR 稳定性（特征根）",
                        STATUS_PARTIAL,
                        expected="特征根模最大值 ≤ 1",
                        actual=f"max_root={root:.6g}" + (f"、stable={stable:g}" if stable_ok and stable is not None else ""),
                        evidence="RESULT_JSON",
                        message="VAR 不稳定；若题目只要求 Granger 检验可保留，但 IRF/FEVD 不能解释，必须在结论中说明",
                        category=CAT_CALCULATION,
                        fatal=False,
                    )
                )
            else:
                out.append(
                    _check(
                        "任务契约：VAR 稳定性（特征根）",
                        STATUS_PASSED,
                        expected="特征根模最大值 ≤ 1",
                        actual=f"max_root={root:.6g}",
                        evidence="RESULT_JSON",
                        category=CAT_CALCULATION,
                    )
                )
        elif stable_ok and stable is not None:
            bad = stable < 0.5
            out.append(
                _check(
                    "任务契约：VAR 稳定性（stable）",
                    STATUS_PARTIAL if bad else STATUS_PASSED,
                    expected="stable=True",
                    actual=f"stable={stable:g}",
                    evidence="RESULT_JSON",
                    message="模型自报不稳定；IRF/FEVD 不能解释，需在结论中说明" if bad else "",
                    category=CAT_CALCULATION,
                    fatal=False,
                )
            )
        else:
            out.append(
                _check(
                    "任务契约：VAR 稳定性",
                    STATUS_FAILED,
                    expected="输出特征根模最大值或 stable",
                    actual="未输出稳定性诊断",
                    evidence="RESULT_JSON",
                    message="题目要求稳定性诊断，结果里没有特征根/stable",
                    category=CAT_CALCULATION,
                )
            )

    if "first_stage" in wanted:
        f_value, f_ok = _metric_or_payload(bundle, FIRST_STAGE_F_KEYS)
        coef, coef_ok = _metric_or_payload(bundle, FIRST_STAGE_COEF_KEYS)
        if not f_ok or f_value is None:
            out.append(
                _check(
                    "任务契约：IV 第一阶段",
                    STATUS_FAILED,
                    expected="输出工具变量系数与偏 F",
                    actual="未输出 first_stage_F/偏 F",
                    evidence="RESULT_JSON",
                    message="题目要求第一阶段与弱工具判断，但结果没有偏 F",
                    category=CAT_CALCULATION,
                )
            )
        else:
            bad = f_value < 10
            out.append(
                _check(
                    "任务契约：IV 第一阶段偏 F",
                    STATUS_FAILED if bad else STATUS_PASSED,
                    expected="偏 F ≥ 10（弱工具经验阈值）",
                    actual=f"first_stage_F={f_value:g}" + (f"，first_stage_coef={coef:g}" if coef_ok and coef is not None else ""),
                    evidence="RESULT_JSON",
                    message="偏 F 小于 10，存在弱工具问题，2SLS 结果不可靠" if bad else "",
                    category=CAT_CALCULATION,
                )
            )

    if "psm_balance" in wanted:
        smd, ok = _metric_or_payload(bundle, SMD_MAX_KEYS)
        if not ok or smd is None:
            out.append(
                _check(
                    "任务契约：PSM 平衡性",
                    STATUS_FAILED,
                    expected="输出匹配后 SMD 最大值",
                    actual="未输出 smd_max_after",
                    evidence="RESULT_JSON",
                    message="题目要求平衡性检验，结果没有匹配后 SMD",
                    category=CAT_CALCULATION,
                )
            )
        else:
            bad = abs(smd) > 0.1 + 1e-9
            out.append(
                _check(
                    "任务契约：PSM 平衡性",
                    STATUS_FAILED if bad else STATUS_PASSED,
                    expected="匹配后 |SMD| ≤ 0.1",
                    actual=f"smd_max_after={smd:.4g}",
                    evidence="RESULT_JSON",
                    message="匹配后仍有协变量 |SMD|>0.1，平衡性未达到" if bad else "",
                    category=CAT_CALCULATION,
                )
            )

    if "synthetic" in wanted:
        pre, pre_ok = _metric_or_payload(bundle, RMSPE_PRE_KEYS)
        post, post_ok = _metric_or_payload(bundle, RMSPE_POST_KEYS)
        ratio, ratio_ok = _metric_or_payload(bundle, RMSPE_RATIO_KEYS)
        weight, weight_ok = _metric_or_payload(bundle, WEIGHT_SUM_KEYS)
        problems: list[str] = []
        if not (pre_ok and post_ok):
            problems.append("缺少处理前/处理后 RMSPE")
        if weight_ok and weight is not None and abs(weight - 1.0) > 0.02:
            problems.append(f"权重和={weight:.4g}，偏离 1 超过 0.02")
        if pre_ok and pre is not None and pre <= 0:
            problems.append(f"处理前 RMSPE={pre:g} 非正")
        if ratio_ok and ratio is not None and (not math.isfinite(ratio) or ratio < 0):
            problems.append(f"RMSPE 比值={ratio:g} 非法")
        out.append(
            _check(
                "任务契约：合成控制拟合",
                STATUS_FAILED if problems else STATUS_PASSED,
                expected="输出处理前/后 RMSPE、权重和≈1",
                actual="；".join(problems) if problems else (
                    f"pre={pre:g}、post={post:g}" + (f"、ratio={ratio:g}" if ratio_ok and ratio is not None else "")
                ),
                evidence="RESULT_JSON",
                message="合成控制的拟合/权重约束未满足" if problems else "",
                category=CAT_CALCULATION,
            )
        )

    if "tobit" in wanted:
        sigma, sigma_ok = _metric_or_payload(bundle, SIGMA_KEYS)
        llf, llf_ok = _metric_or_payload(bundle, LOGLIK_KEYS)
        lr, lr_ok = _metric_or_payload(bundle, LR_KEYS)
        problems: list[str] = []
        if not sigma_ok or sigma is None or sigma <= 0:
            problems.append("σ 缺失或非正")
        if not llf_ok or llf is None:
            problems.append("对数似然缺失")
        if lr_ok and lr is not None and lr < 0:
            problems.append(f"LR={lr:g} 为负")
        out.append(
            _check(
                "任务契约：Tobit 合法性",
                STATUS_FAILED if problems else STATUS_PASSED,
                expected="σ>0、对数似然有限、LR≥0",
                actual="；".join(problems) if problems else "σ/对数似然/LR 合法",
                evidence="RESULT_JSON",
                message="Tobit 参数或似然比不合法，通常是删失似然/单位写错" if problems else "",
                category=CAT_CALCULATION,
            )
        )

    if "garch" in wanted:
        omega, omega_ok = _metric_or_payload(bundle, ("omega", "garch_omega", "ω"))
        alpha, alpha_ok = _metric_or_payload(bundle, ("garch_alpha", "alpha_garch", "alpha", "α"))
        beta, beta_ok = _metric_or_payload(bundle, ("garch_beta", "beta_garch", "beta", "β"))
        problems: list[str] = []
        if not omega_ok or omega is None or omega <= 0:
            problems.append("ω 缺失或非正")
        if not alpha_ok or alpha is None or alpha < 0:
            problems.append("α 缺失或为负")
        if not beta_ok or beta is None or beta < 0:
            problems.append("β 缺失或为负")
        if alpha_ok and beta_ok and alpha is not None and beta is not None and alpha + beta >= 1:
            problems.append(f"α+β={alpha + beta:.4f}≥1")
        out.append(
            _check(
                "任务契约：GARCH 参数约束",
                STATUS_FAILED if problems else STATUS_PASSED,
                expected="ω>0、α≥0、β≥0、α+β<1",
                actual="；".join(problems) if problems else "参数满足约束",
                evidence="RESULT_JSON",
                message="GARCH 参数不满足非负/平稳约束" if problems else "",
                category=CAT_CALCULATION,
            )
        )

    if "monotonic" in wanted:
        values = []
        for key in SPEARMAN_KEYS:
            v, ok = _metric_or_payload(bundle, (key,))
            if ok and v is not None:
                values.append((key, v))
        bad = [(k, v) for k, v in values if abs(v) < 0.9]
        out.append(
            _check(
                "任务契约：分组单调性",
                STATUS_FAILED if not values else (STATUS_PARTIAL if bad else STATUS_PASSED),
                expected="Spearman 秩相关绝对值 ≥ 0.9",
                actual="；".join(f"{k}={v:.3f}" for k, v in values) if values else "未输出 Spearman",
                evidence="RESULT_JSON",
                message=(
                    "题目要求单调性检验，结果没有 Spearman"
                    if not values
                    else ("组合收益沿分位数单调性弱（|ρ|<0.9），需在结论中解释，不能直接宣称规模/价值效应成立" if bad else "")
                ),
                category=CAT_CALCULATION,
                fatal=not values,
            )
        )

    if "adf" in wanted:
        p, ok = _metric_or_payload(bundle, ADF_P_KEYS)
        out.append(
            _check(
                "任务契约：ADF 输出",
                STATUS_PASSED if ok else STATUS_FAILED,
                expected="输出 ADF 统计量/p 值/滞后阶数",
                actual=f"adf_p={p:g}" if ok and p is not None else "未输出 adf_p",
                evidence="RESULT_JSON",
                message="" if ok else "题目要求 ADF，结果没有可核对的 p 值",
                category=CAT_CALCULATION,
            )
        )

    if "forecast" in wanted:
        rmse, ok = _metric_or_payload(bundle, RMSE_KEYS)
        out.append(
            _check(
                "任务契约：样本外预测误差",
                STATUS_PASSED if ok else STATUS_FAILED,
                expected="输出 RMSE/MAE/MAPE",
                actual=f"rmse={rmse:g}" if ok and rmse is not None else "未输出 RMSE",
                evidence="RESULT_JSON",
                message="" if ok else "题目要求样本外评价，结果没有预测误差",
                category=CAT_CALCULATION,
            )
        )

    if "classification" in wanted:
        auc, ok = _metric_or_payload(bundle, AUC_KEYS)
        out.append(
            _check(
                "任务契约：分类 AUC",
                STATUS_PASSED if ok else STATUS_FAILED,
                expected="输出测试集 AUC 与混淆矩阵",
                actual=f"auc={auc:g}" if ok and auc is not None else "未输出 AUC",
                evidence="RESULT_JSON",
                message="" if ok else "题目要求样本外分类评价，结果没有 AUC",
                category=CAT_CALCULATION,
            )
        )

    if "fama_macbeth" in wanted:
        months, m_ok = _metric_or_payload(bundle, MONTHS_KEYS)
        min_stocks, s_ok = _metric_or_payload(bundle, MIN_STOCKS_KEYS)
        out.append(
            _check(
                "任务契约：Fama–MacBeth 样本",
                STATUS_PASSED if (m_ok and s_ok) else STATUS_FAILED,
                expected="输出两阶段月份数与最少横截面股票数",
                actual=(
                    f"n_months={months:g}、min_stocks={min_stocks:g}"
                    if m_ok and s_ok and months is not None and min_stocks is not None
                    else "缺少 n_months 或 min_stocks"
                ),
                evidence="RESULT_JSON",
                message="" if (m_ok and s_ok) else "Fama–MacBeth 必须报告两阶段样本规模",
                category=CAT_CALCULATION,
            )
        )
    return out
