"""A12 独立计算与内部一致性检查（A12 的核心，区别于“看日志像不像对”）。

两件事：
1. **独立重算**：用原始数据自己算一遍 CAPM/描述统计（numpy + scipy，不复用模型代码、不看模型输出），
   再和模型上报值按指标类型容差比较；
2. **内部一致性**：用数学关系核对指标之间是否自洽（t = 系数/标准误、p 与 t 和自由度、
   单因子回归的 R² 与 t 的关系、样本量与实际观测数）。

纪律：
- 只是“能重算的”才重算；不能唯一确定口径的（年化频率未知、多因子权重未知）标记 unverifiable，绝不编造；
- 存在合理方法差异（HAC 标准误、不同缺失值处理）时判 partial 并写明原因，不武断判错。
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from scipy import stats

from app.services.validation import rules
from app.services.validation.dataset import DatasetBundle
from app.services.validation.metrics import MetricsBundle, aggregate_canonical_keys, metrics_for_consistency
from app.services.validation.models import (
    CAT_CALCULATION,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PASSED,
    STATUS_UNVERIFIABLE,
    Check,
)
from app.services.validation.requirements import RequirementSet
from app.services.validation.variables import EQUIV_GROUPS

# 因变量候选（个股/基金/组合收益）——前面的更具体，先精确后包含匹配
Y_HINTS = (
    "stock_ret", "stock_return", "r_stock", "r_ret", "fund_ret", "fund_return",
    "portfolio_ret", "strategy_ret",
    "ret", "returns", "ri_rf", "ri", "y", "pct_chg", "nav_return",
)
# 自变量候选（市场收益/市场超额收益）
X_HINTS = (
    "mkt_excess", "mkt_rf", "rm_rf", "market_excess", "mkt_excess_ret",
    "mkt_return", "market_return", "mkt_ret", "r_mkt", "r_market", "excess_mkt", "rm", "x",
    "mkt", "market",
)


def _rounding_rel(value: float) -> float:
    """上报数值的十进制舍入带来的相对不确定度（如 0.0012 → 0.5e-4/0.0012 ≈ 4.2%）。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v == 0 or not math.isfinite(v):
        return 0.0
    text = repr(v)
    if "e" in text or "E" in text or "." not in text:
        return 0.0
    decimals = len(text.split(".")[1])
    if decimals <= 0:
        return 0.0
    return (0.5 * 10 ** (-decimals)) / abs(v)


def _numeric(bundle: DatasetBundle, name: str) -> pd.Series | None:
    series = bundle.series(name)
    if series is None:
        return None
    if not pd.api.types.is_numeric_dtype(series):
        series = pd.to_numeric(series, errors="coerce")
    return series.astype(float)


def _pick(bundle: DatasetBundle, hints: tuple[str, ...], *, exclude: tuple[str, ...] = ()) -> tuple[str, pd.Series] | None:
    """按候选名找列：先精确/等价匹配，再按名字包含关系兜底。"""
    names = bundle.column_names
    lowered = {n: n.lower().replace(" ", "_").replace("-", "_") for n in names}
    excluded = {e.lower() for e in exclude}

    for hint in hints:
        for name, low in lowered.items():
            if low == hint and name.lower() not in excluded:
                series = _numeric(bundle, name)
                if series is not None and series.notna().sum() >= 3:
                    return name, series
    for group in EQUIV_GROUPS:
        if not any(h in group for h in hints):
            continue
        for name, low in lowered.items():
            if low in {g.lower() for g in group} and name.lower() not in excluded:
                series = _numeric(bundle, name)
                if series is not None and series.notna().sum() >= 3:
                    return name, series
    for hint in hints:
        for name, low in lowered.items():
            if hint in low and name.lower() not in excluded:
                series = _numeric(bundle, name)
                if series is not None and series.notna().sum() >= 3:
                    return name, series
    return None


def identify_capm_columns(bundle: DatasetBundle) -> tuple[tuple[str, str] | None, str]:
    """找出 CAPM 回归可用的 (y, x)。找不到时返回 (None, 原因)。"""
    x = _pick(bundle, X_HINTS)
    if x is None:
        return None, f"数据里找不到市场收益/市场超额收益列（候选：{'、'.join(X_HINTS[:5])}…）"
    y = _pick(bundle, Y_HINTS, exclude=(x[0],))
    if y is None:
        return None, f"数据里找不到个股/基金收益列（候选：{'、'.join(Y_HINTS[:5])}…）"
    if y[0] == x[0]:
        return None, "因变量与自变量是同一列，无法回归"
    return (y[0], x[0]), ""


def _ols_capm(y: pd.Series, x: pd.Series) -> tuple[dict | None, int]:
    """普通最小二乘（含截距）+ 常规标准误；返回 ({指标}, 有效样本数)。"""
    df = pd.DataFrame({"y": y, "x": x}).dropna()
    n = int(len(df))
    if n < 3:
        return None, n
    if float(df["x"].std(ddof=1)) == 0:
        return None, n

    xv = df["x"].to_numpy(dtype=float)
    yv = df["y"].to_numpy(dtype=float)
    xbar, ybar = xv.mean(), yv.mean()
    sxx = float(((xv - xbar) ** 2).sum())
    sxy = float(((xv - xbar) * (yv - ybar)).sum())
    beta = sxy / sxx if sxx else float("nan")
    alpha = ybar - beta * xbar
    resid = yv - (alpha + beta * xv)
    dfree = n - 2
    sse = float((resid ** 2).sum())
    sigma2 = sse / dfree if dfree > 0 else float("nan")
    se_beta = math.sqrt(sigma2 / sxx) if sxx and sigma2 >= 0 else float("nan")
    se_alpha = math.sqrt(sigma2 * (1.0 / n + xbar ** 2 / sxx)) if sxx and sigma2 >= 0 else float("nan")
    t_beta = beta / se_beta if se_beta and se_beta > 0 else float("nan")
    t_alpha = alpha / se_alpha if se_alpha and se_alpha > 0 else float("nan")
    p_beta = 2 * stats.t.sf(abs(t_beta), dfree) if math.isfinite(t_beta) else float("nan")
    p_alpha = 2 * stats.t.sf(abs(t_alpha), dfree) if math.isfinite(t_alpha) else float("nan")
    sst = float(((yv - ybar) ** 2).sum())
    r2 = 1 - sse / sst if sst else float("nan")
    adj = 1 - (1 - r2) * (n - 1) / dfree if dfree > 0 and math.isfinite(r2) else float("nan")
    f_stat = (r2 / (1 - r2) * dfree) if math.isfinite(r2) and r2 < 1 else float("nan")

    return (
        {
            "alpha": float(alpha),
            "beta": float(beta),
            "se_alpha": float(se_alpha),
            "se_beta": float(se_beta),
            "t_alpha": float(t_alpha),
            "t_beta": float(t_beta),
            "p_alpha": float(p_alpha),
            "p_beta": float(p_beta),
            "r2": float(r2),
            "adj_r2": float(adj),
            "f_stat": float(f_stat),
            "sample_size": float(n),
        },
        n,
    )


def compute_capm(bundle: DatasetBundle) -> tuple[dict | None, str]:
    """独立估计 CAPM（原始收益口径），返回 {指标: 值} 或 (None, 原因)。"""
    cols, why = identify_capm_columns(bundle)
    if cols is None:
        return None, why
    y_name, x_name = cols
    computed, n = _ols_capm(_numeric(bundle, y_name), _numeric(bundle, x_name))
    if computed is None:
        return None, f"有效样本 {n} 个或自变量无变异，无法回归"
    return computed, f"用 {y_name} 对 {x_name} 做普通最小二乘（含截距），有效样本 {n} 个"


def compute_capm_variants(bundle: DatasetBundle) -> tuple[list[dict], str]:
    """CAPM 的**两种合法口径**都算一遍。

    CAPM 既可以用原始收益回归，也可以用超额收益（减无风险利率）回归：
    两者 beta 相同，alpha 相差 rf×(beta-1)，都是教科书允许的做法。
    只按一种口径比较，会把另一种正确做法误判成“算错”，所以两种都算，
    只要任一一致就认为通过，并在证据里写明按哪种口径对上的。
    """
    cols, why = identify_capm_columns(bundle)
    if cols is None:
        return [], why
    y_name, x_name = cols
    y = _numeric(bundle, y_name)
    x = _numeric(bundle, x_name)
    if y is None or x is None:
        return [], "因变量/自变量列不是数值"

    variants: list[dict] = []
    raw, n_raw = _ols_capm(y, x)
    if raw is not None:
        variants.append(
            {
                "label": "原始收益口径",
                "metrics": raw,
                "note": f"用 {y_name} 对 {x_name} 回归，有效样本 {n_raw} 个",
            }
        )

    _, rf_info = bundle.find("rf")
    if rf_info is not None:
        rf = _numeric(bundle, rf_info.name)
        if rf is not None:
            ex, n_ex = _ols_capm(y - rf, x - rf)
            if ex is not None:
                variants.append(
                    {
                        "label": "超额收益口径",
                        "metrics": ex,
                        "note": f"用 ({y_name}-rf) 对 ({x_name}-rf) 回归，有效样本 {n_ex} 个",
                    }
                )
    return variants, ""


# --------------------------------------------------------------------------
# 交叉比较
# --------------------------------------------------------------------------
COMPARE_KEYS = ("alpha", "beta", "t_beta", "p_beta", "r2", "adj_r2", "f_stat")


def check_calculations(
    reqs: RequirementSet,
    bundle: DatasetBundle,
    metrics_bundle: MetricsBundle,
    code: str,
    *,
    tol: rules.Tolerances = rules.DEFAULT_TOL,
) -> list[Check]:
    checks: list[Check] = []
    reported = metrics_for_consistency(metrics_bundle)

    if not bundle.any_ok:
        checks.append(
            Check(
                category=CAT_CALCULATION,
                name="独立重算",
                status=STATUS_UNVERIFIABLE,
                expected="用原始数据独立重算关键指标",
                actual="数据文件不可读，无法重算",
                fatal=False,
            )
        )
        return checks

    # 只有题目确实要求 CAPM/单因子市场模型时才做独立重算。
    # 不能因为 RESULT_JSON 里出现 beta/r2（三因子、IV、PSM、GARCH、VAR 都会出现）
    # 就假定这是 CAPM，否则会在无关题目上产生“找不到市场收益列”的无法验证项。
    wants_capm = "capm" in reqs.family_keys and "factor_model" not in reqs.family_keys
    if wants_capm:
        variants, why = compute_capm_variants(bundle)
        if not variants:
            checks.append(
                Check(
                    category=CAT_CALCULATION,
                    name="独立重算 CAPM",
                    status=STATUS_UNVERIFIABLE,
                    expected="能从原始数据唯一确定因变量与市场因子并重算",
                    actual=why,
                    message="数据不足或列名无法唯一对应，未做数值比较（不编造计算值）",
                    fatal=False,
                )
            )
        else:
            n_reported = reported.get("sample_size")
            variant_ns = [int(v["metrics"]["sample_size"]) for v in variants]
            same_sample = True
            if n_reported is not None and int(n_reported) not in variant_ns:
                same_sample = False
                checks.append(
                    Check(
                        category=CAT_CALCULATION,
                        name="样本量一致",
                        status=STATUS_PARTIAL,
                        expected="独立重算有效样本 " + " 或 ".join(str(x) for x in variant_ns) + " 个",
                        actual=f"模型上报样本量 {int(n_reported)} 个",
                        evidence="；".join(v["note"] for v in variants),
                        message="样本量不同，说明缺失值处理或样本筛选存在差异，数值比较只能作为参考",
                        fatal=False,
                    )
                )

            # 每个指标：在两种合法口径里取“最吻合”的那个，避免把口径差异误判成算错
            rank = {"passed": 0, "partial": 1, "failed": 2}
            for key in COMPARE_KEYS:
                if key not in reported:
                    continue
                best = None
                for variant in variants:
                    comp = variant["metrics"]
                    if key not in comp or not math.isfinite(comp[key]):
                        continue
                    st, diff, msg = rules.compare(key, float(reported[key]), float(comp[key]), tol)
                    score = (rank[st], diff)
                    if best is None or score < best[0]:
                        best = (score, st, diff, comp[key], variant, msg)
                if best is None:
                    continue
                _, status, diff, value, variant, msg = best
                if not same_sample and status == "passed":
                    status = "partial"
                    msg += "（样本量不同，仅作参考）"
                mv = metrics_bundle.get(key)
                if status == "failed" and mv is not None and mv.robust and key in ("t_beta", "se_beta"):
                    # 模型上报的是稳健/HAC 标准误口径，与经典标准误重算不同属正常方法差异
                    status = "partial"
                    msg = (
                        f"上报键为 {mv.raw_key}（稳健标准误口径），与经典标准误独立重算不同属正常方法差异，"
                        "只作参考、不判为算错"
                    )
                spec = rules.METRIC_CATALOG[key]
                checks.append(
                    Check(
                        category=CAT_CALCULATION,
                        name=f"独立重算一致：{spec.label}",
                        status=status,
                        expected=f"独立重算 {value:.6g}（{variant['label']}：{variant['note']}）",
                        actual=f"模型上报 {reported[key]:.6g}",
                        evidence=f"差异 {diff:.3g}；{msg}",
                        message="" if status == "passed" else f"{spec.label} 与独立重算不一致：{msg}",
                        fatal=(status == "failed"),
                    )
                )

    # 描述统计（题目只要 mean/std/median 且能唯一定位数值列时）——与是否有回归无关
    if any(k in reqs.metrics for k in ("mean", "std", "median")):
        series = _single_numeric_series(reqs, bundle)
        if series is not None:
            name, s = series
            # 标准差按“上报口径”重算：样本(ddof=1)/总体(ddof=0) 混用会造出假的“不一致”
            std_mv = metrics_bundle.get("std")
            std_ddof = getattr(std_mv, "ddof", None)
            if std_ddof is None:
                std_ddof = getattr(reqs, "std_ddof", None)
            if std_ddof is None:
                std_ddof = 1
            std_note = rules.std_ddof_label(std_ddof)
            winsorized = bool(re.search(r"winsor|clip\s*\(|quantile\s*\(", code or "", re.IGNORECASE))
            for key, fn in (
                ("mean", lambda v: float(np.mean(v))),
                ("std", lambda v: float(np.std(v, ddof=std_ddof))),
                ("median", lambda v: float(np.median(v))),
            ):
                if key not in reported or key not in reqs.metrics:
                    continue
                if winsorized:
                    continue
                if key == "std":
                    if std_mv is not None and not _metric_subject_matches(getattr(std_mv, "raw_key", ""), name):
                        # 上报的 std 指向另一列（如 std_excess_ret），不能和本列重算值硬比。
                        continue
                else:
                    mv_key = metrics_bundle.get(key)
                    if mv_key is not None and not _metric_subject_matches(getattr(mv_key, "raw_key", ""), name):
                        # mean_match_distance 之类不是“ln_ME 的均值”，不能拿来硬比。
                        continue
                clean = s.dropna().to_numpy()
                if not len(clean):
                    continue
                value = fn(clean)
                status, diff, msg = rules.compare(key, float(reported[key]), value, tol)
                checks.append(
                    Check(
                        category=CAT_CALCULATION,
                        name=f"独立重算一致：{name} 的{key}",
                        status=status,
                        expected=f"独立重算 {value:.6g}（{len(clean)} 个观测"
                                 + (f"；{std_note}" if key == "std" else "")
                                 + "）",
                        actual=f"模型上报 {reported[key]:.6g}",
                        evidence=f"差异 {diff:.3g}；{msg}",
                        fatal=(status == "failed"),
                    )
                )
        else:
            # 题目没有指定唯一列（或指标是由原始列派生的收益率）时，独立重算不适用。
            # 这不是“校验无法完成”，而是没有可比的单一目标列；记为无法验证会污染结果。
            pass

    # 组合绩效：只有题目/代码给出频率时才重算
    if "portfolio" in reqs.family_keys:
        checks.append(_portfolio_check(reqs, bundle, reported, code, tol))

    return checks


def _metric_subject_matches(raw_key: str, column_name: str) -> bool:
    """判断上报值是否确实描述当前独立重算的列。

    std_excess_ret 与独立重算的 Mkt_RF 不是同一个对象；此时不能拿两个数
    直接比，否则会把“多列各有一个 std”误判成计算错误。
    """
    raw = re.sub(r"[\s\-]+", "_", (raw_key or "").lower())
    generic = {"mean", "std", "sd", "median", "min", "max", "quantile",
               "corr", "sample_size", "n", "nobs"}
    if raw in generic:
        return True
    name = re.sub(r"[\s\-]+", "_", (column_name or "").lower())
    if not name:
        return True
    return name in raw or raw in name


def _single_numeric_series(reqs: RequirementSet, bundle: DatasetBundle):
    numeric = [
        n for n in bundle.column_names
        if bundle.find(n)[1] is not None and bundle.find(n)[1].kind == "numeric"
    ]
    text = reqs.combined_text or ""
    # 描述统计/检验对象优先按题目语义定位：题目说“日收益率/月收益率”时，
    # 不能因为数据里只有一列被点名的“收盘价”就拿收盘价去比收益率均值。
    # Q032/Q054/Q075 的误判都来自这里（上报的是收益率统计量，却拿收盘价重算）。
    if re.search(r"收益率|收益序列|日收益|月收益|对数收益", text):
        ret_like = [
            n for n in numeric
            if re.search(r"收益率|收益|return|ret\b|pct_chg|nav", n, re.IGNORECASE)
        ]
        if ret_like:
            # 优先与题目同频的列（日/月），再退回第一个收益列。
            for tag in ("日收益率", "月收益率", "收益率", "return"):
                for n in ret_like:
                    if tag.lower() in n.lower():
                        return n, _numeric(bundle, n)
            return ret_like[0], _numeric(bundle, ret_like[0])
        # 数据只有收盘价、题面却要“简单收益率”：按题面公式现算，
        # 不能直接拿收盘价均值去和收益率均值比（Q054）。
        if re.search(r"简单收益率|日收益率|月收益率|收益率", text):
            for n in numeric:
                if re.search(r"收盘价|close|price|nav", n, re.IGNORECASE):
                    s = _numeric(bundle, n)
                    if s is not None:
                        return f"{n}.pct_change()", s.pct_change().dropna()

    focus = str(getattr(reqs, "focus_variable", "") or "").strip()
    if focus:
        _ds, info = bundle.find(focus)
        if info is not None and info.kind == "numeric":
            return info.name, _numeric(bundle, info.name)
    named = [v.key for v in reqs.variables if v.key in numeric]
    if len(named) == 1:
        return named[0], _numeric(bundle, named[0])
    if len(numeric) == 1:
        return numeric[0], _numeric(bundle, numeric[0])
    return None


FREQ_PATTERNS = (
    (r"日(频|度|收益)", 252),
    (r"周(频|度|收益)", 52),
    (r"月(频|度|收益)", 12),
    (r"季度", 4),
    (r"年度|年频", 1),
)


def _annual_factor(reqs: RequirementSet, code: str) -> tuple[int, str]:
    text = reqs.combined_text + "\n" + (code or "")
    for pat, factor in FREQ_PATTERNS:
        if re.search(pat, text):
            return factor, f"频率按 {factor} 期/年"
    return 0, "题目与代码都没有明确收益频率"


def _portfolio_check(
    reqs: RequirementSet,
    bundle: DatasetBundle,
    reported: dict,
    code: str,
    tol: rules.Tolerances = rules.DEFAULT_TOL,
) -> Check:
    factor, why = _annual_factor(reqs, code)
    ret = _pick(bundle, ("ret", "return", "returns", "r_stock", "r_ret", "pct_chg", "nav_return",
                          "portfolio_ret", "strategy_ret"))
    if factor == 0:
        return Check(
            category=CAT_CALCULATION,
            name="独立重算组合绩效",
            status=STATUS_UNVERIFIABLE,
            expected="年化收益/波动/夏普可独立重算",
            actual=why,
            message="年化口径不唯一（日/周/月频差异很大），不重算、不猜",
            fatal=False,
        )
    if ret is None:
        return Check(
            category=CAT_CALCULATION,
            name="独立重算组合绩效",
            status=STATUS_UNVERIFIABLE,
            expected="数据里有组合收益序列",
            actual="没有找到可识别的收益列",
            fatal=False,
        )
    series = ret[1].dropna()
    if len(series) < 3:
        return Check(
            category=CAT_CALCULATION,
            name="独立重算组合绩效",
            status=STATUS_UNVERIFIABLE,
            expected="收益序列长度足够",
            actual=f"只有 {len(series)} 个观测",
            fatal=False,
        )
    mean = float(series.mean())
    std = float(series.std(ddof=1))
    annual_ret = mean * factor
    annual_vol = std * math.sqrt(factor)
    sharpe = annual_ret / annual_vol if annual_vol else float("nan")
    nav = (1 + series).cumprod()
    mdd = float((nav / nav.cummax() - 1).min())

    details = []
    status = "passed"
    for key, value in (("annual_return", annual_ret), ("annual_vol", annual_vol),
                       ("sharpe", sharpe), ("max_drawdown", mdd)):
        if key not in reported:
            continue
        st, diff, msg = rules.compare(key, float(reported[key]), value, tol)
        details.append(f"{key}: 独立 {value:.4g} vs 上报 {reported[key]:.4g}（{msg}）")
        if st == "failed":
            status = "failed"
        elif st == "partial" and status == "passed":
            status = "partial"
    if not details:
        return Check(
            category=CAT_CALCULATION,
            name="独立重算组合绩效",
            status=STATUS_PARTIAL,
            expected="上报年化收益/波动/夏普/最大回撤",
            actual="模型没有上报这些指标，无法比较",
            evidence=why,
            message="题目要求组合绩效但结果里没有对应数值",
            fatal=False,
        )
    return Check(
        category=CAT_CALCULATION,
        name="独立重算组合绩效",
        status=status,
        expected=f"按 {factor} 期/年独立重算年化收益、波动、夏普、最大回撤",
        actual="；".join(details),
        evidence=why,
        fatal=(status == "failed"),
    )


# --------------------------------------------------------------------------
# 内部一致性
# --------------------------------------------------------------------------
def check_consistency(
    metrics_bundle: MetricsBundle,
    reqs: RequirementSet,
    tol: rules.Tolerances = rules.DEFAULT_TOL,
) -> list[Check]:
    checks: list[Check] = []
    m = metrics_for_consistency(metrics_bundle)
    aggregated = aggregate_canonical_keys(metrics_bundle)
    # 面板/分组题：R²、beta、t 等是“逐股票/逐组估计后再汇总”的量，
    # 不能再套单模型定义式（t=beta/se、R²=t²/(t²+df)），否则必然误报。
    multi_entity = any(
        (m.get(k) or 0) > 1
        for k in ("n_stocks", "n_assets", "n_groups", "n_firms", "n_portfolios", "n_entities")
    )

    def add(name: str, status: str, expected: str, actual: str, evidence: str = "", fatal: bool = True):
        checks.append(
            Check(
                category=CAT_CALCULATION,
                name=name,
                status=status,
                expected=expected,
                actual=actual,
                evidence=evidence,
                message="" if status == STATUS_PASSED else f"{name} 不自洽：{actual}",
                fatal=fatal and status == STATUS_FAILED,
            )
        )

    def _raw_subject(key: str) -> str:
        """从原始键名提取“这个统计量属于哪个变量”。"""
        raw = (getattr(metrics_bundle.get(key), "raw_key", "") or "").lower()
        raw = re.sub(r"^(?:se_|t_|z_|p_|beta_|alpha_)+", "", raw)
        for tag in ("logit", "probit", "pooled", "fe2", "fe", "re", "ols"):
            raw = re.sub(rf"(?:^|_){tag}(?:_|$)", "_", raw)
        raw = re.sub(r"^_+|_+$", "", raw)
        # “beta/alpha/系数”这类没有变量后缀的键是通用键，不参与配对判断。
        return "" if raw in {"beta", "alpha"} else raw

    # t = 系数 / 标准误：这是定义式（与用哪种标准误无关，HAC 也一样成立），所以用紧容差。
    # 但上报值通常只保留 4 位小数，舍入本身会带来误差（如 alpha=0.0012 的四舍五入误差可达 4%），
    # 因此容差要按“上报精度”放宽，否则会把正常结果误判成不一致。
    for coef, se, t in (("beta", "se_beta", "t_beta"), ("alpha", "se_alpha", "t_alpha")):
        if multi_entity:
            continue
        # 同一个规范键可能来自不同方程：Q030 的 alpha 来自均值方程 mu_const，
        # 而 se_alpha 来自 GARCH 方差方程 alpha[1]，两者本来就不是一个参数。
        # 原始键不属于同一族时不做 t=coef/se 检查，避免拿两个方程的统计量硬比。
        def _family(key: str) -> str:
            mv = metrics_bundle.get(key)
            raw = (getattr(mv, "raw_key", "") or "").lower()
            if any(tag in raw for tag in ("mu", "const", "intercept")):
                return "mean_const"
            if raw.startswith(("beta_alpha", "se_beta_alpha", "t_beta_alpha")):
                return "alpha"
            return key

        if len({_family(coef), _family(se), _family(t)}) > 1:
            continue
        # 多变量模型（Logit/Probit、面板五变量）的 beta/se/t 必须属于同一个
        # 解释变量；否则会拿 ln_ME 的 p 去配 const 的 z，制造假不一致。
        subjects = {_raw_subject(k) for k in (coef, se, t)}
        subjects.discard("")
        if len(subjects) > 1:
            continue
        # 汇总均值（mean_beta/mean_se_beta/mean_t_beta）来自多个回归，不能套单模型定义式。
        if any(k in aggregated for k in (coef, se, t)):
            continue
        if all(k in m and math.isfinite(m[k]) for k in (coef, se, t)) and m[se] != 0:
            expect = m[coef] / m[se]
            if not math.isfinite(expect) or abs(expect) < 1e-12:
                continue
            rel = abs(m[t] - expect) / abs(expect)
            round_rel = _rounding_rel(m[coef]) + _rounding_rel(m[se]) + _rounding_rel(m[t])
            pass_tol = max(0.005, round_rel * 1.2)
            partial_tol = max(0.02, round_rel * 2.5)
            status = (STATUS_PASSED if rel <= pass_tol
                      else (STATUS_PARTIAL if rel <= partial_tol else STATUS_FAILED))
            add(
                f"一致性：t({coef}) = {coef}/标准误",
                status,
                f"t 应为 {expect:.6g}（{coef}={m[coef]:.6g}，se={m[se]:.6g}）",
                f"上报 t={m[t]:.6g}，相对偏差 {rel:.2%}",
            )

    # p 与 t、自由度（有样本量才查）
    n = m.get("sample_size")
    if n and "t_beta" in m and "p_beta" in m and n > 3 and not multi_entity and not any(
        k in aggregated for k in ("t_beta", "p_beta", "sample_size")
    ) and not (abs(m["t_beta"]) < 1 and m["p_beta"] < 0.01):
        t_subject = _raw_subject("t_beta")
        p_subject = _raw_subject("p_beta")
        if t_subject and p_subject and t_subject != p_subject:
            # t 和 p 不是同一个解释变量的统计量（Q024 的 const z 与 ln_ME p）。
            # 不做这条一致性检查，避免“数学上必然不成立”的假报警。
            pass
        else:
            p_expect = 2 * stats.t.sf(abs(m["t_beta"]), int(n) - 2)
            diff = abs(p_expect - m["p_beta"])
            status = STATUS_PASSED if diff <= tol.p_abs else (STATUS_PARTIAL if diff <= 0.05 else STATUS_FAILED)
            add(
                "一致性：p 值与 t 统计量、样本量",
                status,
                f"由 t={m['t_beta']:.4g}、df={int(n) - 2} 得 p≈{p_expect:.4g}",
                f"上报 p={m['p_beta']:.4g}，绝对差 {diff:.3g}",
                fatal=diff > 0.05,  # 差得太离谱才算关键错误
            )

    # 单因子回归：R² 与 t 的精确关系（r2 = t²/(t²+df)），只在识别为“纯单因子”时用。
    # Q022 同时包含 CAPM 与三因子：R²=0.2542 来自三因子模型，不能拿 Mkt_RF 的 t 套单因子公式。
    families = set(reqs.family_keys)
    simple = (
        "capm" in families
        and "factor_model" not in families
        and "panel" not in families
        and "timeseries" not in families
        and "portfolio" not in families
        and "event_study" not in families
        and "policy" not in families
    )
    # 样本量过大（数万）说明 sample_size 是日度面板观测数，不是单因子回归的
    # 股票/月份数；此时不能用 R²=t²/(t²+df) 反推（Q083 每天 30 只股票的横截面）。
    if simple and n and 3 < n <= 10000 and "r2" in m and "t_beta" in m and 0 <= m["r2"] <= 1 and not multi_entity and not any(
        k in aggregated for k in ("r2", "t_beta", "sample_size")
    ):
        t2 = m["t_beta"] ** 2
        dfree = int(n) - 2
        expect = t2 / (t2 + dfree) if t2 + dfree else float("nan")
        if math.isfinite(expect):
            diff = abs(expect - m["r2"])
            status = STATUS_PASSED if diff <= 0.02 else (STATUS_PARTIAL if diff <= 0.05 else STATUS_FAILED)
            add(
                "一致性：单因子 R² 与 t 统计量",
                status,
                f"由 t={m['t_beta']:.4g}、n={int(n)} 推得 R²≈{expect:.4g}",
                f"上报 R²={m['r2']:.4g}，绝对差 {diff:.3g}",
            )

    # R² 范围（数学约束，重复一次也值得：它是“结果有没有算错”的硬证据）
    # 例外：面板模型的 overall R²（linearmodels 的 pooled/overall 拟合）可以为负，
    # 题目也明确允许；无截距回归的 R² 同样可能为负。不能按 OLS 有截距的 [0,1] 硬卡。
    r2_mv = metrics_bundle.get("r2")
    r2_raw = (getattr(r2_mv, "raw_key", "") or "").lower()
    panel_r2 = bool(re.search(r"overall|within|between|pooled|fe|re", r2_raw)) or "panel" in families
    if "r2" in m and not (0 <= m["r2"] <= 1) and not panel_r2:
        add("一致性：R² 取值范围", STATUS_FAILED, "0 ≤ R² ≤ 1", f"上报 R²={m['r2']:.4g}")

    return checks
