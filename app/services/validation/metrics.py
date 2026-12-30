"""A12 统计指标检查：用户要求的指标是否**真的算出来了**、值是否有效、是否符合数学约束。

数据来源只有两个，都是真实的执行产物：
1. 执行 stdout 里模型自己打印的 `RESULT_JSON: {...}`（键优先取 `metrics`，也认顶层数值键）；
2. stdout 里 `名称: 数值` / `名称 = 数值` 形式的打印行。

**不看自然语言说明**：只在结论里提到“beta=1.1”而没有实际数值输出，一律算没算出来。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

from app.services.validation import rules
from app.services.validation.models import (
    CAT_METRIC,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PASSED,
    STATUS_UNVERIFIABLE,
    Check,
)

RESULT_JSON_MARK = "RESULT_JSON:"
PAIR_RE = re.compile(
    r"^\s*[\-\*\u2022]?\s*([A-Za-z_\u4e00-\u9fa5][A-Za-z0-9_\u4e00-\u9fa5 \-]{0,30}?)\s*[:=：]\s*"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*%?\s*$"
)


@dataclass
class MetricValue:
    canonical: str
    raw_key: str
    value: float | None
    source: str          # result_json / stdout
    text: str = ""       # 原始写法（非数值时保留）
    percent: bool = False
    robust: bool = False  # 键名带 hc1/robust/hac 等稳健标准误后缀
    ddof: int | None = None  # 标准差口径：1=样本、0=总体、None=键名没写（保留口径信息，不混用）


@dataclass
class MetricsBundle:
    result_json: dict | None = None
    result_json_error: str = ""
    metrics: dict[str, MetricValue] = field(default_factory=dict)   # raw key -> value
    by_canonical: dict[str, MetricValue] = field(default_factory=dict)
    conclusion: str = ""
    missing_note: str = ""
    sample_size: float | None = None
    stdout_text: str = ""

    @property
    def has_any(self) -> bool:
        return bool(self.by_canonical)

    def get(self, key: str) -> MetricValue | None:
        return self.by_canonical.get(key)

    def keys_text(self, limit: int = 14) -> str:
        keys = list(self.by_canonical)
        if not keys:
            return "没有解析到任何数值指标"
        text = "、".join(keys[:limit])
        if len(keys) > limit:
            text += f" 等 {len(keys)} 个"
        return text


def _to_float(value) -> tuple[float | None, str, bool]:
    """返回 (数值, 原始文本, 是否为百分数写法)。"""
    if isinstance(value, bool):
        return None, str(value), False
    if isinstance(value, (int, float)):
        return float(value), f"{value}", False
    text = str(value).strip()
    if not text:
        return None, "", False
    percent = text.endswith("%")
    cleaned = text.replace(",", "").rstrip("%").strip()
    try:
        return float(cleaned), text, percent
    except ValueError:
        return None, text, percent


def extract_metrics(stdout: str, result_json_text: str = "") -> MetricsBundle:
    bundle = MetricsBundle(stdout_text=stdout or "")
    payload: dict | None = None

    raw = (result_json_text or "").strip()
    if not raw:
        raw = _last_result_json(stdout or "")
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
            else:
                bundle.result_json_error = "RESULT_JSON 不是 JSON 对象"
        except ValueError as exc:
            bundle.result_json_error = f"RESULT_JSON 解析失败：{exc}"

    if payload is not None:
        bundle.result_json = payload
        metrics_obj = payload.get("metrics")
        sources: list[tuple[dict, str]] = []
        if isinstance(metrics_obj, dict):
            sources.append((metrics_obj, "result_json"))
        sources.append(({k: v for k, v in payload.items() if k != "metrics"}, "result_json"))
        for obj, source in sources:
            for key, value in obj.items():
                if isinstance(value, (dict, list)):
                    continue
                _put(bundle, str(key), value, source)
        bundle.conclusion = str(payload.get("conclusion") or "")
        bundle.missing_note = str(payload.get("missing") or "")
        if isinstance(payload.get("sample_size"), (int, float)):
            bundle.sample_size = float(payload["sample_size"])

    # stdout 里的 `名称: 数值` 行（只补 RESULT_JSON 里没有的键）
    for line in (stdout or "").replace("\r\n", "\n").splitlines():
        if line.strip().startswith(RESULT_JSON_MARK):
            continue
        m = PAIR_RE.match(line)
        if not m:
            continue
        key, value = m.group(1).strip(), m.group(2)
        _put(bundle, key, value, "stdout", allow_override=False)

    # 30 题实测：Q002/Q003 的关键统计量只出现在多空格对齐的表格里，
    # RESULT_JSON 只放了部分指标。A12 不能因此说“没有计算”，
    # 这里识别含“样本量/均值/标准差/中位数/P25/P75”等表头的表格，
    # 按列名补入缺失的规范指标；已有 RESULT_JSON 值不覆盖。
    _extract_table_metrics(bundle, stdout)
    _extract_statsmodels_metrics(bundle, stdout)
    # 最终回答（RESULT_JSON.conclusion）是模型实际交付给用户的答案。
    # 指标卡/独立校验都应以“用户看到的数值”为准：如果结论里已经写了
    # “年化波动率 0.2452”“滞后中位数 31.0 天”，就不能因为 RESULT_JSON.metrics
    # 少了一个键而判成“没有计算”。这里只解析“名称 + 数值”这种明确写法，
    # 不解析纯形容词，也不覆盖 RESULT_JSON 里已有的值。
    _extract_text_metrics(bundle, bundle.conclusion)
    return bundle


# 结论里的中文/英文指标名 → 规范指标。只列语义明确的说法。
_TEXT_METRIC_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("annual_vol", (r"年化波动率", r"年化波动", r"年化标准差")),
    ("annual_return", (r"年化收益率", r"年化收益", r"几何年化收益")),
    ("tracking_error", (r"年化跟踪误差", r"跟踪误差", r"年化\s*TE", r"\bTE\b")),
    ("quantile", (r"(?:1|5|25|50|75|95|99)\s*%\s*分位(?:数)?", r"分位数")),
    ("median", (r"中位数",)),
    ("mean", (r"均值", r"平均值")),
    ("min", (r"最小值", r"最小(?!二乘)")),
    ("max", (r"最大值", r"最大(?!回撤|值)")),
    ("std", (r"样本标准差", r"标准差")),
    ("corr", (r"相关系数", r"相关性")),
    ("jb_p", (r"Jarque[\s\-]*Bera[^。；\n]{0,20}?p\s*值", r"\bJB[^。；\n]{0,12}?p\s*值")),
    ("coint_p", (r"Engle[\s\-]*Granger[^。；\n]{0,20}?p\s*值", r"协整[^。；\n]{0,12}?p\s*值")),
    ("adf_p", (r"\bADF[^。；\n]{0,16}?p\s*值", r"\bADF\s*p\b")),
    ("adf_stat", (r"\bADF[^。；\n]{0,12}?统计量", r"\bADF\s*统计量")),
    ("f_stat", (r"\bF\s*统计量",)),
    ("rmse", (r"\bRMSE\b",)),
    ("mae", (r"\bMAE\b",)),
    ("mape", (r"\bMAPE\b",)),
    ("smb", (r"\bSMB[^。；\n]{0,24}?(?:均值|收益|载荷)",)),
    ("auc", (r"(?:测试集)?\bAUC\b",)),
    ("accuracy", (r"准确率",)),
)

_NUM_TEXT = r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\s*([%％]?)"


def _extract_text_metrics(bundle: MetricsBundle, conclusion: str) -> None:
    text = (conclusion or "").strip()
    if not text:
        return
    for canonical, labels in _TEXT_METRIC_PATTERNS:
        if canonical in bundle.by_canonical:
            continue
        for label in labels:
            # “名称：数值 / 名称 为 数值 / 名称 = 数值”
            m = re.search(
                label + r"\s*(?:分别)?(?:为|是|约|达到|达|=|:|：)?\s*" + _NUM_TEXT,
                text,
                flags=re.IGNORECASE,
            )
            if not m:
                continue
            raw = m.group(1) + (m.group(2) or "")
            num, _, percent = _to_float(raw)
            if num is None:
                continue
            # 极长的数字串（日期/代码）不当指标值；p 值等由 constraint 兜底。
            if abs(num) > 1e12:
                continue
            mv = MetricValue(
                canonical=canonical,
                raw_key=m.group(0)[:80],
                value=num,
                source="conclusion",
                text=raw,
                percent=percent,
            )
            bundle.metrics[f"conclusion.{canonical}"] = mv
            bundle.by_canonical[canonical] = mv
            break

    # 下行标准差不是普通“标准差”，且常写成“年化下行标准差：沪深300ETF = 0.1654”。
    if bundle.by_canonical.get("std") is None or bundle.by_canonical["std"].value is None:
        m = re.search(
            r"(?:年化)?下行标准差[^。；\n]{0,50}?[=:：]\s*" + _NUM_TEXT,
            text,
            flags=re.IGNORECASE,
        )
        if m:
            raw = m.group(1) + (m.group(2) or "")
            num, _, percent = _to_float(raw)
            if num is not None:
                bundle.metrics["conclusion.std"] = MetricValue(
                    canonical="std", raw_key=m.group(0)[:80], value=num,
                    source="conclusion", text=m.group(0)[:80], percent=percent,
                )
                bundle.by_canonical["std"] = bundle.metrics["conclusion.std"]

    # 相关系数：最终回答写成“最高相关对：医药生物-电子，r=0.6836”。
    # 普通“名称：数值”解析会抓到配对所有文字，这里优先抓显式 r= 数值。
    if bundle.by_canonical.get("corr") is None or bundle.by_canonical["corr"].value is None:
        m = re.search(r"(?:相关系数|相关对|最高相关|最低相关)[^。；\n]{0,60}?\br\s*=\s*" + _NUM_TEXT, text)
        if not m:
            m = re.search(r"\br\s*=\s*" + _NUM_TEXT, text)
        if not m:
            # “相关系数 0.6812”这种没有 r= 的写法。
            m = re.search(r"相关系数[^。；\n]{0,20}?(?:为|是|=|:|：)?\s*" + _NUM_TEXT, text)
        if m:
            raw = m.group(1) + (m.group(2) or "")
            num, _, percent = _to_float(raw)
            if num is not None:
                bundle.metrics["conclusion.corr"] = MetricValue(
                    canonical="corr", raw_key=m.group(0)[:80], value=num,
                    source="conclusion", text=m.group(0)[:80], percent=percent,
                )
                bundle.by_canonical["corr"] = bundle.metrics["conclusion.corr"]

    # Jarque-Bera 的 p 值常写“p < 0.001”（不是等号）。把上限当作可核对值。
    if bundle.by_canonical.get("jb_p") is None or bundle.by_canonical["jb_p"].value is None:
        m = re.search(r"(?:Jarque[\s\-]*Bera|\bJB\b)[^。；\n]{0,80}?p\s*(?:值)?\s*[<≤]\s*" + _NUM_TEXT, text, re.IGNORECASE)
        if not m:
            m = re.search(r"(?:Jarque[\s\-]*Bera|\bJB\b)[^。；\n]{0,80}?p\s*(?:值)?\s*[=:：]\s*" + _NUM_TEXT, text, re.IGNORECASE)
        if m:
            raw = m.group(1) + (m.group(2) or "")
            num, _, percent = _to_float(raw)
            if num is not None:
                bundle.metrics["conclusion.jb_p"] = MetricValue(
                    canonical="jb_p", raw_key=m.group(0)[:80], value=num,
                    source="conclusion", text=m.group(0)[:80], percent=percent,
                )
                bundle.by_canonical["jb_p"] = bundle.metrics["conclusion.jb_p"]
    # 不一定有 pre_trend_p 键。只要同一段“平行趋势”文字里出现联合检验 p 值，
    # 就视为已完成契约要求的诊断。
    if bundle.by_canonical.get("pre_trend_p") is None or bundle.by_canonical["pre_trend_p"].value is None:
        seg = re.search(r"平行趋势.{0,400}", text, flags=re.DOTALL)
        if seg:
            m = re.search(
                r"(?:联合检验|pre[\s_-]?trend)[^。；\n]{0,80}?p\s*(?:值)?\s*[=:：]\s*"
                r"(0?\.\d+|[01](?:\.0+)?)",
                seg.group(0),
                flags=re.IGNORECASE,
            )
            if m:
                bundle.metrics["conclusion.pre_trend_p"] = MetricValue(
                    canonical="pre_trend_p",
                    raw_key=m.group(0)[:80],
                    value=float(m.group(1)),
                    source="conclusion",
                    text=m.group(1),
                )
                bundle.by_canonical["pre_trend_p"] = bundle.metrics["conclusion.pre_trend_p"]


def _last_result_json(stdout: str) -> str:
    for line in reversed((stdout or "").replace("\r\n", "\n").splitlines()):
        if line.strip().startswith(RESULT_JSON_MARK):
            return line.strip()[len(RESULT_JSON_MARK):].strip()
    return ""


_TABLE_LABELS = {
    "样本量": "sample_size", "观测数": "sample_size", "样本数": "sample_size",
    "n": "sample_size", "count": "sample_size", "obs": "sample_size", "nobs": "sample_size",
    "均值": "mean", "平均值": "mean", "mean": "mean",
    "标准差": "std", "std": "std", "sd": "std", "stdev": "std",
    "中位数": "median", "median": "median",
    "最小值": "min", "min": "min",
    "最大值": "max", "max": "max",
    "分位数": "quantile", "p25": "quantile", "p75": "quantile",
    "q25": "quantile", "q75": "quantile", "25%": "quantile", "50%": "quantile", "75%": "quantile",
    "相关系数": "corr", "corr": "corr",
    "alpha": "alpha", "α": "alpha",
    "beta": "beta", "β": "beta", "系数": "beta", "回归系数": "beta", "coef": "beta",
    "标准误": "se_beta", "std err": "se_beta", "std. err": "se_beta", "stderr": "se_beta",
    "t值": "t_beta", "t统计量": "t_beta", "t": "t_beta", "z": "t_beta", "t-stat": "t_beta",
    "p值": "p_beta", "p": "p_beta", "p>|z|": "p_beta", "p>|t|": "p_beta",
    "se_beta": "se_beta", "t_beta": "t_beta", "p_beta": "p_beta",
    "r2": "r2", "r²": "r2", "r-squared": "r2",
    "f": "f_stat", "f-statistic": "f_stat", "f统计量": "f_stat",
    "smb": "smb", "hml": "hml", "mom": "mom",
    "ann_vol": "annual_vol", "annual_vol": "annual_vol",
    "max_drawdown": "max_drawdown", "win_rate": "win_rate", "sharpe": "sharpe",
}


def _table_label(token: str) -> str:
    low = re.sub(r"[（(].*?[）)]", "", str(token or "")).strip().lower()
    return _TABLE_LABELS.get(low, "")


def _offset_score(values: list[str], columns: dict[int, str], first_num_idx: int, offset: int) -> float:
    """给“行内数字序列 → 表头指标列”的对齐偏移打分。

    Q007 的组合表前面有股票代码、月份等数字列，仅按表头列数推偏移会错位；
    用 p 值必须在 [0,1]、R² 必须在 [0,1]、标准误必须为正这类硬约束挑最合理的偏移。
    """
    total = 0
    valid = 0
    for index, canonical in columns.items():
        pos = offset + (index - first_num_idx)
        if pos < 0 or pos >= len(values):
            continue
        num, _, _ = _to_float(values[pos])
        if num is None:
            continue
        total += 1
        if canonical in {"p_beta", "p_alpha", "pvalue"}:
            valid += int(0.0 <= num <= 1.0)
        elif canonical in {"r2", "adj_r2"}:
            valid += int(0.0 <= num <= 1.0)
        elif canonical in {"se_beta", "se_alpha"}:
            valid += int(0.0 < num < 10.0)
        elif canonical in {"alpha", "alpha_annual"}:
            # 月度/日度 alpha 通常很小；用宽区间只为排除“股票代码/年份”错位。
            valid += int(abs(num) <= 1.0)
        elif canonical == "beta":
            valid += int(abs(num) <= 5.0)
        elif canonical in {"t_beta", "t_alpha"}:
            valid += int(abs(num) <= 100.0)
        else:
            valid += 1
    return (valid / total) if total else 0.0


def _extract_table_metrics(bundle: MetricsBundle, stdout: str) -> None:
    """从多空格对齐的统计表中补指标。

    只认“表头里明确写了统计量名称”的表格，且只在 RESULT_JSON 没有该指标时补；
    不做任何数值推断，也不把普通日志行当表格。
    """
    lines = (stdout or "").replace("\r\n", "\n").splitlines()
    header: list[str] | None = None
    columns: dict[int, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # pandas 的定宽表头常只有一个空格（count mean std min 25% 50% 75% max），
        # 只按 2+ 空格切会把整行当成一列，Q017/Q022 的 std、max 因此识别不到。
        cells = [c.strip() for c in re.split(r"\s{2,}", stripped) if c.strip()]
        if len(cells) < 3:
            cells = [c.strip() for c in re.split(r"\s+", stripped) if c.strip()]
        # statsmodels 的 coef/std err 表由专门解析器处理，避免把 z/P>|z| 错位成普通描述统计
        if any(c.lower() == "coef" for c in cells) and any("std" in c.lower() for c in cells):
            continue
        if len(cells) < 3:
            continue
        # 普通日志行也可能出现 “t = ..., p = ...” 这种键值对，被误当表头后，
        # 下一行数字就会被解析成 t_beta/p_beta（Q017 的 ATT 行曾因此误报）。
        if any("=" in c or "," in c for c in cells):
            continue
        labels = {i: _table_label(c) for i, c in enumerate(cells)}
        metric_cols = {i: key for i, key in labels.items() if key}
        if len(metric_cols) >= 2:
            header = cells
            columns = metric_cols
            continue
        if header is None or not columns:
            continue
        # 表格是 pandas 的定宽输出，数值之间可能只有一个空格，
        # 不能按 2+ 空格切列。这里按“从第一个数值列开始”的数字序列对齐：
        # 表头第 i 列 → 行内第 (i - first_num_idx) 个数字。
        first_num_idx = min(columns)
        values = re.findall(
            r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?%?", stripped
        )
        expected = len(header) - first_num_idx
        if len(values) < max(1, expected - 2):
            continue
        offset = len(values) - expected
        if offset < 0:
            offset = 0
        # 行首可能有股票代码、年月等数字列；用指标取值范围挑最合理的偏移。
        best_offset = offset
        best_score = _offset_score(values, columns, first_num_idx, offset)
        for candidate in range(0, min(8, max(1, len(values)))):
            score = _offset_score(values, columns, first_num_idx, candidate)
            if score > best_score + 1e-9:
                best_score = score
                best_offset = candidate
        offset = best_offset
        for index, canonical in columns.items():
            pos = offset + (index - first_num_idx)
            if pos < 0 or pos >= len(values):
                continue
            if canonical in bundle.by_canonical:
                continue
            num, text, percent = _to_float(values[pos])
            if num is None:
                continue
            mv = MetricValue(canonical=canonical, raw_key=header[index],
                             value=num, source="stdout", text=text, percent=percent)
            bundle.metrics[header[index]] = mv
            bundle.by_canonical[canonical] = mv


_STATSMODELS_ROW = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_\.\[\]]*)\s+"
    r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)"
)


def _regression_row_targets(name: str) -> tuple[str, str | None]:
    """statsmodels 行名 → (系数规范名, 载荷规范名)。"""
    raw = (name or "").strip()
    if re.match(r"^(alpha|beta)\[\d+\]$", raw, re.IGNORECASE):
        return "", None  # ARCH/GARCH 的 alpha[1]/beta[1] 是波动率方程参数
    low = re.sub(r"\[.*?\]", "", raw).lower()
    if low in {"omega", "gamma"}:
        return "", None
    if low in {"const", "intercept", "mu"}:
        return "alpha", None
    if low in {"smb"}:
        return "smb", "smb"
    if low in {"hml"}:
        return "hml", "hml"
    if low in {"mom", "umd"}:
        return "mom", "mom"
    if low in {"mkt_rf", "mkt-rf", "mkt", "market", "rm"}:
        return "beta", "beta"
    if low in {"alpha"}:
        return "alpha", None
    if low in {"beta"}:
        return "beta", "beta"
    return "beta", "beta"


def _extract_statsmodels_metrics(bundle: MetricsBundle, stdout: str) -> None:
    """解析 statsmodels 的 coef / std err / t / P>|t| 表与 R-squared/F-statistic 行。

    30 题实测里模型常把完整 summary 打到 stdout，但 RESULT_JSON 只放部分指标；
    旧解析器只会按列名找“均值/标准差”，读不出回归系数表。
    这里只在 RESULT_JSON 没有该指标时补，不覆盖任何已有值。
    """
    lines = (stdout or "").replace("\r\n", "\n").splitlines()
    in_table = False
    for lineno, line in enumerate(lines):
        low = line.lower()
        if "coef" in low and "std err" in low and ("p>|" in low or "t" in low or "z" in low):
            lookback = "\n".join(lines[max(0, lineno - 10):lineno]).lower()
            # Logit/Probit 的系数表是倾向得分方程，不是题目要报告的 beta；
            # Q017 曾把 ln_ME 的 logit 系数当 beta，再拿 PSM ATT 的 t 去比。
            if "logit" in lookback or "probit" in lookback or "pseudo r-squ" in lookback:
                in_table = False
                continue
            in_table = True
            continue
        if in_table:
            if not line.strip() or set(line.strip()) <= {"-", "="}:
                continue
            m = _STATSMODELS_ROW.match(line)
            if not m:
                if line.strip().startswith(("Omnibus", "Prob", "Skew", "Kurtosis", "Durbin")):
                    in_table = False
                continue
            name = m.group(1)
            vals = [float(m.group(i)) for i in range(2, 6)]
            coef_key, factor_key = _regression_row_targets(name)
            if not coef_key:
                continue
            stat_kind = "alpha" if coef_key == "alpha" else "beta"
            pairs = [
                (coef_key, vals[0]),
                (f"se_{stat_kind}", vals[1]),
                (f"t_{stat_kind}", vals[2]),
                (f"p_{stat_kind}", vals[3]),
            ]
            if factor_key and factor_key not in {"beta"}:
                pairs.append((factor_key, vals[0]))
            for canonical, value in pairs:
                if canonical in bundle.by_canonical:
                    continue
                mv = MetricValue(canonical=canonical, raw_key=name, value=value,
                                 source="stdout", text=f"{value}")
                bundle.metrics[f"{name}.{canonical}"] = mv
                bundle.by_canonical[canonical] = mv

    # summary 顶部的 R-squared / F-statistic / No. Observations
    for line in lines:
        low = line.lower()
        patterns = (
            (r"r-squared:\s*([-+0-9.eE]+)", "r2"),
            (r"adj\.\s*r-squared:\s*([-+0-9.eE]+)", "adj_r2"),
            (r"f-statistic:\s*([-+0-9.eE]+)", "f_stat"),
            (r"no\.\s*observations:\s*([0-9]+)", "sample_size"),
        )
        for pat, canonical in patterns:
            m = re.search(pat, low)
            if not m or canonical in bundle.by_canonical:
                continue
            try:
                value = float(m.group(1))
            except ValueError:
                continue
            mv = MetricValue(canonical=canonical, raw_key=canonical, value=value,
                             source="stdout", text=m.group(1))
            bundle.metrics[canonical] = mv
            bundle.by_canonical[canonical] = mv


ROBUST_KEY_RE = re.compile(r"(hc\d|robust|hac|white|cluster)", re.IGNORECASE)


def _put(bundle: MetricsBundle, raw_key: str, value, source: str, *, allow_override: bool = True) -> None:
    key = raw_key.strip()
    if not key:
        return
    canonical = rules.match_key(key)
    if not canonical:
        return
    # month_max / sample_end / period_start 是“期间端点”，不是分布的最大值；
    # 旧逻辑按 _max 后缀把它们塞进 canonical=max，Q025 的 lag_max=121 被
    # month_max="2025-12" 覆盖，最终把月份当成“滞后最大值”。
    if canonical in {"max", "min"}:
        low = key.lower()
        if re.search(r"month|date|period|year|sample_(?:start|end)|start|end", low):
            return
    num, text, percent = _to_float(value)
    robust = bool(ROBUST_KEY_RE.search(key))
    ddof = rules.std_ddof(key) if canonical == "std" else None
    existing = bundle.by_canonical.get(canonical)
    if canonical in bundle.by_canonical and not allow_override:
        return
    if canonical in bundle.by_canonical and source == "stdout":
        return  # RESULT_JSON 优先
    if existing is not None and source == "result_json":
        # 同一个指标的普通口径与稳健口径（beta_t 与 beta_t_hc1）同时出现时，
        # 保留普通口径：独立重算用的是经典标准误，拿稳健口径去比会产生假的“不一致”。
        if existing.robust and not robust:
            pass  # 用普通口径覆盖稳健口径
        elif existing.robust == robust and existing.ddof is None and ddof is not None:
            pass  # 标准差：键名写了口径（std_sample）的优先于没写口径的（std）
        elif existing.robust == robust:
            return  # 同等口径保留先出现的
        else:
            return
    mv = MetricValue(canonical=canonical, raw_key=key, value=num, source=source, text=text,
                     percent=percent, robust=robust, ddof=ddof)
    bundle.metrics[key] = mv
    bundle.by_canonical[canonical] = mv


def check_metrics(
    reqs,
    bundle: MetricsBundle,
    *,
    stdout: str = "",
    conclusion: str = "",
) -> list[Check]:
    checks: list[Check] = []

    if not bundle.has_any:
        reason = bundle.result_json_error or "没有 RESULT_JSON，也没有可解析的 `名称: 数值` 输出"
        checks.append(
            Check(
                category=CAT_METRIC,
                name="结构化结果输出",
                status=STATUS_UNVERIFIABLE,
                expected="脚本末尾输出 RESULT_JSON 行",
                actual=reason,
                message="没有可核对的结构化指标",
                fatal=False,
            )
        )

    if not reqs.metrics:
        checks.append(
            Check(
                category=CAT_METRIC,
                name="题目是否点名指标",
                status=STATUS_UNVERIFIABLE,
                expected="题目里明确要求输出某些统计指标",
                actual="题目没有点名具体指标，A12 不擅自补充要求",
                message="没有显式指标要求，只能检查执行结果与数据一致性",
                fatal=False,
            )
        )
        return checks

    text = rules.normalize((stdout or "") + "\n" + (conclusion or bundle.conclusion or ""))
    conclusion_text = conclusion or bundle.conclusion or ""
    for key in reqs.metrics:
        spec = rules.METRIC_CATALOG[key]
        mv = bundle.get(key)
        if mv is None:
            # 有些脚本把 hausman_p/hausman_stat 写成 JSON null；解析器会直接
            # 丢掉这个键，bundle.get 返回 None。若结论明确说明“协方差差非正定、
            # Hausman 不可靠”，这同样是正确交付，不能当作“没有计算”。
            if key in {"hausman_p", "hausman_stat"} and re.search(
                r"不可靠|非正定|无法计算|不能计算|协方差差", conclusion_text, re.IGNORECASE
            ):
                checks.append(
                    Check(
                        category=CAT_METRIC,
                        name=f"指标说明：{spec.label}",
                        status=STATUS_PASSED,
                        expected="协方差差非正定时明确说明 Hausman 不可靠",
                        actual="结构化结果为 null，结论已说明不可靠/非正定",
                        evidence=conclusion_text[:160],
                    )
                )
                continue
            mention = bool(re.search("|".join(spec.patterns), text, flags=re.IGNORECASE)) if spec.patterns else False
            checks.append(
                Check(
                    category=CAT_METRIC,
                    name=f"指标存在：{spec.label}",
                    status=STATUS_FAILED,
                    expected=f"实际输出 {spec.label}（{key}）的数值",
                    actual=(
                        "只在文字说明里提到，没有可解析的数值"
                        if mention
                        else f"没有输出。已解析到的指标：{bundle.keys_text()}"
                    ),
                    evidence=f"题目要求：{spec.label}；数据来源：RESULT_JSON / stdout",
                    message=f"用户要求的 {spec.label} 没有真实计算结果",
                )
            )
            continue

        # 有值：先看数值有效性
        if mv.value is None:
            # Hausman 在协方差差非正定时统计量/p 值本来就不可计算；题目明确
            # 允许“报告不可靠”而不是硬算。此时 None + 文字说明是正确交付。
            if key in {"hausman_p", "hausman_stat"} and re.search(
                r"不可靠|非正定|无法计算|不能计算|协方差差", conclusion_text, re.IGNORECASE
            ):
                checks.append(
                    Check(
                        category=CAT_METRIC,
                        name=f"指标说明：{spec.label}",
                        status=STATUS_PASSED,
                        expected="协方差差非正定时明确说明 Hausman 不可靠",
                        actual=f"输出为 {mv.text or 'None'}，结论已说明不可靠/非正定",
                        evidence=conclusion_text[:160],
                    )
                )
                continue
            checks.append(
                Check(
                    category=CAT_METRIC,
                    name=f"指标有效：{spec.label}",
                    status=STATUS_FAILED,
                    expected="指标应为数值",
                    actual=f"实际输出为「{mv.text or mv.raw_key}」，不是数值",
                    evidence=f"来源 {mv.source}，键名 {mv.raw_key}",
                    message=f"{spec.label} 不是可用的数值结果",
                )
            )
            continue

        value = float(mv.value)
        if mv.percent:
            value = value / 100.0
        if not math.isfinite(value):
            checks.append(
                Check(
                    category=CAT_METRIC,
                    name=f"指标有效：{spec.label}",
                    status=STATUS_FAILED,
                    expected="有限数值（不是 NaN / inf）",
                    actual=f"实际值 {mv.text or value}",
                    evidence=f"来源 {mv.source}",
                    message=f"{spec.label} 为 NaN / inf，计算无效",
                )
            )
            continue

        note = ""
        adjusted = value
        if key == "max_drawdown" and value > 0 and value <= 1:
            adjusted = -value
            note = "按正数幅度上报，已按负值口径核对"
        if key == "win_rate" and 1 < value <= 100:
            adjusted = value / 100.0
            note = "按百分数上报，已换算为比例"
        # 年化收益/波动/跟踪误差常以“百分数点”上报（13.9437 表示 13.94%）。
        # 题目用 % 口径时，按 1 为界换算后再做量域检查；保留原值用于展示。
        if key in {"annual_vol", "annual_return", "tracking_error"} and 1 < value <= 100 and (
            "%" in (reqs.combined_text or "") or "百分" in (reqs.combined_text or "")
        ):
            adjusted = value / 100.0
            note = (note + "；" if note else "") + "按百分数点上报，已换算为比例"

        # 标准差要保留计算口径：样本（ddof=1）与总体（ddof=0）数值不同，不能混为一谈
        ddof_mismatch = ""
        if key == "std":
            ddof_note = rules.std_ddof_label(mv.ddof)
            note = (note + "；" if note else "") + f"口径：{ddof_note}"
            want = getattr(reqs, "std_ddof", None)
            if want is not None and mv.ddof is not None and mv.ddof != want:
                ddof_mismatch = (
                    f"题目要求{rules.std_ddof_label(want)}，实际按{rules.std_ddof_label(mv.ddof)}计算"
                    f"（键名 {mv.raw_key}），两种口径数值不同"
                )

        violation = spec.constraint_violation(adjusted)
        if violation:
            checks.append(
                Check(
                    category=CAT_METRIC,
                    name=f"指标有效：{spec.label}",
                    status=STATUS_FAILED,
                    expected=f"{spec.label} 满足数学约束",
                    actual=f"实际值 {mv.text or value}：{violation}",
                    evidence=f"来源 {mv.source}，键名 {mv.raw_key}",
                    message=f"{spec.label} 取值不合理",
                )
            )
        elif ddof_mismatch:
            checks.append(
                Check(
                    category=CAT_METRIC,
                    name=f"指标口径：{spec.label}",
                    status=STATUS_PARTIAL,
                    expected=rules.std_ddof_label(getattr(reqs, "std_ddof", None)),
                    actual=f"{mv.raw_key} = {mv.text or value}；{ddof_mismatch}",
                    evidence=f"来源 {mv.source}；{note}",
                    message=ddof_mismatch + "，按口径不符记为部分通过",
                    fatal=False,
                )
            )
        else:
            checks.append(
                Check(
                    category=CAT_METRIC,
                    name=f"指标存在：{spec.label}",
                    status=STATUS_PASSED,
                    expected=f"实际输出 {spec.label} 的数值",
                    actual=f"{mv.raw_key} = {mv.text or value}" + (f"（{note}）" if note else ""),
                    evidence=f"来源 {mv.source}" + (f"；{note}" if note else ""),
                )
            )

    return checks


def metrics_for_consistency(bundle: MetricsBundle) -> dict[str, float]:
    """给内部一致性检查用的规范值（百分数已换算）。"""
    out: dict[str, float] = {}
    for key, mv in bundle.by_canonical.items():
        if mv.value is None:
            continue
        value = float(mv.value)
        if mv.percent:
            value /= 100.0
        if key == "max_drawdown" and value > 0 and value <= 1:
            value = -value
        if key == "win_rate" and 1 < value <= 100:
            value /= 100.0
        out[key] = value
    return out


def aggregate_canonical_keys(bundle: MetricsBundle) -> set[str]:
    """返回来自“跨模型/跨组汇总”的指标键（mean_beta、avg_r2 等）。

    这类值是多个回归结果的平均，不能再套用单模型定义式
    t = beta/se、R² = t²/(t²+df) 做内部一致性检查，否则会把
    “逐股票逐月回归后再平均”的正常结果误判成不自洽。
    """
    keys: set[str] = set()
    for key, mv in bundle.by_canonical.items():
        raw = (mv.raw_key or "").strip().lower()
        if re.match(
            r"^(mean|avg|average|median|pooled|overall|cross|ls|d1|d10|long|short|"
            r"beta_3f|se_beta_3f|t_beta_3f|p_beta_3f|beta_5f|se_beta_5f|t_beta_5f|p_beta_5f|"
            r"alpha_3f|alpha_5f|capm)_",
            raw,
        ):
            keys.add(key)
    return keys


