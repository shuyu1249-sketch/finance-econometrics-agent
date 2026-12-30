"""A12 校验规则目录（**纯数据 + 纯函数，不依赖数据库和模型**）。

这里放三样东西：
1. 指标目录（中文/英文字段名、可检查的数学约束、能否独立重算）；
2. 任务族识别（CAPM / 因子模型 / 面板 / 时间序列 / 组合绩效 / 描述统计 / 事件研究 / 通用）；
3. 数值容差与比较函数。

设计原则（对应需求书“不得随意编造合理范围或统计检验阈值”）：
- 约束只用**数学上必然成立**的条件：p 值 ∈ [0,1]、R² ∈ [0,1]、标准误 > 0、相关系数 ∈ [-1,1]、
  样本量 > 0。不做“beta 应该在 0.5~2 之间”这类臆断；
- 检验阈值（0.05 之类）不参与判定，只作为是否存在“检验结论”的文字证据；
- 比较容差按指标类型分开设置，不共用一个随手定的数。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


# --------------------------------------------------------------------------
# 容差
# --------------------------------------------------------------------------
@dataclass
class Tolerances:
    """数值比较容差（可按指标类型调整，也可由配置覆盖）。"""

    coef_rel: float = 0.01      # 回归系数/alpha/beta：相对误差 1%
    # 绝对误差兜底：收益率量级的系数常按 4 位小数上报（alpha=-0.0002 vs -0.000206），
    # 这时相对误差会被放大成 3% 以上，纯相对比较会把正常结果判错。
    # 1e-4 相当于 1 个基点，只用于“系数本身量级极小”的场景。
    coef_abs: float = 1e-4
    stat_rel: float = 0.05      # t / F 统计量：相对误差 5%（标准误口径常有差异）
    p_abs: float = 0.01         # p 值：绝对误差 0.01
    fit_abs: float = 0.01       # R² / 调整 R²：绝对误差 0.01
    desc_rel: float = 0.01      # 均值/标准差等描述统计：相对误差 1%
    risk_rel: float = 0.05      # 年化收益/波动/夏普等：相对误差 5%（年化口径差异大）

    @property
    def slight_factor(self) -> float:
        """超差但不大（<= 2 倍容差）时判 partial 而不是 failed。"""
        return 2.0


DEFAULT_TOL = Tolerances()


# --------------------------------------------------------------------------
# 指标目录
# --------------------------------------------------------------------------
@dataclass
class MetricSpec:
    key: str
    label: str
    kind: str                       # coef / stat / pvalue / fit / desc / risk / test / count
    keys: tuple[str, ...] = ()      # RESULT_JSON / stdout 里可能出现的键名（小写）
    patterns: tuple[str, ...] = ()  # 题目文本里的说法（正则，忽略大小写）
    lo: float | None = None         # 数学约束下界（含）
    hi: float | None = None         # 数学约束上界（含）
    strictly_positive: bool = False
    integer: bool = False
    independent: bool = False       # 能否用原始数据独立重算
    note: str = ""

    def constraint_violation(self, value: float) -> str:
        """返回违反约束的说明；空字符串表示通过。只做数学上必然成立的检查。"""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "不是数值"
        if not math.isfinite(float(value)):
            return "不是有限数值（NaN / inf）"
        v = float(value)
        if self.strictly_positive and v <= 0:
            return f"必须为正数，实际 {v:g}"
        if self.lo is not None and v < self.lo - 1e-12:
            return f"下界应为 {self.lo:g}，实际 {v:g}"
        if self.hi is not None and v > self.hi + 1e-12:
            return f"上界应为 {self.hi:g}，实际 {v:g}"
        if self.integer and abs(v - round(v)) > 1e-9:
            return f"应为整数，实际 {v:g}"
        return ""


def _m(key: str, label: str, kind: str, keys: tuple[str, ...], patterns: tuple[str, ...], **kw) -> MetricSpec:
    return MetricSpec(key=key, label=label, kind=kind, keys=keys, patterns=patterns, **kw)


METRIC_CATALOG: dict[str, MetricSpec] = {
    # ---- 回归系数 ----
    "alpha": _m("alpha", "Alpha（截距/超额收益）", "coef",
                ("alpha", "α", "jensen_alpha", "intercept_alpha"),
                (r"\balpha\b", r"阿尔法", r"α"), independent=True),
    "beta": _m("beta", "Beta（斜率/市场暴露）", "coef",
               ("beta", "β", "market_beta", "mkt_beta", "slope"),
               (r"\bbeta\b", r"贝塔", r"β", r"(?<!相关)(?<!变异)(?<!决定)(?<!拟合)系数"), independent=True),
    "se_beta": _m("se_beta", "Beta 标准误", "coef",
                  ("se_beta", "std_err_beta", "se", "std_err"),
                  (r"(beta|β|系数|coef)[^。；\n]{0,24}(标准误|std\.?\s*err)",
                   r"(标准误|std\.?\s*err)[^。；\n]{0,16}(beta|β|系数|coef)"),
                  strictly_positive=True, independent=True),
    "t_beta": _m("t_beta", "Beta 的 t 统计量", "stat",
                 ("t_beta", "tstat_beta", "t_stat", "t_statistic", "tvalue", "t_value"),
                 (r"(beta|β|系数|coef)[^。；\n]{0,24}(t\s*(统计量|值)|t-stat)",
                  r"t\s*(统计量|值)[^。；\n]{0,16}(beta|β|系数|coef)"),
                 independent=True),
    "p_beta": _m("p_beta", "Beta 的 p 值", "pvalue",
                 ("p_beta", "pvalue", "p_value", "pval", "p"),
                 (r"(beta|β|系数|coef)[^。；\n]{0,24}p\s*(值|value)",
                  r"p\s*(值|value)[^。；\n]{0,16}(beta|β|系数|coef)"),
                 lo=0.0, hi=1.0, independent=True),
    # alpha 的 se / t / p：题目一般不会单独点名，但结果里一旦上报，
    # 就能用来做 t(alpha)=alpha/se(alpha) 与 p 值的一致性检查，所以登记进目录（patterns 为空，不被当成要求）
    "se_alpha": _m("se_alpha", "Alpha 标准误", "coef",
                   ("se_alpha", "alpha_se", "alpha_std_err", "std_err_alpha"),
                   (), strictly_positive=True),
    "t_alpha": _m("t_alpha", "Alpha 的 t 统计量", "stat",
                  ("t_alpha", "alpha_t", "alpha_tstat", "tstat_alpha"),
                  ()),
    "p_alpha": _m("p_alpha", "Alpha 的 p 值", "pvalue",
                  ("p_alpha", "alpha_p", "alpha_pvalue", "pvalue_alpha"),
                  (), lo=0.0, hi=1.0),
    "r2": _m("r2", "R²（拟合优度）", "fit",
             ("r2", "r_squared", "rsq", "r^2", "r²", "r方"),
             (r"\br\s*2\b", r"r\s*²", r"r\s*平方", r"拟合优度"), lo=0.0, hi=1.0, independent=True),
    "adj_r2": _m("adj_r2", "调整 R²", "fit",
                 ("adj_r2", "adjusted_r2", "adj_rsq", "r2_adj"),
                 (r"调整(后)?\s*r\s*(2|²)",), lo=-0.5, hi=1.0, independent=True),
    "f_stat": _m("f_stat", "F 统计量", "stat",
                 ("f_stat", "fstat", "f_value", "f"),
                 (r"\bf\s*(统计量|值|stat)",), lo=0.0, independent=True),
    # ---- 预测误差 ----
    "rmse": _m("rmse", "均方根误差 RMSE", "forecast",
               ("rmse", "rmse_test", "oos_rmse", "rmse_log", "rmse_price"),
               (r"\bRMSE\b",), lo=0.0),
    "mae": _m("mae", "平均绝对误差 MAE", "forecast",
              ("mae", "mae_test", "oos_mae", "mae_log", "mae_price"),
              (r"\bMAE\b",), lo=0.0),
    "mape": _m("mape", "平均绝对百分比误差 MAPE", "forecast",
               ("mape", "mape_pct", "mape_price_pct"),
               (r"\bMAPE\b",), lo=0.0),
    # ---- 检验 ----
    "dw": _m("dw", "Durbin-Watson 统计量", "test",
             ("dw", "durbin_watson", "durbinwatson"),
             (r"durbin[\s\-]*watson", r"\bdw\b"), lo=0.0, hi=4.0),
    "jb_p": _m("jb_p", "Jarque-Bera 检验 p 值", "pvalue",
               ("jb_p", "jb_pvalue", "jarque_bera_p", "jb", "jb_p_log", "jb_p_simple", "jb_p_ret"),
               (r"jarque[\s\-]*bera", r"\bjb\b"), lo=0.0, hi=1.0),
    "adf_p": _m("adf_p", "ADF 单位根检验 p 值", "pvalue",
                ("adf_p", "adf_pvalue", "adf", "adf_p_logp", "adf_p_ret", "adf_p_dlogp"),
                (r"\badf\b", r"单位根"), lo=0.0, hi=1.0),
    "adf_stat": _m("adf_stat", "ADF 单位根检验统计量", "stat",
                   ("adf_stat", "adf_statistic", "adf_t", "adf_stat_logp", "adf_stat_dlogp"),
                   (r"adf[^。；\n]{0,12}统计量",), independent=False),
    "coint_p": _m("coint_p", "协整检验 p 值", "pvalue",
                  ("coint_p", "coint_pvalue", "cointegration_p", "eg_p", "eg_pvalue",
                   "engle_granger_p", "engle_granger_pvalue"),
                  (r"协整\s*(检验|关系检验)", r"cointegration\s*(test|rank)",
                   r"engle[\s\-]*granger"), lo=0.0, hi=1.0),
    "hausman_p": _m("hausman_p", "Hausman 检验 p 值", "pvalue",
                    ("hausman_p", "hausman_pvalue", "hausman"),
                    (r"hausman",), lo=0.0, hi=1.0),
    "grs_p": _m("grs_p", "GRS 检验 p 值", "pvalue",
                ("grs_p", "grs_pvalue", "grs"),
                (r"\bgrs\b",), lo=0.0, hi=1.0),
    "bp_p": _m("bp_p", "Breusch-Pagan 检验 p 值", "pvalue",
               ("bp_p", "bp_pvalue", "breusch_pagan_p"),
               # 不再用裸 `\bbp\b`：题面里的 1bp=0.0001（基点）会被误认成 BP 检验。
               (r"breusch[\s\-]*pagan",), lo=0.0, hi=1.0),
    "bg_p": _m("bg_p", "Breusch-Godfrey 检验 p 值", "pvalue",
               ("bg_p", "bg_pvalue", "breusch_godfrey_p"),
               (r"breusch[\s\-]*godfrey", r"\bbg\b"), lo=0.0, hi=1.0),
    "white_p": _m("white_p", "White 异方差检验 p 值", "pvalue",
                  ("white_p", "white_pvalue"),
                  (r"\bwhite\b",), lo=0.0, hi=1.0),
    "reset_p": _m("reset_p", "Ramsey RESET 检验 p 值", "pvalue",
                  ("reset_p", "reset_pvalue", "ramsey_p"),
                  (r"\breset\b", r"ramsey"), lo=0.0, hi=1.0),
    # ---- 因子模型 ----
    "smb": _m("smb", "SMB 因子载荷/收益", "coef",
              ("smb", "beta_smb", "smb_beta"),
              (r"\bsmb\b", r"规模因子"), independent=True),
    "hml": _m("hml", "HML 因子载荷/收益", "coef",
              ("hml", "beta_hml", "hml_beta"),
              (r"\bhml\b", r"价值因子"), independent=True),
    "mom": _m("mom", "动量因子载荷/收益", "coef",
              ("mom", "umd", "beta_mom", "mom_beta"),
              (r"\bmom\b", r"\bumd\b", r"动量因子"), independent=True),
    # ---- 描述统计 ----
    "mean": _m("mean", "均值", "desc", ("mean", "avg", "均值"), (r"均值", r"平均值"), independent=True),
    # 标准差：真实模型（DeepSeek/Kimi/豆包）实测会写成 std_sample / sample_std / stdev /
    # standard_deviation 等，修 P1-2 前全部认不出，导致“用户要的标准差被判定没算出来”。
    # 同时登记总体口径（std_pop / pstdev），口径由 std_ddof() 单独判定，不把两种口径混为一谈。
    "std": _m("std", "标准差", "desc",
              ("std", "stddev", "std_dev", "sd", "stdev", "standard_deviation",
               "std_sample", "sample_std", "sample_sd", "sd_sample", "std_sample_ddof1",
               "std_pop", "std_population", "population_std", "pstdev", "sd_pop",
               "std_ddof0", "std_ddof1"),
              (r"标准差", r"standard\s*deviation"), lo=0.0, independent=True,
              note="同时认样本（ddof=1）与总体（ddof=0）口径，实际口径记录在 MetricValue.ddof"),
    "median": _m("median", "中位数", "desc", ("median", "中位数"), (r"中位数",), independent=True),
    "min": _m("min", "最小值", "desc", ("min", "最小值"), (r"最小值",), independent=True),
    "max": _m("max", "最大值", "desc", ("max", "最大值"), (r"最大值",), independent=True),
    "quantile": _m("quantile", "分位数", "desc",
                   ("q05", "q5", "q95", "q01", "q99", "p05", "p5", "p95", "p01", "p99",
                    "q25", "q75", "quantile", "percentile", "分位数"),
                   (r"分位数", r"\d+\s*%\s*分位", r"\b(?:p|q)\s*(?:1|5|25|50|75|95|99)\b"),
                   independent=True),
    "corr": _m("corr", "相关系数", "desc", ("corr", "correlation", "相关系数"),
               (r"相关系数", r"相关性"), lo=-1.0, hi=1.0, independent=True),
    "sample_size": _m("sample_size", "样本量", "count",
                      ("sample_size", "nobs", "n_obs", "n", "样本量", "obs"),
                      (r"样本量", r"观测(数|值)", r"样本数"), lo=1.0, integer=True, independent=True),
    # ---- 组合绩效 ----
    "annual_return": _m("annual_return", "年化收益率", "risk",
                        ("annual_return", "annualized_return", "cagr", "年化收益率"),
                        (r"年化(收益率|回报)",), independent=True,
                        note="年化口径依赖频率，独立重算需要题目或代码给出频率"),
    "annual_vol": _m("annual_vol", "年化波动率", "risk",
                     ("annual_vol", "annualized_volatility", "annual_volatility", "年化波动率"),
                     (r"年化(波动率|标准差|波动)",), lo=0.0, independent=True,
                     note="同上：缺少频率说明时只能做合理性检查"),
    "sharpe": _m("sharpe", "夏普比率", "risk",
                 ("sharpe", "sharpe_ratio", "夏普比率"), (r"夏普",), independent=True),
    "max_drawdown": _m("max_drawdown", "最大回撤", "risk",
                       ("max_drawdown", "mdd", "最大回撤"), (r"最大回撤",), lo=-1.0, hi=1.0,
                       independent=True, note="按负值口径检查；报正数幅度也算通过，会在证据里注明"),
    "turnover": _m("turnover", "换手率", "risk",
                   ("turnover", "turnover_rate", "换手率"),
                   (r"换手率(均值|平均|水平)", r"计算[^。；\n]{0,10}换手率"), lo=0.0),
    "win_rate": _m("win_rate", "胜率", "risk",
                   ("win_rate", "winrate", "胜率"), (r"胜率",), lo=0.0, hi=100.0),
    "info_ratio": _m("info_ratio", "信息比率", "risk",
                     ("info_ratio", "ir", "信息比率"), (r"信息比率",)),
    "tracking_error": _m("tracking_error", "跟踪误差", "risk",
                         ("tracking_error", "te", "跟踪误差", "tracking_error_annual",
                          "annual_tracking_error", "te_annual"),
                         (r"跟踪误差",), lo=0.0),
    # ---- 分类模型样本外评价 ----
    "auc": _m("auc", "AUC（ROC 曲线下面积）", "fit",
              ("auc", "roc_auc", "test_auc", "auc_test", "auc_mean", "auc_logit", "auc_probit"),
              (r"\bauc\b", r"roc\s*曲线下面积"), lo=0.0, hi=1.0, independent=False),
    "accuracy": _m("accuracy", "准确率", "fit",
                   ("accuracy", "acc", "test_acc", "acc_logit", "acc_probit"),
                   (r"准确率", r"\baccuracy\b"), lo=0.0, hi=1.0, independent=False),
}

# 键名 → 规范指标（同名冲突时以目录顺序为准，这里显式建反查表）
_KEY_INDEX: dict[str, str] = {}
for _key, _spec in METRIC_CATALOG.items():
    for _alias in _spec.keys:
        _KEY_INDEX.setdefault(_alias.lower(), _key)

# 题目里“明确要输出”的指标才查；这几个太泛的词不做要求识别，避免把普通叙述当成指标要求
_PATTERN_STOP = {"波动", "显著性", "相关性"}

_CJK = "\u4e00-\u9fff"


def normalize(text: str) -> str:
    """在中文与英文/数字之间补空格。

    中文题面常写「计算alpha」「和R2」，此时 `\\balpha\\b` 的 `\\b` 落在汉字与字母之间
    不算词边界（Unicode 下汉字也是 \\w），直接匹配会漏。补空格后用 \\b 才能稳定命中。
    """
    if not text:
        return ""
    out = re.sub(rf"([{_CJK}])([A-Za-z0-9])", r"\1 \2", text)
    out = re.sub(rf"([A-Za-z0-9])([{_CJK}])", r"\1 \2", out)
    return out


_SUFFIX_RE = re.compile(r"_(hc\d+|robust|nonrobust|ols|hac|white|cluster|clustered|bootstrap)$")
# 模型常把系数写在前面：beta_t / beta_p / alpha_se / beta_t_hc1
_SUBJECT_FIRST = re.compile(
    r"^(alpha|beta|smb|hml|mom|intercept)_(t|tstat|tvalue|p|pvalue|pval|se|stderr|std)$"
)
_SUBJECT_FIRST_KIND = {"t": "t", "tstat": "t", "tvalue": "t", "p": "p", "pvalue": "p",
                       "pval": "p", "se": "se", "stderr": "se", "std": "se"}

# 30 题实测中，模型会把模型名/口径写在键名后面（beta_mkt_ff3、alpha_capm、r2_3f），
# 也会把分组写在后面（mean_tech、sd_util）。下面这组是最小必要的组合键解析规则，
# 目的只是让“同一个指标的不同写法”能被认出来，不改变任何统计口径检查。
_MODEL_SUFFIXES = {
    "ff3", "ff5", "ff6", "capm", "3f", "5f", "6f", "carhart", "carhart4",
    "ols", "wls", "hc0", "hc1", "hc2", "hc3", "robust", "nonrobust", "hac",
    "white", "cluster", "clustered", "bootstrap", "newy", "newey", "neweywest",
    "model1", "model2", "m1", "m2",
    # 2026-12 定向修复：GARCH/VAR/常数项后缀。Q030 的 se_alpha_const
    # 就是因为 const 没被剥离，被误当成 beta 的标准误，进而误报 t(beta) 不自洽。
    "garch", "gjr", "gjr_garch", "egarch", "arch", "var", "const",
    "intercept", "mean_eq", "mean", "vol_eq", "lag1", "diff", "level",
}
_KIND_ALIASES = {
    "se": "se", "stderr": "se", "std_err": "se", "std": "se",
    "t": "t", "tstat": "t", "tvalue": "t", "t_stat": "t",
    "p": "p", "pvalue": "p", "pval": "p", "p_value": "p",
    "coef": "beta", "coefficient": "beta", "estimate": "beta",
}
_SUBJECT_ALIASES = {"intercept": "alpha", "alpha": "alpha", "mu": "alpha", "beta": "beta",
                    "smb": "smb", "hml": "hml", "mom": "mom"}


def _canonical(kind: str, subject: str) -> str:
    subject = _SUBJECT_ALIASES.get(subject, subject)
    canonical = f"{kind}_{subject}"
    return canonical if canonical in METRIC_CATALOG else ""


def match_key(raw: str) -> str:
    """把 RESULT_JSON / stdout 里的键名映射成规范指标名；认不出返回空串。"""
    if not raw:
        return ""
    low = str(raw).strip().lower()
    low = re.sub(r"[\s\-]+", "_", low)
    # 相关系数最高/最低“行业对”的键存的是配对名称，不是系数数值。
    if re.match(r"^(corr|correlation|max_corr|min_corr).*(pair|pair_name)$", low) or low in {
        "corr_max_pair", "corr_min_pair", "max_corr_pair", "min_corr_pair",
    }:
        return ""
    # GARCH 的 omega/gamma/aic/bic 是波动率方程参数或信息准则，不是回归 beta 的标准误。
    # 旧规则把 se_omega 当成 se_beta，导致 Q030 用 mu 的 se/t 去核对 beta，误报不自洽。
    if re.match(r"^(omega|gamma|aic|bic|loglik|half_life|long_run_(var|vol)|alpha_plus_beta)$", low):
        return ""
    if re.match(r"^(se|t|p)_(omega|gamma)$", low):
        return ""
    # 波动率方程的 alpha/beta/gamma 是 GARCH 参数，但 p 值同样要核对；
    # egarch_beta_p / garch_beta_t 等显式前缀键不要落空。
    m = re.match(r"^(garch|egarch|gjr_garch|gjr)_(alpha|beta|gamma)_(se|stderr|t|p|pvalue)$", low)
    if m:
        kind = {"se": "se", "stderr": "se", "t": "t", "p": "p", "pvalue": "p"}[m.group(3)]
        return f"{kind}_{m.group(2)}"
    m = re.match(r"^(garch|egarch|gjr_garch|gjr)_(alpha|beta|gamma)$", low)
    if m:
        return "alpha" if m.group(2) == "alpha" else m.group(2)
    # PSM 的 ATT 标准误/t/p 不是回归系数 beta；Q017 曾用 ATT 的 t=-4.28 去核对 logit 的 beta。
    if re.match(r"^(se|t|p)_att$", low) or low in {"t_ls", "se_ls", "p_ls"}:
        return ""
    if low == "mean_ls":
        return "mom"
    # Q022 组合绩效的键名：mean_long_short / t_long_short / ann_vol_long_short 等。
    # 这些是“多空组合”的绩效统计，不是回归系数；尤其 t_long_short 不能被通用
    # 的“t_ 开头”规则误认成 t_beta，否则会拿组合 t 值去和别的回归 p 值做一致性检查。
    if low in {"mean_long_short", "long_short_mean", "ls_mean", "ls_mean_monthly"}:
        return "mom"
    if low in {"max_drawdown_long_short", "ls_max_dd", "ls_max_drawdown"}:
        return "max_drawdown"
    if low in {"ann_vol_long_short", "ls_ann_vol", "ls_annual_vol"}:
        return "annual_vol"
    if low in {"sharpe_long_short", "ls_sharpe", "ls_sharpe_ratio"}:
        return "sharpe"
    if low in {"win_rate_long_short", "ls_win_rate", "ls_winrate"}:
        return "win_rate"
    if re.match(r"^(t|p|se)_(long_short|ls|d1|d10|cum_long_short)(_|$)", low):
        return ""
    # Q026 的 ADF 结果把序列名写在后面：p_value_lnP / p_value_dlnP。
    if re.match(r"^(p_value|pvalue|p_val)_(lnp|dlnp|.*adf.*)$", low):
        return "adf_p"
    # beta_alpha / se_beta_alpha：Q011 把三因子截距写成“beta_alpha”，
    # 它仍然是 alpha（截距），不是解释变量的 beta。旧规则映射成 beta 后，
    # 又用 CAPM 的 t_alpha_capm 去核对，误报 t(alpha) 偏差 299%。
    # se_mu_garch / t_mu_garch / p_mu_garch：GARCH 均值方程的截距统计量。
    # 旧规则落到后面的“se_→se_beta”兜底，把均值截距的 se/t 当成波动率 β 的统计量。
    if re.match(r"^(se|t|p)_(alpha|beta)(?:_(?:nw|hc1|hc0|robust|ols|capm|ff3|3f|5f))+$", low):
        kind, subject = low.split("_", 1)[0], low.split("_")[1]
        return f"{kind}_{subject}"
    if re.match(r"^(se|t|p)_mu(?:_|$)", low):
        return f"{low.split('_', 1)[0]}_alpha"
    if re.match(r"^(alpha|beta|coef|coefficient|estimate)_alpha$", low):
        return "alpha"
    if re.match(r"^(se|t|p)_(beta|coef|coefficient|estimate)_alpha$", low):
        return f"{low.split('_', 1)[0]}_alpha"
    # 先判断常数项：const 在 _MODEL_SUFFIXES 里会被剥掉，剥完就丢掉了“这是 alpha”的信息。
    if low.endswith("_const") or low.endswith("_intercept"):
        head = low.rsplit("_", 1)[0]
        ht = [t for t in head.split("_") if t]
        if ht and ht[0] in {"se", "t", "p"}:
            return f"{ht[0]}_alpha"
        if ht and ht[0] in {"alpha", "beta", "coef", "coefficient", "estimate"}:
            return "alpha"
    while _SUFFIX_RE.search(low):
        low = _SUFFIX_RE.sub("", low)
    # const_mean / se_const_mean：GARCH/均值方程的常数项，不管后面跟什么模型后缀，
    # 都要在剥离后缀前先认成 alpha，否则 const 被当后缀剥掉后整键消失。
    if re.match(r"^(const|intercept)(?:_|$)", low):
        return "alpha"
    if re.match(r"^(se|t|p)_(const|intercept)(?:_|$)", low):
        return f"{low.split('_', 1)[0]}_alpha"
    if low in _KEY_INDEX:
        return _KEY_INDEX[low]
    m = _SUBJECT_FIRST.match(low)
    if m:
        subject = "alpha" if m.group(1) == "intercept" else m.group(1)
        canonical = f"{_SUBJECT_FIRST_KIND[m.group(2)]}_{subject}"
        if canonical in METRIC_CATALOG:
            return canonical
    squeezed = low.replace("_", "")
    for alias, key in _KEY_INDEX.items():
        if alias.replace("_", "") == squeezed:
            return key

    # 2SLS/OLS 对照：iv_beta_div / ols_se_beta_div / first_stage_partial_F
    m = re.match(r"^(iv|ols|2sls)_(se_|t_|p_)?beta(_|$)", low)
    if m:
        kind = m.group(2) or ""
        return (kind + "beta") if (kind + "beta") in METRIC_CATALOG else "beta"
    if "partial_f" in low or re.match(r"^first_stage_f", low):
        return "f_stat"
    if re.match(r"^(iv|ols|2sls)_r2$", low) or re.match(r"^first_stage_r2$", low):
        return "r2"

    # ---- 组合键：模型后缀 / 分组后缀 ----
    tokens = [t for t in low.split("_") if t]
    while tokens and tokens[-1] in _MODEL_SUFFIXES:
        tokens.pop()
    if not tokens:
        return ""
    base = "_".join(tokens)
    if base in _KEY_INDEX:
        return _KEY_INDEX[base]

    first = tokens[0]
    second = tokens[1] if len(tokens) >= 2 else ""

    # se_beta_const / t_beta_const 是“常数项（alpha）的标准误/t 值”，
    # 旧规则按 beta 处理，Q011 因此拿 alpha 的 t 去核对 beta，误报 100% 偏差。
    if "const" in tokens or "intercept" in tokens:
        if first in {"se", "t", "p"}:
            return f"{first}_alpha"
        if first in {"alpha", "coef", "estimate", "beta"}:
            return "alpha"

    # beta_3f_SMB / se_beta_3f_SMB / p_beta_capm_Mkt_RF：
    # 模型把“模型名”插在指标与变量之间，旧规则只认 beta_mkt，识别不到因子列。
    factor_m = re.match(r"^(alpha|beta|se|t|p|coef|estimate)_(?:[a-z0-9]+_)*(smb|hml|mom|mkt_rf|mkt|market)$", low)
    if factor_m:
        head, factor = factor_m.group(1), factor_m.group(2)
        if head in {"alpha", "beta", "coef", "estimate"}:
            return factor if factor in METRIC_CATALOG else "beta"
        kind = {"se": "se_beta", "t": "t_beta", "p": "p_beta"}[head]
        return kind

    # Granger 的 p/F 是“检验统计量”，不是回归系数的 p/se/t；
    # Q028 曾把 p_bond_to_stock=0.3869 当成 p_beta，与 VAR 常数的 t=0.2999 硬比而误报。
    if re.match(r"^(p|se|t)_.*_to_(stock|bond|market|return)", low) or low.startswith("granger_p"):
        return ""
    if re.match(r"^f_.*_to_(stock|bond|market|return)", low) or low.startswith("granger_f"):
        return "f_stat"
    if re.match(r"^adf_(p|pvalue|p_value)(_|$)", low):
        return "adf_p"
    if re.match(r"^(coint|cointegration)_(p|pvalue|p_value)(_|$)", low):
        return "coint_p"
    # granger_f_bond_to_stock / granger_p_...：Granger 因果的 F 与 p
    if re.match(r"^granger_f(_|$)", low):
        return "f_stat"
    if re.match(r"^granger_p(_|$)", low):
        return "p_beta"
    # 第一阶段回归的系数/R² 是工具变量方程，不是题目要报告的 β 与 2SLS R²。
    if re.match(r"^first_stage_(beta|se|t|p|r2)(_|$)", low):
        return ""
    if re.match(r"^beta_(2sls|ols|iv)$", low) or re.match(r"^beta_(2sls|ols|iv)_", low):
        return "beta"
    if re.match(r"^(arch_lm\d*|aux|auxiliary|first_stage|second_stage)_r2$", low):
        return "r2"

    # coef_fe_ln_ME / se_fe_ln_ME / t_twfe_BM：回归表的“按模型+变量”键。
    # 这类键不写 beta 字样，但语义就是系数/标准误/t/p。
    if first in {"coef", "coefficient", "estimate"}:
        return "beta"
    if first in {"se", "stderr", "std_err"}:
        return "se_beta"
    if first in {"t", "tstat", "tvalue", "t_stat"}:
        return "t_beta"
    if first in {"p", "pvalue", "pval", "p_value"}:
        return "p_beta"

    # se_beta_mkt / t_beta_ff3 / p_alpha_capm
    if first in _KIND_ALIASES and second in _SUBJECT_ALIASES:
        canonical = _canonical(_KIND_ALIASES[first], second)
        if canonical:
            return canonical

    # beta_mkt / alpha_ff3 / beta_smb / smb_ff3
    if first in _SUBJECT_ALIASES:
        subject = _SUBJECT_ALIASES[first]
        if second in _KIND_ALIASES:
            canonical = _canonical(_KIND_ALIASES[second], subject)
            if canonical:
                return canonical
        # beta_smb / beta_hml / beta_mom 是因子载荷，归到对应因子指标
        if subject == "beta" and second in {"smb", "hml", "mom"}:
            return second
        if subject in {"alpha", "beta", "smb", "hml", "mom"}:
            return subject
    # market_beta / rp_beta_mkt 这类“修饰词在前”的写法
    if "beta" in tokens:
        return "beta"
    if "alpha" in tokens:
        return "alpha"

    # ---- 带分组的描述统计：mean_tech / sd_util / avg_corr / q25_group ----
    # mean_r2 / avg_r2：是“跨模型 R² 的均值”，规范指标仍是 R²；
    # 不能因为前缀 mean 就归成描述统计的均值。
    if first in {"mean", "avg", "average"} and second in _KEY_INDEX:
        cand = _KEY_INDEX[second]
        if cand in {"r2", "adj_r2", "corr", "f_stat", "t_beta", "p_beta", "se_beta"}:
            return cand
    if first in {"mean", "avg", "average"} and second in {"corr", "correlation", "corrcoef"}:
        return "corr"
    if first in {"mean", "avg", "average"}:
        return "mean"
    if first in {"std", "sd", "stdev", "stddev", "std_sample", "sample_std"}:
        return "std"
    if first in {"median", "med"}:
        return "median"
    if first in {"min", "minimum"}:
        return "min"
    if first in {"max", "maximum"} and second not in {"drawdown", "dd"}:
        return "max"
    if first in {"q25", "q75", "quantile", "p25", "p75", "percentile"}:
        return "quantile"
    if first in {"corr", "correlation", "corrcoef"}:
        return "corr"
    if first in {"nobs", "obs"} or (first == "n" and second in {"obs", "sample"}):
        return "sample_size"
    if first == "sample" and second in {"size", "n"}:
        return "sample_size"
    if first == "joint" and second == "f":
        return "f_stat"
    if first == "f" and second in {"stat", "statistic", "value"}:
        return "f_stat"

    # ---- 带后缀的复合指标：r2_ff3、max_drawdown_group、sharpe_tech ----
    for key in ("adj_r2", "max_drawdown", "annual_return", "annual_vol",
                "tracking_error", "info_ratio", "win_rate", "turnover"):
        if low == key or low.startswith(key + "_") or low.endswith("_" + key):
            return key
    # ls_ann_vol / d10_sharpe / ls_max_drawdown：组合前缀写在指标前面。
    # 必须在 `_max` 之前处理，否则 max_dd_ls 会被误当成普通“最大值”。
    _RISK_PREFIX = {
        "ann_vol": "annual_vol", "annual_vol": "annual_vol",
        "ann_ret": "annual_return", "ann_return": "annual_return", "annual_ret": "annual_return",
        "max_dd": "max_drawdown", "mdd": "max_drawdown", "max_drawdown": "max_drawdown",
        "sharpe": "sharpe", "win_rate": "win_rate", "winrate": "win_rate",
    }
    first_token = tokens[0] if tokens else ""
    for pref, canonical in _RISK_PREFIX.items():
        if low.startswith(pref + "_"):
            return canonical
    if first_token in _RISK_PREFIX:
        return _RISK_PREFIX[first_token]
    _RISK_SUFFIX = {
        "ann_vol": "annual_vol", "ann_ret": "annual_return", "ann_return": "annual_return",
        "annual_ret": "annual_return", "max_dd": "max_drawdown", "mdd": "max_drawdown",
        "winrate": "win_rate", "win_ratio": "win_rate",
    }
    tail = tokens[-1] if tokens else ""
    if tail in _RISK_SUFFIX:
        return _RISK_SUFFIX[tail]
    # ls_ann_vol / d10_ann_vol：前缀是组合分组，尾部是指标本身
    if low.endswith("_ann_vol") or low.endswith("_annual_vol"):
        return "annual_vol"
    if low.endswith("_sharpe"):
        return "sharpe"
    if low == "r2" or low.startswith("r2_") or low.startswith("rsq_") or low.endswith("_r2"):
        return "r2"
    # ARCH-LM 辅助回归的 R² 也是题目要求的“辅助回归 R²”（Q030）。
    if low.startswith(("arch_aux_r2", "arch_lm5_r2", "arch_lm_r2")):
        return "r2"
    # smd_before_max / smd_after_max：表格里的“最大值”汇总
    if low.endswith("_max") and "drawdown" not in low:
        return "max"
    return ""


# 标准差口径：ddof=1 样本、ddof=0 总体。键名里有明确说法才判定，判不出就返回 None。
_STD_POP_HINTS = ("population", "pstdev", "总体", "pop_std", "std_pop", "sd_pop",
                  "ddof0", "ddof_0", "_pop")
_STD_SAMPLE_HINTS = ("sample", "样本", "ddof1", "ddof_1")


def std_ddof(raw: str) -> int | None:
    """从键名判断标准差口径：1=样本（ddof=1），0=总体（ddof=0），None=未标注。"""
    low = str(raw or "").strip().lower()
    if not low:
        return None
    low = re.sub(r"[\s\-]+", "_", low)
    if any(h in low for h in _STD_POP_HINTS):
        return 0
    if any(h in low for h in _STD_SAMPLE_HINTS):
        return 1
    return None


def std_ddof_label(ddof: int | None) -> str:
    if ddof == 1:
        return "样本标准差（ddof=1）"
    if ddof == 0:
        return "总体标准差（ddof=0）"
    return "未标注口径"


def detect_metrics(text: str, *, limit: int = 20) -> list[str]:
    """从题目文本里识别用户**明确提到**的指标（去重、保持目录顺序）。"""
    if not text:
        return []
    text = normalize(text)
    # Q001 是“换手率字段的数据质量审计”，题面提到换手率是为了说明审计对象，
    # 不是要求输出一个换手率指标。数据审计类题目不把 turnover 当标量要求。
    audit_task = bool(re.search(r"数据质量|数据审计|字段(与|和)类型|缺失值审计|异常值审计", text))
    hits: list[str] = []
    for key, spec in METRIC_CATALOG.items():
        if key in hits:
            continue
        if key == "turnover" and audit_task:
            continue
        for pat in spec.patterns:
            try:
                if re.search(pat, text, flags=re.IGNORECASE):
                    hits.append(key)
                    break
            except re.error:  # pragma: no cover - 目录里的正则都是写死的
                continue
        if len(hits) >= limit:
            break
    # “波动率取样本标准差/一个标准差冲击”是口径或冲击单位，不是要求单独输出 std。
    # 只有题面确实要求“报告/输出/计算均值与标准差”时才把 std 当指标要求。
    if "std" in hits:
        mentions = [
            text[max(0, m.start() - 10):m.end() + 10]
            for m in re.finditer(r"标准差", text)
        ]
        output_req = re.search(
            r"(报告|输出|给出|列出|计算|统计|汇总)[^。；\n]{0,24}标准差"
            r"|标准差[^。；\n]{0,12}(为|是|约)",
            text,
        )
        definitional = bool(mentions) and all(
            re.search(r"冲击|口径|定义为|取|采用|使用|按|×|√|\*", s) for s in mentions
        )
        if definitional and not output_req:
            hits.remove("std")
    # 年化波动率已经是“标准差×√频率”的结果；题面只是在口径说明里写
    # “标准差×√12/√252”，不应再单独要求一个未年化的 std。
    if "std" in hits and "annual_vol" in hits and re.search(
        r"标准差[^。；\n]{0,12}(?:×|\*|x)\s*(?:√|sqrt|\\sqrt)", text, re.IGNORECASE
    ):
        hits.remove("std")
    return hits


# --------------------------------------------------------------------------
# 任务族
# --------------------------------------------------------------------------
@dataclass
class TaskFamily:
    key: str
    label: str
    patterns: tuple[str, ...]
    # 代码里应该能找到的实现痕迹（任一命中即认为“方法有落地证据”）
    code_evidence: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()


FAMILIES: tuple[TaskFamily, ...] = (
    TaskFamily(
        "capm", "CAPM / 单因子回归",
        (r"\bcapm\b", r"资本资产定价", r"单因子", r"市场模型"),
        (r"sm\.OLS", r"statsmodels", r"OLS\(", r"polyfit", r"lstsq", r"\.cov\(", r"np\.cov"),
        ("alpha", "beta", "t_beta", "p_beta", "r2"),
    ),
    TaskFamily(
        "factor_model", "多因子 / Fama-French 模型",
        (r"fama[\s\-]*french", r"三因子", r"五因子", r"\bsmb\b", r"\bhml\b", r"因子模型"),
        (r"sm\.OLS", r"OLS\(", r"PanelOLS", r"lstsq", r"np\.linalg",
         # SMB/HML 的“构造”题不需要跑回归：按市值/账面市值比分组再作差即可。
         r"groupby\(", r"quantile\(", r"median\(", r"pivot", r"sort_values\("),
        ("alpha", "beta", "smb", "hml"),
    ),
    TaskFamily(
        "panel", "面板数据模型",
        # “数据是面板”不等于“要做面板模型”：Q004/Q006/Q014 题面只是说样本是面板数据，
        # 实际做的是 t 检验/事件研究/2SLS。只有点名面板模型或固定/随机效应才算该任务族。
        (r"固定效应", r"随机效应", r"面板(数据)?模型", r"面板回归", r"hausman",
         r"panelols", r"聚类标准误"),
        (r"PanelOLS", r"PanelData", r"linearmodels", r"FixedEffect", r"entity_effects", r"set_index\(\s*\["),
        ("beta", "t_beta", "p_beta", "hausman_p"),
    ),
    TaskFamily(
        "timeseries", "时间序列分析",
        # 去掉泛化的“时间序列”“自相关”和 \bvar\b：Q020 只是画时间序列图，
        # Q044 只是滚动波动率，Q045 是历史模拟法 VaR（VaR 不是 VAR 模型）。
        (r"时间序列(分析|模型)", r"\badf\b", r"单位根", r"\bgarch\b",
         r"(?-i:\bVAR\b)", r"向量自回归", r"协整", r"\barima\b"),
        (r"adfuller", r"arch_model", r"VAR\(", r"coint", r"acf\(", r"statsmodels\.tsa",
         # 滚动波动率/波动率聚集的常见实现：rolling std、Ljung-Box、ARCH-LM 手写。
         r"\.rolling\(", r"\.std\(", r"ljung", r"arch_lm", r"archlm"),
        ("adf_p", "coint_p"),
    ),
    TaskFamily(
        "portfolio", "投资组合绩效",
        # “构造投资组合/比较组合收益”是组合排序，不等于绩效评价（夏普/回撤/净值）。
        (r"投资组合(绩效|评价|回测)", r"组合(绩效|评价|回测)", r"夏普", r"最大回撤",
         r"净值", r"策略回测"),
        (r"cumprod", r"cummax", r"sharpe", r"drawdown", r"\.pct_change"),
        ("annual_return", "annual_vol", "sharpe", "max_drawdown"),
    ),
    TaskFamily(
        "psm", "倾向得分匹配",
        # PSM 与 DID 同属政策评估，但 PSM 不要求平行趋势，也不需要 PanelOLS。
        (r"倾向得分匹配", r"\bpsm\b", r"propensity score", r"匹配(后|前|样本|成功)"),
        (r"Logit", r"Probit", r"nearest", r"match", r"KNN", r"caliper"),
        ("att", "se_att", "t_att", "p_att"),
    ),
    TaskFamily(
        "event_study", "事件研究",
        (r"事件研究", r"事件窗", r"\bcar\b", r"异常收益"),
        (r"event", r"window", r"CAR", r"abnormal"),
        ("alpha", "beta"),
    ),
    TaskFamily(
        "descriptive", "描述性统计",
        (r"描述性统计", r"描述统计", r"相关系数矩阵", r"数据概览"),
        (r"describe\(", r"\.corr\(", r"\.mean\(", r"\.std\("),
        ("mean", "std", "median", "corr"),
    ),
)


def detect_families(text: str) -> list[TaskFamily]:
    if not text:
        return []
    text = normalize(text)
    # “所属模块：资产定价与面板模型”只是分类标题，不是题目要求做面板回归。
    text = re.sub(r"所属模块\s*[：:][^\n]*", "", text)
    out: list[TaskFamily] = []
    panel_explicit = bool(
        re.search(r"固定效应|随机效应|hausman|panelols|面板(?:数据)?(?:模型|回归)|双向固定", text, re.I)
    )
    for fam in FAMILIES:
        # Q014 是“面板结构识别与完整性检查”，题面问“是否需要时间固定效应”，
        # 不是在估计面板模型；不能据此要求 PanelOLS 落地。
        if fam.key == "panel" and not panel_explicit:
            continue
        for pat in fam.patterns:
            if re.search(pat, text, flags=re.IGNORECASE):
                out.append(fam)
                break
    return out


# --------------------------------------------------------------------------
# 比较
# --------------------------------------------------------------------------
def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-12)
    return abs(a - b) / denom


def compare(
    key: str,
    reported: float,
    computed: float,
    tol: Tolerances = DEFAULT_TOL,
) -> tuple[str, float, str]:
    """比较“模型输出值”与“独立计算值”。

    返回 (status, diff, message)：status ∈ passed / partial / failed。
    容差按指标类型区分；超过 2 倍容差才算 failed，1~2 倍之间判 partial（可能是口径差异）。
    """
    spec = METRIC_CATALOG.get(key)
    kind = spec.kind if spec else "coef"
    if not (math.isfinite(reported) and math.isfinite(computed)):
        return "failed", float("nan"), "存在 NaN / inf，无法比较"

    if kind == "pvalue":
        diff = abs(reported - computed)
        limit, unit = tol.p_abs, "绝对"
    elif kind == "fit":
        diff = abs(reported - computed)
        limit, unit = tol.fit_abs, "绝对"
    elif kind == "stat":
        diff = _rel_diff(reported, computed)
        limit, unit = tol.stat_rel, "相对"
    elif kind == "desc":
        diff = _rel_diff(reported, computed)
        limit, unit = tol.desc_rel, "相对"
    elif kind == "risk":
        diff = _rel_diff(reported, computed)
        limit, unit = tol.risk_rel, "相对"
    else:
        # 系数：相对误差为主；系数本身量级极小时（如 alpha≈0），改用绝对容差兜底，
        # 避免 4 位小数正常上报被判成“相对差 100%”。
        abs_diff = abs(reported - computed)
        if abs_diff <= tol.coef_abs:
            return "passed", abs_diff, f"绝对差异 {abs_diff:.3g} ≤ 系数绝对容差 {tol.coef_abs:g}"
        diff = _rel_diff(reported, computed)
        limit, unit = tol.coef_rel, "相对"

    if diff <= limit:
        return "passed", diff, f"{unit}差异 {diff:.3g} ≤ 容差 {limit:g}"
    if diff <= limit * tol.slight_factor:
        return "partial", diff, (
            f"{unit}差异 {diff:.3g} 超出容差 {limit:g} 但不足 2 倍，"
            "可能是标准误口径/年化频率差异，未判为错误"
        )
    return "failed", diff, f"{unit}差异 {diff:.3g} 远超容差 {limit:g}"


# 代码里“用了别的方法/伪造数据”的启发式特征（只作提示，不单独判失败）
FAKE_DATA_HINTS = (
    (r"np\.random\.(rand|randn|normal|uniform)\(", "代码使用了随机数生成"),
    (r"random\.(random|gauss)\(", "代码使用了随机数生成"),
    (r"pd\.DataFrame\(\s*\{[^}]*:\s*\[\s*[0-9.]+\s*,", "代码里直接写了字面量数据"),
)

FILLNA_ZERO_HINTS = (
    # 只对“收益/收益率/return”等连续收益列把缺失填 0 提出警告。
    # Q016 对“2023_03前曾为标的”这类 0/1 标记 fillna(0) 是正常的，
    # 旧规则对任意 fillna(0) 都标 partial，属于误报。
    (r"(?i)(?:ret|return|收益|收益率|r_ret)[^\n]{0,50}\.fillna\(\s*0(?:\.0)?\s*\)",
     "代码对收益列用 fillna(0) 填补缺失值"),
    (r"(?i)\.fillna\(\s*0(?:\.0)?\s*\)[^\n]{0,40}(?:收益|return)",
     "代码对收益列用 fillna(0) 填补缺失值"),
)
