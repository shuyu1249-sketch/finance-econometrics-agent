"""第二轮定向修复的回归测试（真实数据、真实模型、真实执行，不使用 Mock 结果）。

覆盖：
1. Q011 三因子 OLS：联合检验字符串写法、因子载荷、RESULT_JSON 指标
2. Q016 DID：字符串月份 → datetime 的 MultiIndex 面板
3. Q028 VAR：日频/月频对齐、缺失值、Ljung-Box 一维输入、sigma_u
4. Q029 VAR：阶数选择、稳定性、脉冲响应
5. RESULT_JSON 尾部保留（Q013 输出截断）
6. 单空格表头 / statsmodels 系数表解析
7. 变量角色：market → “月收益率”，公式 var_T 不当数据列
8. 不同模型的一致性检查：三因子 R² 不套单因子公式
9. 标准差口径：冲击/口径描述不算输出指标

所有数据都在测试内生成，但都是用 numpy 随机数生成的真实数值，并实际跑
statsmodels / linearmodels 估计；断言基于真实估计结果，不写死假数值。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.executor import _clip  # noqa: E402
from app.services.llm.prompts import _api_error_hint  # noqa: E402
from app.services.validation import calculations, dataset, metrics, requirements, rules  # noqa: E402
from app.services.validation.variables import check_variables  # noqa: E402


def _three_factor_frame(seed: int = 20261223) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 240
    months = pd.date_range("2003-01-31", periods=n, freq="ME")
    mkt = rng.normal(0.006, 0.045, n)
    smb = rng.normal(0.002, 0.030, n)
    hml = rng.normal(0.001, 0.028, n)
    eps = rng.normal(0, 0.018, n)
    ret = 0.0015 + 1.10 * mkt + 0.55 * smb - 0.35 * hml + eps
    return pd.DataFrame({"date": months, "ret": ret, "Mkt_RF": mkt, "SMB": smb, "HML": hml})


def test_q011_three_factor_model_and_result_json():
    """Q011：三因子模型必须真实跑通，联合检验不能靠手工约束矩阵。"""
    import statsmodels.api as sm

    df = _three_factor_frame()
    X = sm.add_constant(df[["Mkt_RF", "SMB", "HML"]])
    res = sm.OLS(df["ret"], X).fit()
    f_test = res.f_test("Mkt_RF = 0, SMB = 0, HML = 0")

    assert abs(float(res.params["Mkt_RF"]) - 1.10) < 0.06
    assert abs(float(res.params["SMB"]) - 0.55) < 0.16
    assert abs(float(res.params["HML"]) + 0.35) < 0.12
    assert f_test.fvalue > 50

    result = {
        "task": "three factor",
        "sample_size": int(res.nobs),
        "metrics": {
            "alpha": float(res.params["const"]),
            "beta_3f_Mkt_RF": float(res.params["Mkt_RF"]),
            "se_beta_3f_Mkt_RF": float(res.bse["Mkt_RF"]),
            "t_beta_3f_Mkt_RF": float(res.tvalues["Mkt_RF"]),
            "p_beta_3f_Mkt_RF": float(res.pvalues["Mkt_RF"]),
            "beta_3f_SMB": float(res.params["SMB"]),
            "beta_3f_HML": float(res.params["HML"]),
            "r2_3f": float(res.rsquared),
            "f_stat": float(res.fvalue),
        },
        "conclusion": "ok",
        "missing": "",
    }
    stdout = str(res.summary()) + "\nRESULT_JSON: " + json.dumps(result) + "\n"
    bundle = metrics.extract_metrics(stdout)
    assert bundle.by_canonical["smb"].value == pytest.approx(float(res.params["SMB"]))
    assert bundle.by_canonical["hml"].value == pytest.approx(float(res.params["HML"]))
    assert bundle.by_canonical["beta"].value == pytest.approx(float(res.params["Mkt_RF"]))
    assert bundle.by_canonical["r2"].value == pytest.approx(float(res.rsquared))


def test_q016_did_multiindex_string_month():
    """Q016：字符串月份必须转 datetime，PanelOLS 才能建立合法 MultiIndex。"""
    from linearmodels.panel import PanelOLS

    rng = np.random.default_rng(16)
    rows = []
    for firm in range(40):
        for month in pd.period_range("2021-01", periods=12, freq="M"):
            post = 1 if month.ordinal >= pd.Period("2021-07", "M").ordinal else 0
            treat = 1 if firm < 20 else 0
            x = rng.normal()
            y = 0.5 * x - 0.25 * treat * post + rng.normal(0, 0.1)
            rows.append({"firm": firm, "month": str(month), "y": y, "x": x,
                         "treat": treat, "post": post})
    df = pd.DataFrame(rows)
    df["month"] = pd.to_datetime(df["month"])
    df["did"] = df["treat"] * df["post"]
    panel = df.set_index(["firm", "month"])
    res = PanelOLS(panel["y"], panel[["x", "did"]], entity_effects=True, time_effects=True).fit()
    assert res.params["did"] < 0
    assert np.isfinite(res.std_errors["did"])
    hint = _api_error_hint("ValueError: The index on the time dimension must be either numeric or date-like")
    assert "pd.to_datetime" in hint


def test_q028_var_missing_and_frequency_alignment():
    """Q028：日频行情聚合到月末，再与月度国债收益率对齐，不能留 NaN/Inf。"""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.api import VAR

    rng = np.random.default_rng(28)
    days = pd.bdate_range("2010-01-01", "2012-12-31")
    daily = pd.DataFrame({"date": days, "ret": rng.normal(0, 0.01, len(days))})
    monthly = daily.set_index("date").resample("ME").agg({"ret": "sum"}).reset_index()
    monthly["bond"] = rng.normal(0.003, 0.002, len(monthly))
    monthly.loc[3, "bond"] = np.nan
    clean = monthly.dropna().set_index("date")
    assert clean.isna().sum().sum() == 0
    assert len(clean) == len(monthly) - 1

    res = VAR(clean).fit(1)
    resid = res.resid
    assert np.isfinite(res.sigma_u.to_numpy()).all()
    lb = acorr_ljungbox(resid.iloc[:, 0], lags=[3])
    assert np.isfinite(lb["lb_stat"].iloc[0])
    hint = _api_error_hint("AttributeError: 'VARResults' object has no attribute 'sigma_resid'")
    assert "sigma_u" in hint


def test_q029_var_order_stability_and_irf():
    """Q029：用真实 AIC 循环定阶，检查稳定性和 IRF 有限值。"""
    from statsmodels.tsa.api import VAR

    rng = np.random.default_rng(29)
    n = 180
    a = np.zeros(n)
    b = np.zeros(n)
    for t in range(2, n):
        a[t] = 0.4 * a[t - 1] + 0.2 * b[t - 1] + rng.normal(0, 0.01)
        b[t] = 0.1 * a[t - 1] + 0.5 * b[t - 1] + rng.normal(0, 0.01)
    df = pd.DataFrame({"a": a, "b": b})

    fits = {p: VAR(df).fit(p) for p in range(1, 5)}
    p = min(fits, key=lambda k: fits[k].aic)
    res = fits[p]
    assert res.is_stable()
    irf = res.irf(8)
    assert np.isfinite(irf.irfs).all()
    fevd = res.fevd(8)
    assert np.isfinite(fevd.decomp).all()
    hint = _api_error_hint("TypeError: VAR.select_order() got an unexpected keyword argument 'maxlag'")
    assert "maxlags" in hint


def test_result_json_survives_output_clip():
    """Q013：RESULT_JSON 在脚本最后一行，截断时必须保留尾部。"""
    payload = {"sample_size": 17358, "metrics": {"beta": 1.23, "r2": 0.45}}
    text = ("x" * 120_000) + "\nRESULT_JSON: " + json.dumps(payload) + "\n"
    clipped, size, truncated = _clip(text)
    assert truncated and size > 64 * 1024
    assert "RESULT_JSON:" in clipped
    assert '"sample_size": 17358' in clipped
    assert clipped.startswith("x")


def test_single_space_table_header_and_statsmodels_summary():
    """Q017/Q022/Q030：单空格表头和 statsmodels 系数表都要能解析。"""
    stdout = (
        "count mean std min 25% 50% 75% max\n"
        "100 0.1000 2.0000 -3.0000 0.0000 0.1000 0.2000 5.0000\n"
        "\n"
        "                 coef    std err          t      P>|t|\n"
        "const          0.0069      0.0220      0.316      0.752\n"
        "x1             0.9218      0.0128     72.113      0.000\n"
        "\n"
        "R-squared:                       0.1084\n"
        "F-statistic:                     15.69\n"
        "No. Observations:                 3885\n"
    )
    bundle = metrics.extract_metrics(stdout)
    assert bundle.by_canonical["sample_size"].value == pytest.approx(100)
    assert bundle.by_canonical["std"].value == pytest.approx(2.0)
    assert bundle.by_canonical["max"].value == pytest.approx(5.0)
    assert bundle.by_canonical["alpha"].value == pytest.approx(0.0069)
    assert bundle.by_canonical["beta"].value == pytest.approx(0.9218)
    assert bundle.by_canonical["t_beta"].value == pytest.approx(72.113)
    assert bundle.by_canonical["r2"].value == pytest.approx(0.1084)


def test_variable_roles_market_alias_and_formula_symbols():
    """Q028 的 market 应匹配“月收益率”；Q017 的 var_T/var_C 不是数据列。"""
    q = "使用市场收益与股票收益做VAR，市场收益用月收益率表示；公式 SMD=(mean_T-mean_C)/sqrt((var_T+var_C)/2)。"
    reqs = requirements.analyze(q)
    keys = {v.key for v in reqs.variables}
    assert "var_T" not in keys and "var_C" not in keys
    assert reqs.roles.get("market")

    frame = pd.DataFrame({"月收益率": [0.01, 0.02], "股票收益": [0.02, 0.03]})
    bundle = dataset.DatasetBundle(datasets=[dataset.Dataset(name="q.csv", frame=frame, rows=2)])
    bundle.build_index()
    checks = check_variables(reqs, bundle, code="df['月收益率']", exec_files=["q.csv"])
    market = [c for c in checks if "市场" in c.name or "market" in c.name.lower()]
    assert market, [c.name for c in checks]
    assert any(c.status == "passed" for c in market), [(c.name, c.status, c.actual) for c in market]


def test_consistency_factor_model_does_not_use_single_factor_r2():
    """Q022：三因子 R² 不能拿 Mkt_RF 的 t 套单因子 R²=t²/(t²+df)。"""
    reqs = requirements.analyze("用CAPM和三因子模型分析组合收益，报告alpha、beta、R²、SMB、HML。")
    bundle = metrics.MetricsBundle()
    for key, value in {
        "alpha": -0.0090, "se_alpha": 0.0038, "t_alpha": -2.37,
        "beta": -0.1039, "se_beta": 0.1174, "t_beta": -0.885,
        "r2": 0.2542, "smb": -0.428, "hml": -0.641,
    }.items():
        bundle.by_canonical[key] = metrics.MetricValue(
            canonical=key, raw_key=f"{key}_3f", value=value, source="test", text=str(value)
        )
    checks = calculations.check_consistency(bundle, reqs)
    r2_checks = [c for c in checks if "R²" in c.name]
    assert not any(c.status == "failed" for c in r2_checks), [(c.name, c.status, c.actual) for c in r2_checks]


def test_std_scope_is_not_output_requirement():
    """Q029“一个标准差冲击”不是要求输出 std；Q030“均值与标准差”才是。"""
    assert "std" not in rules.detect_metrics("给市场收益一个标准差冲击，计算脉冲响应。")
    assert "std" in rules.detect_metrics("报告样本量、均值与标准差。")
    assert rules.std_ddof("std_sample") == 1
    assert rules.std_ddof("std_pop") == 0


def test_var_key_mapping_and_task_family():
    """Q028：VAR 不应触发 GARCH 校验，Granger p 不能冒充 beta 的 p。"""
    from app.services.rules_v2 import classify

    profile = classify.classify("对两个序列做 ADF 单位根检验，建立 VAR 模型并做双向 Granger 因果检验，报告 F 统计量与 p 值。")
    assert "volatility" not in profile.methods
    assert "timeseries" in profile.methods
    assert rules.match_key("p_bond_to_stock") == ""
    assert rules.match_key("f_bond_to_stock") == "f_stat"
    assert rules.match_key("beta_stock_ret_const") == "alpha"
    assert rules.match_key("se_beta_stock_ret_const") == "se_alpha"


def test_panel_absorbed_and_fevd_hints():
    """Q016/Q029 的真实报错必须能给出可执行的修复方向。"""
    absorbed = _api_error_hint(
        "linearmodels.panel.utility.AbsorbingEffectError: const, DID fully absorbed"
    )
    assert "add_constant" in absorbed
    fevd = _api_error_hint("IndexError: index 12 is out of bounds for axis 2 with size 12 in fevd.decomp")
    assert "H-1" in fevd or "-1" in fevd

def test_log_text_with_t_and_p_not_parsed_as_regression_table():
    """Q017 的 “ATT = ..., t = -4.39, p = 0.0000” 是日志行，不是表头。"""
    stdout = """ATT = -0.7840, SE = 0.1785, t = -4.39, p = 0.0000
匹配前原始差异 = 0.0921, SE = 0.1106, t = 0.83, p = 0.4051
ATT = -0.7840
"""
    bundle = metrics.extract_metrics(stdout)
    assert "t_beta" not in bundle.by_canonical
    assert "p_beta" not in bundle.by_canonical


def test_portfolio_risk_prefix_annual_vol_and_max_drawdown():
    """Q022：ann_vol_ls / max_dd_ls 是组合前缀，不是普通 std/max。"""
    assert rules.match_key("ann_vol_ls") == "annual_vol"
    assert rules.match_key("max_dd_ls") == "max_drawdown"
    assert rules.match_key("sharpe_ls") == "sharpe"
    payload = {"metrics": {"ann_vol_ls": 0.22, "max_dd_ls": -0.51, "sharpe_ls": 0.29}}
    bundle = metrics.extract_metrics("RESULT_JSON: " + json.dumps(payload))
    assert bundle.by_canonical["annual_vol"].value == pytest.approx(0.22)
    assert bundle.by_canonical["max_drawdown"].value == pytest.approx(-0.51)
    assert bundle.by_canonical["sharpe"].value == pytest.approx(0.29)


def test_garch_alpha_beta_not_mixed_with_mean_equation_intercept():
    """Q030：GARCH 的 alpha/beta 是波动率方程参数，不能覆盖 mu_const。"""
    payload = {
        "task": "garch",
        "sample_size": 3885,
        "metrics": {
            "mu_const": 0.0069437794346653295,
            "se_mu_const": 0.021959537912734136,
            "t_mu_const": 0.31620790301961205,
            "p_mu_const": 0.7518617011339461,
            "arch_aux_r2_q5": 0.10855471275939566,
            "omega": 0.0210140007730506,
            "alpha": 0.06875323324586613,
            "se_alpha": 0.012178341257059458,
            "t_alpha": 5.6455334757524325,
            "beta": 0.9218012799018818,
            "se_beta": 0.012782775206986613,
            "t_beta": 72.11276620104043,
        },
        "conclusion": "ok",
    }
    bundle = metrics.extract_metrics("RESULT_JSON: " + json.dumps(payload))
    assert bundle.by_canonical["alpha"].value == pytest.approx(0.0069437794346653295)
    assert bundle.by_canonical["se_alpha"].value == pytest.approx(0.021959537912734136)
    assert bundle.by_canonical["r2"].value == pytest.approx(0.10855471275939566)
    # beta 是 GARCH 的 β，与自己的 se/t 一致；alpha 用均值方程截距，二者不能交叉。
    assert bundle.by_canonical["beta"].value == pytest.approx(0.9218012799018818)
    assert bundle.by_canonical["se_beta"].value == pytest.approx(0.012782775206986613)
    assert bundle.by_canonical["t_beta"].value == pytest.approx(72.11276620104043)


def test_psm_family_is_recognized_without_did_parallel_trend():
    """Q017：PSM 应被识别为方法，且不能被要求做 DID 平行趋势。"""
    text = "用倾向得分匹配（PSM）评估沪深港通新增纳入对换手率的影响"
    keys = {f.key for f in rules.detect_families(text)}
    assert "psm" in keys

def test_negative_aic_bic_is_not_variance_domain_error():
    """Q028：VAR 的 AIC/BIC 可以为负，不能被当成“方差为负”。"""
    from app.services.rules_v2 import checker
    checks = checker._domain_checks({"var_aic": -0.5155, "var_bic": -0.4130, "std_stock_ret": 6.19})
    assert all(c["status"] == "passed" for c in checks), checks


def test_replan_failure_rolls_back_to_last_real_success():
    """重新规划把最后一次改坏时，最终结果必须指回真实成功那次，而不是整题失败。"""
    from types import SimpleNamespace
    from app.services.runner import Runner

    run = SimpleNamespace(
        attempts_json=[
            {"index": 1, "status": "success"},
            {"index": 2, "status": "success"},
            {"index": 3, "status": "failed"},
        ],
        status="failed",
        error="boom",
    )
    Runner._restore_success_baseline(None, run)
    assert run.status == "succeeded"
    assert run.attempts_json[1].get("selected_for_final") is True
    assert not run.attempts_json[2].get("selected_for_final")
    assert "第 2 次" in run.error


def test_q011_beta_alpha_is_intercept_and_capm_alpha_does_not_override():
    """Q011：beta_alpha 是截距 alpha；CAPM 对照的 t 不能覆盖主模型 alpha。"""
    payload = {
        "task": "ff3",
        "metrics": {
            "beta_alpha": -0.0027020188,
            "se_beta_alpha": 0.0003074650,
            "t_beta_alpha": -8.7880542,
            "alpha_capm": 0.0065763098,
            "se_alpha_capm": 0.0002900931,
            "t_alpha_capm": 22.6696504,
        },
        "conclusion": "ok",
    }
    bundle = metrics.extract_metrics("RESULT_JSON: " + json.dumps(payload))
    assert bundle.by_canonical["alpha"].value == pytest.approx(-0.0027020188)
    assert bundle.by_canonical["se_alpha"].value == pytest.approx(0.0003074650)
    assert bundle.by_canonical["t_alpha"].value == pytest.approx(-8.7880542)


def test_q030_skewness_is_not_variance_domain_error():
    """Q030：std_resid_skew 是偏度，可以为负，不能按“方差为负”判错。"""
    from app.services.rules_v2 import checker
    checks = checker._domain_checks({"std_resid_skew": -0.3771, "std_resid_kurt": 3.52})
    assert all(c["status"] == "passed" for c in checks), checks


def test_q016_fillna_zero_on_dummy_is_not_return_imputation():
    """Q016：对 0/1 标记 fillna(0) 不是收益缺失填补，不应误报。"""
    import re
    from app.services.validation import rules
    dummy_code = 'stock_info["2023_03前曾为标的"] = stock_info["2023_03前曾为标的"].fillna(0)'
    ret_code = 'df["月收益率"] = df["月收益率"].fillna(0)'
    assert not any(re.search(p, dummy_code) for p, _ in rules.FILLNA_ZERO_HINTS)
    assert any(re.search(p, ret_code) for p, _ in rules.FILLNA_ZERO_HINTS)


def test_final_attempt_prefers_last_success_over_later_failed():
    """最后一次执行失败时，A12 应校验前面已经真实成功的 attempt。"""
    from app.services.validation.validator import final_attempt
    atts = [
        {"index": 1, "status": "success", "code": "print(1)", "executed_at": "t1"},
        {"index": 2, "status": "failed", "code": "print(2)", "executed_at": "t2"},
    ]
    att, idx = final_attempt(atts)
    assert idx == 1 and att["status"] == "success"


def test_q030_mean_intercept_stats_stay_together():
    """Q030：const_mean/mu_garch 的 alpha、se、t 不能交叉成 t(beta)=1.07。"""
    payload = {
        "task": "garch",
        "metrics": {
            "const_mean": 0.0069, "se_const_mean": 0.022, "t_const_mean": 0.32,
            "mu_garch": 0.0191, "se_mu_garch": 0.0178, "t_mu_garch": 1.07,
            "alpha": 0.0688, "se_alpha": 0.0122, "t_alpha": 5.65,
            "beta": 0.9218, "se_beta": 0.0128, "t_beta": 72.11,
        },
        "conclusion": "ok",
    }
    bundle = metrics.extract_metrics("RESULT_JSON: " + json.dumps(payload))
    assert bundle.by_canonical["alpha"].value == pytest.approx(0.0069)
    assert bundle.by_canonical["se_alpha"].value == pytest.approx(0.022)
    assert bundle.by_canonical["t_alpha"].value == pytest.approx(0.32)
    assert bundle.by_canonical["beta"].value == pytest.approx(0.9218)
    assert bundle.by_canonical["se_beta"].value == pytest.approx(0.0128)
    assert bundle.by_canonical["t_beta"].value == pytest.approx(72.11)


def test_q030_garch_stability_accepts_alpha_beta_with_omega():
    """Q030：报 omega+alpha+beta 即视为 GARCH 参数，不能判“未上报 garch_alpha”。"""
    from app.services.rules_v2 import checker
    checks = checker._method_checks(
        {"omega": 0.021, "alpha": 0.0688, "beta": 0.9218}, {"volatility"}, ""
    )
    stab = [c for c in checks if c.get("id") == "garch_stationary" or "GARCH" in c.get("name", "")]
    assert stab and stab[0]["status"] == "passed", checks


def test_q030_mean_alpha_not_compared_with_garch_se():
    """Q030：均值方程 alpha 与 GARCH 方差方程 se_alpha 不同族，不能硬算 t。"""
    from app.services.validation import requirements, calculations
    payload = {
        "task": "garch",
        "metrics": {
            "mu_const": 0.0069437794, "t_mu_const": 0.3162079,
            "alpha": 0.0687532, "se_alpha": 0.0121783, "t_alpha": 5.6455,
            "beta": 0.9218013, "se_beta": 0.0127828, "t_beta": 72.1128,
        },
        "conclusion": "GARCH 波动率模型结果。",
    }
    bundle = metrics.extract_metrics("RESULT_JSON: " + json.dumps(payload))
    checks = calculations.check_consistency(bundle, requirements.analyze("GARCH(1,1) 波动率模型"))
    bad = [c for c in checks if "t(alpha)" in c.name and c.status == "failed"]
    assert not bad, bad


def test_q022_long_short_performance_keys_are_not_beta_stats():
    """Q022：组合绩效键 mean/t_long_short 不能被当成 beta 与 t_beta。"""
    from app.services.validation import rules
    assert rules.match_key("mean_long_short") == "mom"
    assert rules.match_key("t_long_short") == ""
    assert rules.match_key("p_long_short") == ""
    assert rules.match_key("max_drawdown_long_short") == "max_drawdown"
    assert rules.match_key("ann_vol_long_short") == "annual_vol"


def test_q026_series_specific_adf_p_maps_to_adf_p():
    """Q026：p_value_lnP / p_value_dlnP 是 ADF 的 p 值，不是回归 beta 的 p 值。"""
    from app.services.validation import rules
    assert rules.match_key("p_value_lnP") == "adf_p"
    assert rules.match_key("p_value_dlnP") == "adf_p"


def test_file_reference_ignores_filename_in_print_message():
    """代码把“已保存: x.csv”打进 print 时，不能把整句当文件名判为未提供文件。"""
    from app.services.rules_v2 import checker
    code = (
        "df.to_csv('momentum_monthly_table.csv', index=False)\n"
        "print('已保存每月动量指标表: momentum_monthly_table.csv')\n"
    )
    checks = checker.check_code(code, data_names=["D03_上市公司月度面板.csv"])
    chk = [c for c in checks if c.get("id") == "code_files"]
    assert chk and chk[0]["status"] == "passed", chk

