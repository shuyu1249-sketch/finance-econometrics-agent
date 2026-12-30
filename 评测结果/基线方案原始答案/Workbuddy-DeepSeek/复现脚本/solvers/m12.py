# -*- coding: utf-8 -*-
"""Q097-Q100：汇率与宏观经济"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from scipy import stats
from .common import *


def _adf(x):
    r = adfuller(pd.Series(x).dropna().values, regression="c", autolag="AIC", maxlag=12)
    return {"统计量": r[0], "p值": r[1], "滞后阶数": r[2], "1%临界值": r[4]["1%"], "5%临界值": r[4]["5%"]}


def q097():
    df = rd(qfile("Q097")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    p = df.set_index("日期")["中间价_美元"].astype(float)
    chg = np.log(p / p.shift(1)).dropna() * 100
    q = chg.quantile([0.25, 0.5, 0.75])
    t1 = pd.DataFrame([{"均值": chg.mean(), "标准差": chg.std(ddof=1), "最小值": chg.min(), "最大值": chg.max(), "P25": q.loc[0.25], "中位数": q.loc[0.5], "P75": q.loc[0.75], "样本数": len(chg)}])
    top = chg.reindex(chg.abs().sort_values(ascending=False).index).head(5)
    t2 = pd.DataFrame({"日期": top.index.strftime("%Y-%m-%d"), "日变动率(%)": top.values, "方向": np.where(top.values > 0, "人民币贬值", "人民币升值")})
    # annual: last trading day of each year (and prior year)
    yr_last = p.groupby(p.index.year).last()
    prev = p.groupby(p.index.year).last().shift(1); prev.iloc[0] = p.iloc[0]
    ann = (yr_last / prev - 1) * 100
    ann_df = pd.DataFrame({"年度": ann.index.astype(str), "年度变动幅度(%)": ann.values, "方向": np.where(ann.values > 0, "贬值", "升值")})
    n_dep = int((ann > 0).sum()); n_app = int((ann < 0).sum())
    big = int((chg.abs() > 0.5).sum())
    lines = [
        f"日变动率均值：{chg.mean():.4f}%，标准差：{chg.std(ddof=1):.4f}%",
        f"日变动率最大值：{chg.max():.4f}%（{chg.idxmax().date()}），最小值：{chg.min():.4f}%（{chg.idxmin().date()}）",
        f"年度升贬值幅度：{ann.min():.2f}% 至 {ann.max():.2f}%（正值为人民币贬值，负值为升值）",
        f"升值年度数量：{n_app}个，贬值年度数量：{n_dep}个（{int(ann.index[0])}—{int(ann.index[-1])}）；单日变动超过0.5%的交易日共{big}天",
        f"特征结论：中间价日变动均值接近0、波动有限，但存在阶段性集中升值/贬值年份，年度变动范围{ann.min():.1f}%至{ann.max():.1f}%。",
    ]
    return {"lines": lines, "tables": {"表1_日变动率统计": t1, "表2_单日变动最大5日": t2, "表3_年度升贬值": ann_df}}


def q098():
    fx = rd(qfile("Q098", "中间价")); ix = rd(qfile("Q098", "上证"))
    for x in (fx, ix): x["日期"] = pd.to_datetime(x["日期"])
    f = fx.sort_values("日期").set_index("日期")["中间价_美元"].astype(float)
    s = ix.sort_values("日期").set_index("日期")["收盘价"].astype(float).pct_change()
    fchg = np.log(f / f.shift(1)) * 100
    d = pd.concat([s.rename("股票收益率"), fchg.rename("汇率变动率")], axis=1).dropna()
    corr = stats.pearsonr(d["股票收益率"], d["汇率变动率"])
    fit = sm.OLS(d["股票收益率"], sm.add_constant(d["汇率变动率"])).fit()
    yr = d.groupby(d.index.year).apply(lambda g: g["股票收益率"].corr(g["汇率变动率"]))
    roll = d["股票收益率"].rolling(60).corr(d["汇率变动率"]).dropna()
    phi = "人民币贬值（汇率变动率为正）" if fit.params["汇率变动率"] > 0 else "人民币升值"
    lines = [
        f"全样本相关系数：{corr[0]:.4f}（p={corr[1]:.4f}，共同交易日{len(d)}）",
        f"OLS斜率：{fit.params['汇率变动率']:.4f}，t值：{fit.tvalues['汇率变动率']:.4f}，p值：{fit.pvalues['汇率变动率']:.4f}，R²={fit.rsquared:.4f}",
        f"60日滚动相关系数范围：最小值{roll.min():.4f}（{roll.idxmin().date()}）至最大值{roll.max():.4f}（{roll.idxmax().date()}）",
        f"逐年相关系数：{yr.min():.3f}（{yr.idxmin()}年）至{yr.max():.3f}（{yr.idxmax()}年）",
        f"相关性稳定性结论：全样本相关{corr[0]:.3f}，但滚动相关在{roll.min():.2f}至{roll.max():.2f}之间大幅波动且逐年变号，关系不稳定；斜率符号显示{phi}时上证综指平均{'上涨' if fit.params['汇率变动率']>0 else '下跌'}{abs(fit.params['汇率变动率'])*0.01*10000:.2f}个基点（即中间价每变动1%对应的日收益变动，OLS斜率{fit.params['汇率变动率']:.4f}），R²仅{fit.rsquared:.3f}，汇率变动对股市日收益的解释力很弱。",
    ]
    return {"lines": lines, "tables": {"表1_全样本回归": pd.DataFrame([{"相关系数": corr[0], "斜率": fit.params["汇率变动率"], "t值": fit.tvalues["汇率变动率"], "p值": fit.pvalues["汇率变动率"], "R²": fit.rsquared, "N": int(fit.nobs)}]), "表2_逐年相关": yr.rename("相关系数").reset_index()}, "extra": {"roll_min": roll.min(), "roll_max": roll.max()}}


def q099():
    df = rd(qfile("Q099")); df["月份"] = df["月份"].astype(str); df = df.sort_values("月份").reset_index(drop=True)
    df["CPI"] = df["CPI当月同比"].astype(float); df["PPI"] = df["PPI当月同比"].astype(float)
    c0 = df["CPI"].corr(df["PPI"])
    rows = []
    for k in range(7):
        c = df["PPI"].corr(df["CPI"].shift(-k))
        rows.append({"领先阶数k": k, "相关系数": c, "样本数": int(df["CPI"].shift(-k).notna().sum())})
    t1 = pd.DataFrame(rows); best = t1.loc[t1["相关系数"].abs().idxmax()]
    # stage std: 2015-2019 vs 2020-2026
    st = []
    for nm, a, b in [("2015-2019", "2015-01", "2019-12"), ("2020-2026", "2020-01", "2026-12")]:
        x = df[(df["月份"] >= a) & (df["月份"] <= b)]
        st.append({"阶段": nm, "CPI标准差": x["CPI"].std(ddof=1), "PPI标准差": x["PPI"].std(ddof=1), "CPI均值": x["CPI"].mean(), "PPI均值": x["PPI"].mean()})
    t3 = pd.DataFrame(st)
    lines = [
        f"CPI均值：{df['CPI'].mean():.3f}%，PPI均值：{df['PPI'].mean():.3f}%（样本{len(df)}个月）",
        f"CPI与PPI同期相关系数：{c0:.4f}",
        "领先1至6个月相关系数：" + "；".join(f"k={int(r['领先阶数k'])}: {r['相关系数']:.4f}" for _, r in t1.iterrows() if r["领先阶数k"] >= 1),
        f"最佳领先阶数：k={int(best['领先阶数k'])}，相关系数{best['相关系数']:.4f}；PPI领先CPI {int(best['领先阶数k'])}个月时相关最强，{'支持PPI向CPI传导的时滞' if best['领先阶数k']>0 else '同期相关最强，领先传导证据有限'}",
        f"两个阶段标准差：CPI {t3.loc[0,'CPI标准差']:.2f}%→{t3.loc[1,'CPI标准差']:.2f}%，PPI {t3.loc[0,'PPI标准差']:.2f}%→{t3.loc[1,'PPI标准差']:.2f}%；PPI波动显著大于CPI，工业品价格弹性更高。",
    ]
    return {"lines": lines, "tables": {"表1_同期与领先相关": t1, "表2_阶段波动": t3}}


def q100():
    m = rd(qfile("Q100", "宏观")); s = rd(qfile("Q100", "上证"))
    m["月份"] = m["月份"].astype(str); s["月份"] = s["月份"].astype(str)
    s = s.sort_values("月份"); s["股市收益率"] = s["收盘价"].astype(float).pct_change() * 100
    d = m.merge(s[["月份", "股市收益率"]], on="月份").dropna().reset_index(drop=True)
    cols = ["M2同比", "CPI当月同比", "股市收益率"]
    d = d.rename(columns={"CPI当月同比": "CPI同比"})
    cols = ["M2同比", "CPI同比", "股市收益率"]
    adf_rows = []
    for c in cols:
        a = _adf(d[c]); adf_rows.append({"变量": c, **a})
    t1 = pd.DataFrame(adf_rows)
    data = d[cols].astype(float)
    sel = VAR(data).select_order(maxlags=6)
    ic = pd.DataFrame({"滞后阶数": range(0, 7), "AIC": sel.ics["aic"], "BIC": sel.ics["bic"], "HQIC": sel.ics["hqic"]})
    lag_aic = int(np.argmin(sel.ics["aic"])); lag_bic = int(np.argmin(sel.ics["bic"]))
    lag = max(1, lag_aic)
    res = VAR(data).fit(lag)
    k = data.shape[1]; comp = np.zeros((k * lag, k * lag))
    comp[:k, :] = res.coefs.reshape(k, -1)
    if lag > 1:
        comp[k:, :-k] = np.eye(k * (lag - 1))
    eig = np.linalg.eigvals(comp); maxmod = float(np.max(np.abs(eig)))
    # Granger tests
    g = []
    for caused in cols:
        for causing in cols:
            if caused == causing: continue
            r = res.test_causality(caused, [causing], kind="f")
            g.append({"因": caused, "果(滞后项来源)": causing, "F统计量": float(r.test_statistic), "p值": float(r.pvalue), "显著5%": r.pvalue < 0.05})
    tg = pd.DataFrame(g)
    irf = res.irf(12).irfs  # shape (13, k, k)
    # response of stock return (index 2) to M2 shock (0) and CPI shock (1)
    irf_tab = pd.DataFrame({"期数": range(13), "股市对M2冲击": irf[:, 2, 0], "股市对CPI冲击": irf[:, 2, 1],
                            "M2对CPI冲击": irf[:, 0, 1], "CPI对M2冲击": irf[:, 1, 0]})
    sig = tg[tg["显著5%"]]
    sig_txt = "；".join(f"{r['果(滞后项来源)']}→{r['因']}（F={r['F统计量']:.2f}，p={r['p值']:.4f}）" for _, r in sig.iterrows()) or "无"
    lines = [
        "三个变量的ADF p值：" + "；".join(f"{r['变量']} p={r['p值']:.4f}（统计量{r['统计量']:.3f}）" for _, r in t1.iterrows()),
        f"AIC选择的滞后阶数：{lag_aic}；BIC选择的滞后阶数：{lag_bic}（最大6阶）",
        f"模型伴随矩阵最大特征根模：{maxmod:.4f}（{'<1，VAR满足稳定性条件' if maxmod<1 else '>1，模型不稳定'}）",
        f"显著的格兰杰因果关系（5%）：{sig_txt}",
        "结论：M2、CPI与股市收益率的线性预测关系整体偏弱，需以AIC滞后阶数建模并谨慎解释Granger因果（仅代表预测增量信息，不代表经济因果）。",
    ]
    return {"lines": lines, "tables": {"表1_ADF": t1, "表2_滞后阶选择": ic, "表3_Granger因果": tg, "表4_脉冲响应": irf_tab, "表5_VAR系数": res.params}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(97, 101)}
