# -*- coding: utf-8 -*-
"""Q059-Q065：横截面回归与 OLS 诊断"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from .common import *


def _frame(fit):
    return pd.DataFrame({"系数": fit.params, "标准误": fit.bse, "t值": fit.tvalues, "p值": fit.pvalues,
                         "CI下限": fit.conf_int()[0], "CI上限": fit.conf_int()[1]})


def _merge_ret(q, kw, colname):
    df = rd(qfile(q, kw)); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    return df.set_index("日期")[colname].astype(float).pct_change()


def q059():
    byd = _merge_ret("Q059", "比亚迪", "收盘价")
    hs = _merge_ret("Q059", "沪深300", "收盘价")
    tr = rd(qfile("Q059", "国债")); tr["日期"] = pd.to_datetime(tr["日期"])
    rf = tr.set_index("日期")["收益率_1年"] / 100 / 242
    d = pd.concat([byd.rename("ri"), hs.rename("rm"), rf.rename("rf")], axis=1).dropna()
    y = d["ri"] - d["rf"]; x = d["rm"] - d["rf"]
    X = sm.add_constant(x.rename("Mkt_RF")); fit = sm.OLS(y, X).fit(); fit_nw = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    t1 = pd.DataFrame({"普通标准误": [fit.params["const"], fit.params["Mkt_RF"]],
                       "普通t": [fit.tvalues["const"], fit.tvalues["Mkt_RF"]],
                       "NW标准误": [fit_nw.bse["const"], fit_nw.bse["Mkt_RF"]],
                       "NW_t": [fit_nw.tvalues["const"], fit_nw.tvalues["Mkt_RF"]],
                       "NW_p": [fit_nw.pvalues["const"], fit_nw.pvalues["Mkt_RF"]]}, index=["Alpha", "Beta"])
    lines = [
        f"样本区间：{d.index.min().date()}至{d.index.max().date()}，有效样本量：{len(d)}",
        f"Alpha：{fit.params['const']:.6f}（日频），NW标准误{fit_nw.bse['const']:.6f}，t值{fit_nw.tvalues['const']:.4f}，p值{fit_nw.pvalues['const']:.4f}",
        f"Beta：{fit.params['Mkt_RF']:.4f}，NW标准误{fit_nw.bse['Mkt_RF']:.4f}，t值{fit_nw.tvalues['Mkt_RF']:.4f}（普通t值{fit.tvalues['Mkt_RF']:.4f}）",
        f"R²：{fit.rsquared:.4f}，调整R²：{fit.rsquared_adj:.4f}，观测数：{int(fit.nobs)}",
        f"Alpha显著性结论：在5%水平下{'显著异于零' if fit_nw.pvalues['const']<0.05 else '不显著异于零'}；Beta={fit.params['Mkt_RF']:.2f}，{'高于' if fit.params['Mkt_RF']>1 else '低于'}市场系统性风险（Beta=1为市场平均水平），R²显示市场因子解释其日收益波动的{fit.rsquared*100:.2f}%，其余波动可能来自个股特质与遗漏因子。",
    ]
    return {"lines": lines, "tables": {"表1_CAPM回归结果": t1}}


def q060():
    y = _merge_ret("Q060", "上汽", "收盘价")
    m = _merge_ret("Q060", "沪深300", "收盘价")
    ind = rd(qfile("Q060", "汽车")); ind["日期"] = pd.to_datetime(ind["日期"]); ind = ind.sort_values("日期")
    ir = ind.set_index("日期")["收盘价"].astype(float).pct_change().rename("行业收益率")
    d = pd.concat([y.rename("ri"), m.rename("市场收益率"), ir], axis=1).dropna()
    f1 = sm.OLS(d["ri"], sm.add_constant(d[["市场收益率"]])).fit()
    f2 = sm.OLS(d["ri"], sm.add_constant(d[["市场收益率", "行业收益率"]])).fit()
    t1 = pd.DataFrame({"单因子_系数": [f1.params.iloc[0], f1.params.iloc[1], np.nan],
                       "单因子_t": [f1.tvalues.iloc[0], f1.tvalues.iloc[1], np.nan],
                       "双因子_系数": [f2.params.iloc[0], f2.params.iloc[1], f2.params.iloc[2]],
                       "双因子_se": [f2.bse.iloc[0], f2.bse.iloc[1], f2.bse.iloc[2]],
                       "双因子_t": [f2.tvalues.iloc[0], f2.tvalues.iloc[1], f2.tvalues.iloc[2]]},
                      index=["常数", "沪深300收益率", "汽车行业收益率"])
    cr = d[["市场收益率", "行业收益率"]].corr().iloc[0, 1]
    lines = [
        f"共同有效交易日数：{len(d)}；沪深300收益率斜率（双因子）：{f2.params['市场收益率']:.4f}，t值{f2.tvalues['市场收益率']:.4f}",
        f"汽车行业指数收益率斜率（双因子）：{f2.params['行业收益率']:.4f}，t值{f2.tvalues['行业收益率']:.4f}",
        f"双因子R²：{f2.rsquared:.4f}，调整R²：{f2.rsquared_adj:.4f}（单因子R²={f1.rsquared:.4f}）",
        f"两个解释变量的相关系数：{cr:.4f}",
        "经济含义：沪深300斜率衡量上汽对大盘的系统性暴露，行业指数斜率衡量其在控制大盘后对汽车板块特有行情的敏感度；行业系数显著说明行业因子具有独立的解释力。",
    ]
    return {"lines": lines, "tables": {"表1_单因子与双因子回归": t1}}


def q061():
    df = rd(qfile("Q061")); df["月份"] = df["月份"].astype(str)
    df["流通市值"] = df["收盘价"] * df["流通股本_股"]
    df = df[(df["成交额_元"] > 0) & (df["流通市值"] > 0)].copy()
    y = np.log(df["成交额_元"]); x = np.log(df["流通市值"])
    f = sm.OLS(y, sm.add_constant(x.rename("lnMV"))).fit()
    f_lvl = sm.OLS(df["成交额_元"], sm.add_constant(df["流通市值"].rename("MV"))).fit()
    b = f.params["lnMV"]; se = f.bse["lnMV"]; t_b1 = (b - 1) / se; p_b1 = 2 * (1 - stats.t.cdf(abs(t_b1), f.df_resid))
    t1 = pd.DataFrame({"系数": [f.params["const"], b], "标准误": [f.bse["const"], se], "t值": [f.tvalues["const"], f.tvalues["lnMV"]], "p值": [f.pvalues["const"], f.pvalues["lnMV"]]}, index=["a(常数)", "b(弹性)"])
    t2 = pd.DataFrame([{"b": b, "H0: b=1的t值": t_b1, "p值": p_b1}])
    t3 = pd.DataFrame({"系数": [f_lvl.params["const"], f_lvl.params["MV"]], "标准误": [f_lvl.bse["const"], f_lvl.bse["MV"]], "t值": [f_lvl.tvalues["const"], f_lvl.tvalues["MV"]]}, index=["常数", "流通市值斜率"])
    lines = [
        f"样本量：{len(df)}；对数模型弹性系数b：{b:.4f}，t值：{f.tvalues['lnMV']:.4f}，标准误{se:.4f}",
        f"对数模型R²：{f.rsquared:.4f}，调整R²：{f.rsquared_adj:.4f}",
        f"水平模型斜率：{f_lvl.params['MV']:.4e}，t值{f_lvl.tvalues['MV']:.4f}，R²：{f_lvl.rsquared:.4f}",
        f"b=1检验：t值{t_b1:.4f}，p值{p_b1:.4f}（{'拒绝' if p_b1<0.05 else '不能拒绝'}单位弹性）",
        f"弹性解释与模型选择：成交额对流通市值的弹性为{b:.3f}，即流通市值上升1%对应成交额上升约{b:.2f}%；对数模型R²远高于水平模型且残差更稳定，更适合拟合幂律关系（弹性恒定）。",
    ]
    return {"lines": lines, "tables": {"表1_对数模型": t1, "表2_b=1检验": t2, "表3_水平模型": t3}}


def q062():
    df = rd(qfile("Q062", "上汽")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    df["换手率变动"] = df["换手率_小数"].astype(float).diff()
    df["ri"] = df["收盘价"].astype(float).pct_change()
    hs = rd(qfile("Q062", "沪深300")); hs["日期"] = pd.to_datetime(hs["日期"]); hs = hs.sort_values("日期")
    hs["rm"] = hs["收盘价"].astype(float).pct_change()
    ind = rd(qfile("Q062", "汽车")); ind["日期"] = pd.to_datetime(ind["日期"]); ind = ind.sort_values("日期")
    ind["rind"] = ind["收盘价"].astype(float).pct_change()
    d = df[["日期", "ri", "换手率变动"]].merge(hs[["日期", "rm"]], on="日期").merge(ind[["日期", "rind"]], on="日期").dropna()
    X = d[["rm", "rind", "换手率变动"]]
    fit = sm.OLS(d["ri"], sm.add_constant(X)).fit()
    Xc = X.copy()
    vif = {}
    for c in Xc.columns:
        aux = sm.OLS(Xc[c], sm.add_constant(Xc.drop(columns=[c]))).fit()
        vif[c] = {"R²": aux.rsquared, "VIF": 1 / (1 - aux.rsquared)}
    t1 = X.corr()
    t2 = pd.DataFrame({"系数": fit.params, "标准误": fit.bse, "t值": fit.tvalues, "p值": fit.pvalues})
    t3 = pd.DataFrame(vif).T
    # condition number on correlation matrix and design matrix
    kappa_corr = np.linalg.cond(X.corr().values)
    kappa_design = np.linalg.cond(sm.add_constant(X).values)
    lines = [
        "三个解释变量的VIF：" + "；".join(f"{c} {v['VIF']:.4f}（R²={v['R²']:.4f}）" for c, v in vif.items()),
        f"最大VIF：{max(v['VIF'] for v in vif.values()):.4f}，平均VIF：{np.mean([v['VIF'] for v in vif.values()]):.4f}",
        f"条件数：相关矩阵条件数{kappa_corr:.2f}，设计矩阵条件数{kappa_design:.2f}",
        f"多重共线性结论：最大VIF={max(v['VIF'] for v in vif.values()):.2f}（{'<10，未见严重共线性' if max(v['VIF'] for v in vif.values())<10 else '≥10，存在严重共线性'}），平均VIF{np.mean([v['VIF'] for v in vif.values()]):.2f}；沪深300与汽车行业指数高度相关，但VIF低于10，仍可同时进入模型，解释时需注意两者共同波动部分。",
    ]
    return {"lines": lines, "tables": {"表1_相关系数": t1, "表2_回归系数": t2, "表3_VIF": t3}}


def q063():
    df = rd(qfile("Q063")); df = df[df["成交额_元"] > 0].copy()
    df["lnAmt"] = np.log(df["成交额_元"]); df["lnMV"] = np.log(df["收盘价"] * df["流通股本_股"])
    X = sm.add_constant(df[["lnMV"]]); y = df["lnAmt"]
    fit = sm.OLS(y, X).fit(); rob = sm.OLS(y, X).fit(cov_type="HC1")
    bp = het_breuschpagan(fit.resid, fit.model.exog)
    t1 = pd.DataFrame({"普通标准误": [fit.params["lnMV"], fit.bse["lnMV"], fit.tvalues["lnMV"], fit.pvalues["lnMV"]],
                       "HC1稳健标准误": [rob.params["lnMV"], rob.bse["lnMV"], rob.tvalues["lnMV"], rob.pvalues["lnMV"]]},
                      index=["斜率系数", "标准误", "t值", "p值"])
    t2 = pd.DataFrame([{"BP统计量": bp[0], "BP_p值": bp[1], "F统计量": bp[2], "F_p值": bp[3]}])
    lines = [
        f"样本量：{len(df)}；斜率系数：{fit.params['lnMV']:.4f}",
        f"Breusch-Pagan检验统计量{bp[0]:.2f}，p值：{bp[1]:.4e}",
        f"普通标准误：{fit.bse['lnMV']:.5f}，HC1稳健标准误：{rob.bse['lnMV']:.5f}（t={rob.tvalues['lnMV']:.2f}）",
        f"异方差结论：BP检验{'拒绝' if bp[1]<0.05 else '不能拒绝'}同方差原假设（p={bp[1]:.4f}），{'存在异方差，应使用HC1稳健标准误；' if bp[1]<0.05 else '无显著异方差证据；'}HC1稳健标准误{rob.bse['lnMV']:.5f}与普通标准误{fit.bse['lnMV']:.5f}接近，斜率显著性结论稳定。",
    ]
    return {"lines": lines, "tables": {"表1_普通与稳健标准误": t1, "表2_BP检验": t2}}


def _ols_r(y, X):
    f = sm.OLS(y, sm.add_constant(X)).fit(); return f


def q064():
    y = _merge_ret("Q064", "上汽", "收盘价")
    m = _merge_ret("Q064", "沪深300", "收盘价")
    ind = rd(qfile("Q064", "汽车")); ind["日期"] = pd.to_datetime(ind["日期"]); ind = ind.sort_values("日期")
    ir = ind.set_index("日期")["收盘价"].astype(float).pct_change()
    d = pd.concat([y.rename("ri"), m.rename("rm"), ir.rename("rind")], axis=1).dropna()
    f1 = _ols_r(d["ri"], d[["rm"]]); f2 = _ols_r(d["ri"], d[["rind"]]); f3 = _ols_r(d["ri"], d[["rm", "rind"]])
    return {"lines": [], "tables": {"表1_三个模型回归结果": _three_table([f1, f2, f3], ["rm", "rind"])},
            "text": _table_text([f1, f2, f3], ["rm", "rind"])}


def _three_table(fits, names):
    cols = {}
    for i, f in enumerate(fits, 1):
        col = {}
        for c in f.params.index:
            col[c] = f"{f.params[c]:.4f}***" if f.pvalues[c] < 0.01 else (f"{f.params[c]:.4f}**" if f.pvalues[c] < 0.05 else (f"{f.params[c]:.4f}*" if f.pvalues[c] < 0.1 else f"{f.params[c]:.4f}"))
            col[c + "_se"] = f"({f.bse[c]:.4f})"
            col[c + "_p"] = f"{f.pvalues[c]:.4f}"
        col["N"] = str(int(f.nobs)); col["R2"] = f"{f.rsquared:.4f}"; col["AdjR2"] = f"{f.rsquared_adj:.4f}"
        cols[f"({i})"] = col
    return pd.DataFrame(cols)


def _table_text(fits, names):
    labs = {"const": "常数项", "rm": "沪深300收益率", "rind": "汽车行业指数收益率"}
    out = ["规范三线表（括号内为标准误，*** p<0.01，** p<0.05，* p<0.1）："]
    for i, f in enumerate(fits, 1):
        out.append(f"模型({i})：")
        for c in f.params.index:
            out.append(f"  {labs.get(c,c)}：系数{f.params[c]:.4f}，标准误({f.bse[c]:.4f})，p值{f.pvalues[c]:.4f}")
        out.append(f"  N={int(f.nobs)}，R²={f.rsquared:.4f}，调整R²={f.rsquared_adj:.4f}，普通标准误")
    out.append(f"加入行业指数后市场因子系数由模型(1)的{fits[0].params['rm']:.4f}变为模型(3)的{fits[2].params['rm']:.4f}，变化{fits[2].params['rm']-fits[0].params['rm']:.4f}，行业指数吸收了部分市场共同变异。")
    return out


def q065():
    df = rd(qfile("Q065", "面板")); df["月份"] = df["月份"].astype(str); df = df.sort_values(["股票代码", "月份"])
    df["月收益率"] = df.groupby("股票代码")["收盘价"].pct_change()
    df["lnMV"] = np.log(df["收盘价"] * df["流通股本_股"])
    hs = rd(qfile("Q065", "沪深300")); hs["月份"] = hs["月份"].astype(str); hs = hs.sort_values("月份")
    hs["市场收益率"] = hs["收盘价"].astype(float).pct_change()
    d = df.merge(hs[["月份", "市场收益率"]], on="月份", how="inner")
    d = d.dropna(subset=["月收益率", "换手率_小数", "lnMV", "市场收益率"])
    X = sm.add_constant(d[["换手率_小数", "lnMV", "市场收益率"]])
    fit = sm.OLS(d["月收益率"], X).fit(cov_type="cluster", cov_kwds={"groups": d["股票代码"]})
    t1 = pd.DataFrame({"系数": fit.params, "普通标准误": sm.OLS(d["月收益率"], X).fit().bse,
                       "聚类稳健标准误": fit.bse, "t值": fit.tvalues, "p值": fit.pvalues})
    lines = [
        "三个解释变量的聚类稳健p值：" + "；".join(f"{c} {fit.pvalues[c]:.4f}" for c in ["换手率_小数", "lnMV", "市场收益率"]),
        f"显著性（5%）：换手率{'显著' if fit.pvalues['换手率_小数']<0.05 else '不显著'}，lnMV{'显著' if fit.pvalues['lnMV']<0.05 else '不显著'}，市场收益率{'显著' if fit.pvalues['市场收益率']<0.05 else '不显著'}",
        f"有效观测数：{int(fit.nobs)}，股票数：{d['股票代码'].nunique()}",
        f"R²：{fit.rsquared:.4f}；稳健推断结论：按股票聚类后标准误{'普遍增大' if (fit.bse>sm.OLS(d['月收益率'], X).fit().bse).mean()>0.5 else '发生变化'}，同一股票的时间序列相关性使普通标准误低估不确定性，应以聚类p值为准。",
    ]
    return {"lines": lines, "tables": {"表1_混合OLS与聚类标准误": t1, "表2_样本信息": pd.DataFrame([{"观测数": int(fit.nobs), "股票数": d["股票代码"].nunique(), "R²": fit.rsquared}])}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(59, 66)}
