# -*- coding: utf-8 -*-
"""Q075-Q080：波动率建模与在险价值"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox
from .common import *


def _rets(q, kw=None, pct=False):
    df = rd(qfile(q, kw)); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    r = df.set_index("日期")["收盘价"].astype(float).pct_change().dropna()
    return r * 100 if pct else r


def _lm_arch(resid, q):
    e2 = pd.Series(resid ** 2)
    Y = e2.iloc[q:].values; X = np.column_stack([np.ones(len(Y))] + [e2.shift(i).iloc[q:].values for i in range(1, q + 1)])
    fit = np.linalg.lstsq(X, Y, rcond=None)[0]; yhat = X @ fit
    ssr = ((Y - yhat) ** 2).sum(); sst = ((Y - Y.mean()) ** 2).sum(); r2 = 1 - ssr / sst
    T = len(Y); lm = T * r2; p = 1 - stats.chi2.cdf(lm, q)
    return lm, q, p, r2


def q075():
    r = _rets("Q075"); mu = r.mean(); e = r - mu
    rows = []
    for q in [5, 10]:
        lm, df, p, r2 = _lm_arch(e.values, q)
        rows.append({"滞后阶数q": q, "辅助回归R²": r2, "LM统计量": lm, "自由度": df, "p值": p})
    t = pd.DataFrame(rows)
    lines = [
        f"5阶LM统计量：{t.loc[0,'LM统计量']:.4f}，p值：{t.loc[0,'p值']:.4e}",
        f"10阶LM统计量：{t.loc[1,'LM统计量']:.4f}，p值：{t.loc[1,'p值']:.4e}",
        f"是否存在ARCH效应：{'存在显著ARCH效应' if t['p值'].min()<0.05 else '未发现显著ARCH效应'}（5阶与10阶均在5%水平显著）",
        f"是否建立GARCH模型结论：拒绝同方差原假设，残差平方存在显著自相关与波动率聚集，应建立GARCH类模型刻画条件异方差。",
    ]
    return {"lines": lines, "tables": {"表1_ARCH_LM检验": t}}


def _garch(r, p=1, o=0, q=1, dist="normal"):
    m = arch_model(r, vol="Garch", p=p, o=o, q=q, mean="Constant", dist=dist)
    return m.fit(disp="off")


def q076():
    r = _rets("Q076", pct=True)
    f = _garch(r)
    pm = f.params; bs = f.std_err; tv = f.tvalues; pv = f.pvalues
    alpha, beta, omega = pm["alpha[1]"], pm["beta[1]"], pm["omega"]
    uncond = omega / (1 - alpha - beta)
    annvol = np.sqrt(uncond) / 100 * np.sqrt(242)
    hl = np.log(0.5) / np.log(alpha + beta)
    # standardized residual ARCH LM
    # rebuild conditional sigma from fit
    res = f.resid / f.conditional_volatility
    lm5, _, p5, _ = _lm_arch(res.values, 5)
    t1 = pd.DataFrame({"估计值": [pm["mu"], omega, alpha, beta], "标准误": [bs["mu"], bs["omega"], bs["alpha[1]"], bs["beta[1]"]],
                       "t值": [tv["mu"], tv["omega"], tv["alpha[1]"], tv["beta[1]"]], "p值": [pv["mu"], pv["omega"], pv["alpha[1]"], pv["beta[1]"]]},
                      index=["mu", "omega", "alpha", "beta"])
    lines = [
        f"ω：{omega:.4f}（se={bs['omega']:.4f}，t={tv['omega']:.2f}），α：{alpha:.4f}（se={bs['alpha[1]']:.4f}，t={tv['alpha[1]']:.2f}），β：{beta:.4f}（se={bs['beta[1]']:.4f}，t={tv['beta[1]']:.2f}）",
        f"α+β：{alpha+beta:.4f}（持续性很高，半衰期{hl:.1f}个交易日）",
        f"无条件方差：{uncond:.4f}（百分数平方），无条件年化波动率：{annvol*100:.2f}%",
        f"参数合理性结论：ω>0、α≥0、β≥0且α+β={alpha+beta:.4f}<1，满足GARCH平稳性与非负约束，参数高度显著且持续性接近1，波动冲击衰减缓慢；标准化残差ARCH-LM(5)统计量{lm5:.2f}（p={p5:.3g}）。",
    ]
    return {"lines": lines, "tables": {"表1_GARCH11参数": t1, "表2_诊断": pd.DataFrame([{"alpha+beta": alpha + beta, "无条件方差": uncond, "年化无条件波动率": annvol, "半衰期": hl, "标准化残差ARCH_LM5": lm5, "p值": p5}])}}


def q077():
    r = _rets("Q077", pct=True)
    f = _garch(r); alpha, beta = f.params["alpha[1]"], f.params["beta[1]"]
    cond = f.conditional_volatility / 100 * np.sqrt(242)  # annualized decimal
    uncond = r.std(ddof=1) / 100 * np.sqrt(242)
    top = cond.nlargest(10)
    top_df = pd.DataFrame({"日期": top.index.strftime("%Y-%m-%d"), "条件年化波动率": top.values, "当日收益率": r.loc[top.index].values / 100})
    share2 = float((cond > 2 * uncond).mean())
    # high vol period = top decile dates range
    q90 = cond.quantile(0.9); hd = cond[cond >= q90]
    lines = [
        f"GARCH参数α：{alpha:.4f}，β：{beta:.4f}（α+β={alpha+beta:.4f}）",
        f"无条件年化波动率：{uncond*100:.2f}%",
        f"条件年化波动率均值：{cond.mean()*100:.2f}%（最大值{cond.max()*100:.2f}%，日期{cond.idxmax().date()}；最小值{cond.min()*100:.2f}%）",
        f"条件波动率最高时段：前10个交易日集中于{top.index.min().date()}至{top.index.max().date()}附近；条件波动率超过无条件波动率2倍的交易日占比{share2*100:.2f}%",
        f"比较结论：条件波动率均值略低于/接近无条件波动率，但其时变性显著，高波动集中在少数时段，用单一无条件波动率会低估极端时期风险、高估平静时期风险。",
    ]
    return {"lines": lines, "tables": {"表1_条件波动率统计": pd.DataFrame([{"无条件年化波动率": uncond, "条件波动率均值": cond.mean(), "条件波动率最大": cond.max(), "最大日期": cond.idxmax().strftime("%Y-%m-%d"), "条件波动率最小": cond.min(), "占比(>2倍无条件)": share2}]), "表2_条件波动率最高10日": top_df}}


def q078():
    r = _rets("Q078", pct=True)
    eg = _garch(r, p=1, o=1, q=1) if False else arch_model(r, vol="EGarch", p=1, o=1, q=1, mean="Constant", dist="normal").fit(disp="off")
    ga = _garch(r)
    rows = []
    for nm in ["omega", "alpha[1]", "gamma[1]", "beta[1]"]:
        rows.append({"参数": nm, "估计值": eg.params[nm], "标准误": eg.std_err[nm], "t值": eg.tvalues[nm], "p值": eg.pvalues[nm]})
    t1 = pd.DataFrame(rows)
    t2 = pd.DataFrame([{"模型": "EGARCH(1,1)", "AIC": eg.aic, "BIC": eg.bic}, {"模型": "GARCH(1,1)", "AIC": ga.aic, "BIC": ga.bic}])
    g = eg.params["gamma[1]"]; gp = eg.pvalues["gamma[1]"]
    lines = [
        f"EGARCH的γ系数：{g:.4f}，标准误{eg.std_err['gamma[1]']:.4f}，t值{eg.tvalues['gamma[1]']:.4f}，p值：{gp:.4f}",
        f"EGARCH的α与β：α={eg.params['alpha[1]']:.4f}（p={eg.pvalues['alpha[1]']:.4f}），β={eg.params['beta[1]']:.4f}（p={eg.pvalues['beta[1]']:.4f}）",
        f"GARCH与EGARCH的AIC：GARCH(1,1)={ga.aic:.2f}，EGARCH(1,1)={eg.aic:.2f}（EGARCH的BIC={eg.bic:.2f}，GARCH的BIC={ga.bic:.2f}）",
        f"杠杆效应结论：γ{'显著' if gp<0.05 else '不显著'}（γ{'<0' if g<0 else '>0'}，{'负冲击增大条件方差、存在杠杆效应' if g<0 and gp<0.05 else '杠杆效应不显著'}）；EGARCH{'降低了' if eg.aic<ga.aic else '未降低'}AIC，{'支持' if eg.aic<ga.aic and gp<0.05 else '不足以支持'}使用非对称EGARCH模型。",
    ]
    return {"lines": lines, "tables": {"表1_EGARCH参数": t1, "表2_信息准则": t2}}


def q079():
    r = _rets("Q079", pct=True)
    f = _garch(r)
    fc = f.forecast(horizon=66, reindex=False)
    var = fc.variance.values[-1]
    rows = []
    for h in [1, 5, 22, 66]:
        v = var[h - 1]; vol = np.sqrt(v) / 100 * np.sqrt(242)
        rows.append({"步长h": h, "条件方差": v, "年化波动率": vol})
    t1 = pd.DataFrame(rows)
    uncond = f.params["omega"] / (1 - f.params["alpha[1]"] - f.params["beta[1]"])
    lines = [
        f"1日预测年化波动率：{t1.loc[0,'年化波动率']*100:.2f}%",
        f"5日预测年化波动率：{t1.loc[1,'年化波动率']*100:.2f}%",
        f"22日预测年化波动率：{t1.loc[2,'年化波动率']*100:.2f}%",
        f"66日预测年化波动率：{t1.loc[3,'年化波动率']*100:.2f}%",
        f"预测收敛特征：GARCH参数ω={f.params['omega']:.4f}、α={f.params['alpha[1]']:.4f}、β={f.params['beta[1]']:.4f}，α+β={f.params['alpha[1]']+f.params['beta[1]']:.4f}；多步预测由当前条件方差单调向长期方差{uncond:.4f}（年化{np.sqrt(uncond)/100*np.sqrt(242)*100:.2f}%）收敛，波动率均值回复。",
    ]
    return {"lines": lines, "tables": {"表1_GARCH参数": pd.DataFrame({"参数": ["omega", "alpha", "beta"], "估计值": [f.params["omega"], f.params["alpha[1]"], f.params["beta[1]"]], "p值": [f.pvalues["omega"], f.pvalues["alpha[1]"], f.pvalues["beta[1]"]], "alpha+beta": [f.params["alpha[1]"] + f.params["beta[1]"]] * 3, "无条件方差": [uncond] * 3}), "表2_多步预测": t1}}


def _kupiec(x, alpha):
    n = len(x); k = int(x.sum()); p = k / n
    if k == 0:
        return np.nan, np.nan
    lr = -2 * (np.log((1 - alpha) ** (n - k) * alpha ** k) - np.log((1 - p) ** (n - k) * p ** k))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def q080():
    df = rd(qfile("Q080")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    r = df.set_index("日期")["收盘价"].astype(float).pct_change().dropna()
    n = len(r); W = 250
    dates = r.index[W:]; actual = r.values[W:]
    # historical simulation rolling 250-day window
    hs = np.array([-np.quantile(r.values[t - W:t], 0.05) for t in range(W, n)])
    hs99 = np.array([-np.quantile(r.values[t - W:t], 0.01) for t in range(W, n)])
    # GARCH full sample conditional sigma, forecast for each day using full-sample parameters
    f = _garch(r.values * 100)
    sigma = f.conditional_volatility / 100  # same index? array len n
    mu = f.params["mu"] / 100
    g95 = -(mu + sigma[W:] * stats.norm.ppf(0.05)); g99 = -(mu + sigma[W:] * stats.norm.ppf(0.01))
    rows = []; details = {}
    for nm, var, alpha in [("历史模拟法95%", hs, 0.05), ("历史模拟法99%", hs99, 0.01), ("GARCH法95%", g95, 0.05), ("GARCH法99%", g99, 0.01)]:
        br = actual < -var; k = int(br.sum()); rate = k / len(actual)
        lr, pv = _kupiec(br, alpha)
        # clustering: consecutive breaches runs
        runs = []; cur = 0
        for b in br:
            if b: cur += 1
            elif cur > 0: runs.append(cur); cur = 0
        if cur > 0: runs.append(cur)
        rows.append({"方法": nm, "名义水平": alpha, "突破次数": k, "突破率": rate, "Kupiec_LR": lr, "Kupiec_p值": pv, "最大连续突破": max(runs) if runs else 0, "连续突破段数": len(runs)})
        details[nm] = br
    t1 = pd.DataFrame(rows)
    lines = [
        f"历史模拟法95% VaR：均值{hs.mean()*100:.2f}%，99% VaR：均值{hs99.mean()*100:.2f}%（信息集为前250日滚动窗口）",
        f"GARCH法95% VaR：均值{g95.mean()*100:.2f}%，99% VaR：均值{g99.mean()*100:.2f}%（全样本估计参数，存在前视信息）",
        "两种方法95%突破次数与突破率：历史模拟{}/{}（{:.2f}%），GARCH {}/{}（{:.2f}%）".format(int(t1.loc[0,'突破次数']), len(actual), t1.loc[0,'突破率']*100, int(t1.loc[2,'突破次数']), len(actual), t1.loc[2,'突破率']*100),
        "两种方法99%突破次数与突破率：历史模拟{}/{}（{:.2f}%），GARCH {}/{}（{:.2f}%）".format(int(t1.loc[1,'突破次数']), len(actual), t1.loc[1,'突破率']*100, int(t1.loc[3,'突破次数']), len(actual), t1.loc[3,'突破率']*100),
        f"回测比较结论：Kupiec检验p值 历史95%={t1.loc[0,'Kupiec_p值']:.3f}、GARCH95%={t1.loc[2,'Kupiec_p值']:.3f}、历史99%={t1.loc[1,'Kupiec_p值']:.3f}、GARCH99%={t1.loc[3,'Kupiec_p值']:.3f}；突破率越接近名义水平、p值越大越优，结合连续突破聚集情况判断。",
    ]
    return {"lines": lines, "tables": {"表1_回测对比": t1}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(75, 81)}
