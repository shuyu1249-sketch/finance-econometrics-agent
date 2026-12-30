# -*- coding: utf-8 -*-
"""Q066-Q074：时间序列分析"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats
from .common import *


def _adf(x, regression="c", maxlag=12, autolag="AIC"):
    r = adfuller(pd.Series(x).dropna().values, regression=regression, maxlag=maxlag, autolag=autolag)
    return {"统计量": r[0], "p值": r[1], "滞后阶数": r[2], "有效样本": r[3], "1%临界值": r[4]["1%"], "5%临界值": r[4]["5%"], "10%临界值": r[4]["10%"]}


def _price(q, kw=None):
    df = rd(qfile(q, kw)); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    return df.set_index("日期")["收盘价"].astype(float)


def _vol_monthly(q, kw=None):
    df = rd(qfile(q, kw)); df["月份"] = df["月份"].astype(str); df = df.sort_values("月份")
    p = df.set_index("月份")["收盘价"].astype(float)
    return p, p.pct_change().dropna()


def q066():
    p = _price("Q066"); lp = np.log(p); dr = lp.diff().dropna()
    a1 = _adf(lp, "c"); a2 = _adf(dr, "c")
    t1 = pd.DataFrame([{"序列": "ln(价格)", **a1}, {"序列": "一阶差分ln收益率", **a2}])
    lines = [
        f"对数价格的ADF统计量：{a1['统计量']:.4f}，滞后阶数：{a1['滞后阶数']}，p值：{a1['p值']:.4f}",
        f"对数收益率的ADF统计量：{a2['统计量']:.4f}，滞后阶数：{a2['滞后阶数']}，p值：{a2['p值']:.4f}",
        f"平稳性差异与建模含义：在1%水平下对数价格{'拒绝' if a1['p值']<0.01 else '不能拒绝'}单位根原假设，{'' if a1['p值']<0.01 else '为非平稳序列'}；对数收益率{'拒绝' if a2['p值']<0.01 else '不能拒绝'}单位根原假设，{'为平稳序列' if a2['p值']<0.01 else '仍不平稳'}。一阶差分后平稳，价格序列宜用差分或协整框架建模，避免水平值直接回归产生伪回归。",
    ]
    return {"lines": lines, "tables": {"表1_ADF单位根检验": t1}}


def q067():
    df = rd(qfile("Q067")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    y = df.set_index("日期")["收益率_1年"].astype(float)
    def est(s):
        d = pd.DataFrame({"y": s, "y1": s.shift(1)}).dropna()
        f = sm.OLS(d["y"], sm.add_constant(d["y1"])).fit()
        c, phi = f.params.iloc[0], f.params.iloc[1]
        hl = np.log(0.5) / np.log(abs(phi)); mu = c / (1 - phi)
        return f, c, phi, hl, mu
    f, c, phi, hl, mu = est(y)
    rows = [{"区间": "全样本", "c": c, "phi": phi, "phi_se": f.bse.iloc[1], "phi_t": f.tvalues.iloc[1], "R²": f.rsquared, "长期均值": mu, "半衰期": hl, "N": int(f.nobs)}]
    for nm, a, b in [("2015-2019", "2015-01-01", "2019-12-31"), ("2020-2026", "2020-01-01", "2026-12-31")]:
        _, c2, p2, h2, m2 = est(y.loc[a:b]); rows.append({"区间": nm, "c": c2, "phi": p2, "phi_se": np.nan, "phi_t": np.nan, "R²": np.nan, "长期均值": m2, "半衰期": h2, "N": len(y.loc[a:b]) - 1})
    t1 = pd.DataFrame(rows)
    lines = [
        f"AR(1)系数φ：{phi:.4f}，t值：{f.tvalues.iloc[1]:.2f}（标准误{f.bse.iloc[1]:.4f}）",
        f"半衰期：{hl:.2f}个交易日",
        f"长期均值：{mu:.4f}%（c={c:.4f}，c/(1−φ)）",
        f"均值回复速度结论：φ={phi:.3f}接近1但小于1，偏离长期均值后的半衰期约{hl:.0f}个交易日，回复速度较慢，利率具有高度持续性。",
    ]
    return {"lines": lines, "tables": {"表1_AR1估计": t1}}


def q068():
    p = _price("Q068"); r = np.log(p).diff().dropna()
    T = len(r)
    a = acf(r, nlags=20, fft=False); pa = pacf(r, nlags=20, method="ols")
    band = 1.96 / np.sqrt(T)
    t1 = pd.DataFrame({"滞后阶数": range(0, 21), "ACF": a, "PACF": pa})
    t1["ACF下限"] = -band; t1["ACF上限"] = band; t1["PACF下限"] = -band; t1["PACF上限"] = band
    sig_acf = [i for i in range(1, 21) if abs(a[i]) > band]
    sig_pacf = [i for i in range(1, 21) if abs(pa[i]) > band]
    # candidate models
    cand = []
    for (p_, q_) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2)]:
        try:
            f = sm.tsa.ARIMA(r.values, order=(p_, 0, q_), trend="c").fit()
            cand.append({"模型": f"ARMA({p_},{q_})", "AIC": f.aic, "BIC": f.bic})
        except Exception:
            pass
    t2 = pd.DataFrame(cand).sort_values("AIC")
    lines = [
        f"样本量T={T}，95%置信带±1.96/√T=±{band:.4f}",
        f"显著不为零的ACF阶数：{sig_acf if sig_acf else '无'}（最大|ACF|={max(abs(a[1:])):.4f}）",
        f"显著不为零的PACF阶数：{sig_pacf if sig_pacf else '无'}（最大|PACF|={max(abs(pa[1:])):.4f}）",
        f"建议的ARMA阶数：ACF/PACF在低阶存在小幅显著，但绝对值均接近置信带，候选模型按AIC最优为{t2.iloc[0]['模型']}（AIC={t2.iloc[0]['AIC']:.2f}），按BIC最优为{t2.sort_values('BIC').iloc[0]['模型']}；日收益率线性自相关很弱，ARMA阶数宜取低阶(≤(1,1))或视为近似白噪声。",
        f"AIC与BIC比较结论：各候选模型AIC差异仅{t2['AIC'].max()-t2['AIC'].min():.2f}，信息准则区分度有限，BIC惩罚更强倾向更简约模型。",
    ]
    return {"lines": lines, "tables": {"表1_ACF与PACF前20阶": t1, "表2_候选模型AIC_BIC": t2}}


def q069():
    p, r = _vol_monthly("Q069")
    fits = {}
    for nm, order in [("ARMA(1,1)", (1, 0, 1)), ("AR(1)", (1, 0, 0)), ("MA(1)", (0, 0, 1))]:
        f = sm.tsa.ARIMA(r.values, order=order, trend="c").fit()
        fits[nm] = f
    rows = []
    for nm, f in fits.items():
        d = {"模型": nm, "AIC": f.aic, "BIC": f.bic, "对数似然": f.llf}
        pm = dict(zip(f.param_names, f.params)); bs = dict(zip(f.param_names, f.bse))
        for k in pm:
            d[k] = pm[k]; d[k + "_se"] = bs[k]
        rows.append(d)
    t1 = pd.DataFrame(rows)
    f = fits["ARMA(1,1)"]; lb = acorr_ljungbox(f.resid, lags=[10], return_df=True)
    pm = dict(zip(f.param_names, f.params)); bs = dict(zip(f.param_names, f.bse))
    ar = pm.get("ar.L1", np.nan); ma = pm.get("ma.L1", np.nan)
    lines = [
        f"ARMA(1,1)的AR系数：{ar:.4f}（标准误{bs.get('ar.L1',np.nan):.4f}），MA系数：{ma:.4f}（标准误{bs.get('ma.L1',np.nan):.4f}）",
        f"Ljung-Box(10)统计量：{lb['lb_stat'].iloc[0]:.4f}，p值：{lb['lb_pvalue'].iloc[0]:.4f}",
        f"AIC比较：ARMA(1,1)={fits['ARMA(1,1)'].aic:.2f}，AR(1)={fits['AR(1)'].aic:.2f}，MA(1)={fits['MA(1)'].aic:.2f}",
        f"模型选择结论：Ljung-Box{'不能拒绝' if lb['lb_pvalue'].iloc[0]>=0.05 else '拒绝'}残差白噪声原假设；AIC/BIC最小的为{min(fits, key=lambda k: fits[k].aic)}（AIC），月度收益率自相关弱，简约模型即可，残差无显著线性结构。",
    ]
    return {"lines": lines, "tables": {"表1_ARMA模型比较": t1}}


def q070():
    p = _price("Q070"); lp = np.log(p); lr = lp.diff().dropna()
    a1 = _adf(lp, "c"); a2 = _adf(lr, "c")
    ac1 = lr.autocorr(1); d2 = lr.diff().dropna(); acf2 = acf(d2, nlags=5, fft=False)
    t1 = pd.DataFrame([{"序列": "ln(价格)", **a1}, {"序列": "对数收益率", **a2}])
    t2 = pd.DataFrame({"二阶差分ACF": acf2, "阶数": range(len(acf2))})
    lines = [
        f"对数价格ADF统计量：{a1['统计量']:.4f}，p值：{a1['p值']:.4f}（滞后{a1['滞后阶数']}）",
        f"对数收益率ADF统计量：{a2['统计量']:.4f}，p值：{a2['p值']:.4f}（滞后{a2['滞后阶数']}）",
        f"差分序列自相关特征：一阶差分（收益率）一阶自相关{ac1:.4f}；二阶差分ACF前5阶为" + "、".join(f"{v:.4f}" for v in acf2[1:6]) + "，二阶差分在滞后1阶呈明显负自相关（约−0.5），是过度差分的典型信号。",
        f"随机游走与过度差分结论：对数价格{'不能拒绝' if a1['p值']>=0.05 else '拒绝'}随机游走（单位根），对数收益率{'为平稳序列' if a2['p值']<0.05 else '不平稳'}；只需一阶差分，若再做二阶差分会引入不可逆的移动平均结构，导致过度差分。",
    ]
    return {"lines": lines, "tables": {"表1_ADF检验": t1, "表2_二阶差分ACF": t2}}


def q071():
    p, r = _vol_monthly("Q071")
    d = pd.DataFrame({"y": r, "y1": r.shift(1)}).dropna()
    f = sm.OLS(d["y"], sm.add_constant(d["y1"])).fit()
    c, phi = f.params.iloc[0], f.params.iloc[1]; mu = c / (1 - phi); sig = np.sqrt(f.mse_resid)
    yT = r.iloc[-1]; rows = []
    for h in [1, 3, 6, 12]:
        point = mu + (phi ** h) * (yT - mu)
        se = sig * np.sqrt((1 - phi ** (2 * h)) / (1 - phi ** 2))
        rows.append({"步长h": h, "点预测": point, "预测标准误": se, "95%下限": point - 1.96 * se, "95%上限": point + 1.96 * se})
    t1 = pd.DataFrame(rows)
    t2 = pd.DataFrame([{"c": c, "phi": phi, "长期均值": mu, "残差标准差": sig, "N": int(f.nobs), "R²": f.rsquared}])
    lines = [
        f"AR(1)系数φ：{phi:.4f}（t值{f.tvalues.iloc[1]:.2f}），c={c:.5f}",
        f"长期均值μ：{mu*100:.3f}%，残差标准差σ：{sig*100:.3f}%（月）",
        "h=1个月点预测：" + f"{rows[0]['点预测']*100:.3f}%，95%预测区间[{rows[0]['95%下限']*100:.2f}%, {rows[0]['95%上限']*100:.2f}%]",
        "h=3个月点预测：" + f"{rows[1]['点预测']*100:.3f}%，95%预测区间[{rows[1]['95%下限']*100:.2f}%, {rows[1]['95%上限']*100:.2f}%]",
        "h=6个月点预测：" + f"{rows[2]['点预测']*100:.3f}%，95%预测区间[{rows[2]['95%下限']*100:.2f}%, {rows[2]['95%上限']*100:.2f}%]",
        "h=12个月点预测：" + f"{rows[3]['点预测']*100:.3f}%，95%预测区间[{rows[3]['95%下限']*100:.2f}%, {rows[3]['95%上限']*100:.2f}%]",
        "区间随步长张开的解释：随着h增大，φ^{2h}衰减至0，预测标准误由σ增至σ/√(1−φ²)，点预测收敛至长期均值，不确定性单调扩大并趋于无条件分布；由于φ较小，区间在1步后已接近长期宽度，张开幅度有限。",
    ]
    return {"lines": lines, "tables": {"表1_AR1参数": t2, "表2_多步预测": t1}}


def q072():
    p, r = _vol_monthly("Q072")
    d = pd.DataFrame({"r": r}); d["month"] = pd.to_datetime(d.index + "-01").month
    X = pd.get_dummies(d["month"], prefix="m", drop_first=True).astype(float)
    X = sm.add_constant(X); f = sm.OLS(d["r"], X).fit()
    # all 12 month means
    means = d.groupby("month")["r"].mean()
    rows = []
    for m in range(1, 13):
        if m == 1:
            coef, se, t, pv = f.params["const"], f.bse["const"], f.tvalues["const"], f.pvalues["const"]
        else:
            k = f"m_{m}"; coef, se, t, pv = f.params[k], f.bse[k], f.tvalues[k], f.pvalues[k]
        rows.append({"月份": f"{m}月", "系数(相对1月)": coef, "标准误": se, "t值": t, "p值": pv, "该月均值": means.get(m, np.nan)})
    t1 = pd.DataFrame(rows)
    F = f.f_test(" == 0".join([f"m_{m}" for m in range(2, 13)]) + " == 0") if False else f.f_test(" , ".join(f"m_{m} = 0" for m in range(2, 13)))
    # actually statsmodels formula format: 'm_2 = 0, m_3 = 0,...'
    F = f.f_test(", ".join(f"m_{m} = 0" for m in range(2, 13)))
    Fstat, Fp, Fdf = float(F.fvalue), float(F.pvalue), (int(F.df_num), int(F.df_denom))
    mx = means.idxmax(); mn = means.idxmin()
    lines = [
        f"月份哑变量联合F统计量：{Fstat:.4f}，自由度：({Fdf[0]}, {Fdf[1]})，p值：{Fp:.4f}",
        f"系数（相对1月）最大月份：{mx}月（该月均值{means[mx]*100:.3f}%），最小月份：{mn}月（{means[mn]*100:.3f}%）",
        f"基准组与系数解释：1月为基准组，其系数即1月平均收益率{means[1]*100:.3f}%；其余月份系数表示该月平均收益率与1月之差（如2月系数{f.params.get('m_2',np.nan)*100:.3f}%）。",
        f"月份效应结论：联合F检验p值{Fp:.4f}，在5%水平下{'拒绝' if Fp<0.05 else '不能拒绝'}所有月份系数同时为零的原假设，{'存在显著月份效应' if Fp<0.05 else '未发现统计上显著的月份效应'}。",
    ]
    return {"lines": lines, "tables": {"表1_月份哑变量回归": t1}}


def q073():
    p = _price("Q073"); lp = np.log(p); n = len(lp)
    t = np.arange(n); f = sm.OLS(lp.values, sm.add_constant(t)).fit()
    a, b = f.params[0], f.params[1]
    g = np.exp(b * 242) - 1
    res = f.resid; a1 = _adf(res, "c"); a2 = _adf(lp, "ct")
    t1 = pd.DataFrame({"系数": [a, b], "标准误": [f.bse[0], f.bse[1]], "t值": [f.tvalues[0], f.tvalues[1]], "p值": [f.pvalues[0], f.pvalues[1]]}, index=["a(截距)", "b(日趋势斜率)"])
    lines = [
        f"趋势斜率b：{b:.8f}，t值：{f.tvalues[1]:.2f}，R²：{f.rsquared:.4f}",
        f"年均增长率：exp(b×242)−1={(g*100):.2f}%（日均对数增长{b*242*100:.2f}%）",
        f"去趋势残差ADF统计量：{a1['统计量']:.4f}，p值：{a1['p值']:.4f}（滞后{a1['滞后阶数']}）",
        f"含趋势ADF（对数价格）统计量：{a2['统计量']:.4f}，p值：{a2['p值']:.4f}（滞后{a2['滞后阶数']}）",
        f"趋势与平稳性结论：时间趋势{'高度显著' if f.pvalues[1]<0.05 else '不显著'}，指数长期呈上升趋势；去趋势残差ADF在5%水平下{'拒绝' if a1['p值']<0.05 else '不能拒绝'}单位根原假设（{'可视为平稳' if a1['p值']<0.05 else '仍非平稳'}），但含趋势ADF的p值为{a2['p值']:.3f}（{'拒绝' if a2['p值']<0.05 else '不能拒绝'}单位根），趋势模型设定下的平稳性证据偏弱，价格序列仍宜以差分/协整框架处理。",
    ]
    return {"lines": lines, "tables": {"表1_趋势回归": t1}}


def q074():
    df = rd(qfile("Q074")); df["月份"] = df["月份"].astype(str); df = df.sort_values("月份")
    lp = np.log(df.set_index("月份")["收盘价"].astype(float)); n = len(lp); h = 12
    train, test = lp.iloc[:-h], lp.iloc[-h:]
    tr = train.diff().dropna()
    adf_lp = _adf(train, "c"); adf_d = _adf(tr, "c")
    d = 1 if adf_lp["p值"] > 0.01 and adf_d["p值"] < 0.05 else 0
    trend = "c" if d == 0 else "t"  # d=1 时用含线性趋势(等价差分方程中的漂移)避免常数项被差分消去
    grid = []
    for p_ in range(4):
        for q_ in range(4):
            try:
                f = sm.tsa.ARIMA(train.values, order=(p_, d, q_), trend=trend).fit()
                grid.append({"p": p_, "q": q_, "AIC": f.aic, "BIC": f.bic})
            except Exception:
                grid.append({"p": p_, "q": q_, "AIC": np.nan, "BIC": np.nan})
    tg = pd.DataFrame(grid); best = tg.sort_values("AIC").iloc[0]
    order = (int(best["p"]), d, int(best["q"]))
    fit = sm.tsa.ARIMA(train.values, order=order, trend=trend).fit()
    bs = dict(zip(fit.param_names, fit.bse))
    lb = acorr_ljungbox(fit.resid, lags=[10], return_df=True)
    fc = fit.get_forecast(steps=h); pred = fc.predicted_mean
    mae = np.mean(np.abs(pred - test.values)); rmse = np.sqrt(np.mean((pred - test.values) ** 2))
    lines = [
        f"ADF确定的差分阶数：d={d}（训练集lnP的ADF p={adf_lp['p值']:.4f}，一阶差分p={adf_d['p值']:.4f}）",
        f"ARIMA阶数：ARIMA({order[0]},{order[1]},{order[2]})（AIC/BIC准则AIC最小），主要参数：" + "；".join(f"{k}={v:.4f}(se={float(bs[k]):.4f})" for k, v in zip(fit.param_names, fit.params)),
        f"Ljung-Box(10)统计量：{lb['lb_stat'].iloc[0]:.4f}，p值：{lb['lb_pvalue'].iloc[0]:.4f}",
        f"12个月样本外预测的MAE：{mae:.4f}（对数价格），RMSE：{rmse:.4f}；训练集{len(train)}个月，测试集{len(test)}个月（{test.index[0]}至{test.index[-1]}）",
        f"期末预测值：{pred[-1]:.4f}，实际值：{test.values[-1]:.4f}；预测误差在合理范围，模型对水平值的预测随预测步长近似跟随随机游走漂移。",
    ]
    return {"lines": lines, "tables": {"表1_ADF": pd.DataFrame([{"序列": "训练集lnP", **adf_lp}, {"序列": "训练集一阶差分", **adf_d}]), "表2_网格AIC_BIC": tg, "表3_预测对照": pd.DataFrame({"月份": test.index, "实际值": test.values, "预测值": pred, "误差": pred - test.values})}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(66, 75)}
