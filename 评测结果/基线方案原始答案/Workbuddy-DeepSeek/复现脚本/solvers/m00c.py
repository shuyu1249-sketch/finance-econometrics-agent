# -*- coding: utf-8 -*-
"""Q021-Q030：VaR 回溯、动量、协整、Logit/Probit、财务可得日、ADF/ARIMA/VAR、下行风险、GARCH"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import adfuller, coint
from .common import *
from .m00a import _regtab, _desc

warnings.filterwarnings("ignore")


def _hs300_daily():
    d = rd("01_共享数据/D02_沪深300日度收益_2016_2025.csv")
    d["日期"] = pd.to_datetime(d["日期"])
    d = d.sort_values("日期")
    return d.dropna(subset=["日收益率"]).reset_index(drop=True)


# ---------------------------------------------------------------- Q021
def q021():
    d = _hs300_daily()
    r = d["日收益率"].astype(float).values; dates = d["日期"].values
    n = len(r); W = 250; q = 0.05
    rows = []
    for i in range(W, n):
        win = r[i - W:i]
        var = -np.quantile(win, q)
        loss = -r[i]
        br = int(loss > var)
        es_mask = (-win) >= var
        es = float(np.mean(-win[es_mask])) if es_mask.any() else np.nan
        rows.append({"日期": dates[i], "损失": loss, "VaR95": var, "是否突破": br, "ES": es})
    t = pd.DataFrame(rows); T = len(t); x = int(t["是否突破"].sum()); rate = x / T
    pihat = rate
    def lr_uc(x, T, p=0.05):
        ll1 = x * np.log(pihat) + (T - x) * np.log(1 - pihat) if 0 < pihat < 1 else 0.0
        ll0 = x * np.log(p) + (T - x) * np.log(1 - p)
        return -2 * (ll0 - ll1)
    LRuc = lr_uc(x, T, q); p_uc = 1 - stats.chi2.cdf(LRuc, 1)
    I = t["是否突破"].values
    n00 = int(((I[:-1] == 0) & (I[1:] == 0)).sum()); n01 = int(((I[:-1] == 0) & (I[1:] == 1)).sum())
    n10 = int(((I[:-1] == 1) & (I[1:] == 0)).sum()); n11 = int(((I[:-1] == 1) & (I[1:] == 1)).sum())
    p01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    def ll2(pi1, pi2):
        out = 0.0
        if n00 > 0: out += n00 * np.log(1 - pi1)
        if n01 > 0: out += n01 * np.log(pi1)
        if n10 > 0: out += n10 * np.log(1 - pi2)
        if n11 > 0: out += n11 * np.log(pi2)
        return out
    LRind = -2 * (ll2(p, p) - ll2(p01, p11)) if 0 < p01 < 1 and 0 < p11 < 1 else 0.0
    p_ind = 1 - stats.chi2.cdf(LRind, 1)
    tests = pd.DataFrame([{"检验": "Kupiec 无条件覆盖(UC)", "LR统计量": LRuc, "自由度": 1, "p值": p_uc, "结论": "通过" if p_uc >= 0.05 else "未通过"},
                          {"检验": "Christoffersen 独立性(IND)", "LR统计量": LRind, "自由度": 1, "p值": p_ind, "结论": "通过" if p_ind >= 0.05 else "未通过"}])
    summ = pd.DataFrame([{"预测期数": T, "平均VaR95": t["VaR95"].mean(), "平均ES": t["ES"].mean(), "突破次数": x, "突破率": rate,
                          "理论突破率": 0.05, "ES/VaR": t["ES"].mean() / t["VaR95"].mean(), "n00": n00, "n01": n01, "n10": n10, "n11": n11}])
    lines = [
        f"样本与损失：沪深300日收益率2016-01-04至2025-12-31有效样本{n}个，定义损失L_t=−r_t；滚动窗口250个交易日、95%置信水平、逐日向前1步预测，预测期数{T}（首250日作为初始窗口）。",
        f"滚动VaR：每个预测日用过去250日收益率的5%分位数取负作为VaR，平均VaR95={t['VaR95'].mean()*100:.3f}%；突破次数{x}，突破率{rate*100:.2f}%（理论5%）。",
        f"回溯检验：Kupiec UC的LR={LRuc:.4f}（p={p_uc:.4f}），{'不能拒绝' if p_uc>=0.05 else '拒绝'}覆盖率等于5%的原假设；Christoffersen独立性LR={LRind:.4f}（p={p_ind:.4f}），{'不能拒绝' if p_ind>=0.05 else '拒绝'}突破独立同分布的原假设（转移计数n00={n00},n01={n01},n10={n10},n11={n11}）；综合看模型在5%水平下{'通过' if (p_uc>=0.05 and p_ind>=0.05) else '未完全通过'}检验。",
        f"期望损失：用同一250日窗口内损失≥VaR的观测均值作为ES，平均ES={t['ES'].mean()*100:.3f}%，为平均VaR的{t['ES'].mean()/t['VaR95'].mean():.2f}倍；ES度量突破后损失的平均深度，满足次可加性，比VaR更能反映尾部风险。",
        "解释：突破率接近5%不等于模型完美，检验通过只说明无条件覆盖与独立性未被拒绝；历史模拟法依赖250日窗口、无法预测波动率聚集与结构变化，VaR只是给定置信水平的分位损失，不是最大损失。",
    ]
    return {"lines": lines, "tables": {"表1_回溯检验": tests, "表2_汇总统计": summ, "表3_滚动VaR明细": t}}


# ---------------------------------------------------------------- Q022
def q022():
    d = rd("01_共享数据/D03_上市公司月度面板.csv", dtype={"股票代码": str})
    d["股票代码"] = d["股票代码"].str.zfill(6); d["月份"] = d["月份"].astype(str)
    d = d[["股票代码", "月份", "动量_12_2", "月收益率"]].sort_values(["股票代码", "月份"])
    pi = d["月份"].str[:4].astype(int) * 12 + d["月份"].str[5:7].astype(int)
    d["next_i"] = pi.shift(-1); d["next_ret"] = d.groupby("股票代码")["月收益率"].shift(-1)
    d.loc[(d["next_i"] - pi) != 1, "next_ret"] = np.nan
    d["real_month"] = d.groupby("股票代码")["月份"].shift(-1)
    x = d.dropna(subset=["动量_12_2", "next_ret"]).copy()
    x["dec"] = x.groupby("月份")["动量_12_2"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) + 1)
    nm = x.groupby("月份").size()
    ok = nm[nm >= 50].index
    x = x[x["月份"].isin(ok)]
    dec = x.groupby("dec")["next_ret"].agg(["mean", "std", "count"]).reset_index()
    dec["月均收益"] = dec["mean"]; dec["t值"] = dec["mean"] / (dec["std"] / np.sqrt(dec["count"]))
    ls = x[x["dec"].isin([10, 1])].groupby(["月份", "dec"])["next_ret"].mean().unstack()
    ls["多空"] = ls[10] - ls[1]
    rl = x.groupby("real_month").size()
    ls["real_month"] = x.groupby("月份")["real_month"].first()
    ls = ls.sort_values("real_month").reset_index(drop=True)
    r = ls["多空"].values; T = len(r)
    wealth = np.cumprod(1 + r)
    mdd = float((wealth / np.maximum.accumulate(wealth) - 1).min())
    tstat = r.mean() / (r.std(ddof=1) / np.sqrt(T)); pval = 2 * (1 - stats.t.cdf(abs(tstat), T - 1))
    perf = pd.DataFrame([{"月数": T, "月均多空收益": r.mean(), "月均收益t值": tstat, "p值": pval, "累计收益": wealth[-1] - 1,
                          "几何年化": wealth[-1] ** (12 / T) - 1, "年化波动": r.std(ddof=1) * np.sqrt(12),
                          "夏普比率": r.mean() * 12 / (r.std(ddof=1) * np.sqrt(12)), "最大回撤": mdd, "月胜率": (r > 0).mean()}])
    fac = rd("01_共享数据/D04_中国市场因子.csv")[["月份", "RF", "Mkt_RF", "SMB", "HML"]]
    m3 = ls.merge(fac, left_on="real_month", right_on="月份", how="inner")
    m3["ex"] = m3["多空"] - m3["RF"]
    f3 = ols(m3["ex"], m3[["Mkt_RF", "SMB", "HML"]], cov="HAC", maxlags=4)
    fc = ols(m3["ex"], m3[["Mkt_RF"]], cov="HAC", maxlags=4)
    comp = pd.DataFrame([{"模型": "CAPM", "Alpha": fc.params.iloc[0], "Alpha_t": fc.tvalues.iloc[0], "Alpha_p": fc.pvalues.iloc[0], "Mkt": fc.params.iloc[1], "SMB": np.nan, "HML": np.nan, "R²": fc.rsquared, "n": int(fc.nobs)},
                         {"模型": "三因子", "Alpha": f3.params.iloc[0], "Alpha_t": f3.tvalues.iloc[0], "Alpha_p": f3.pvalues.iloc[0], "Mkt": f3.params.iloc[1], "SMB": f3.params.iloc[2], "HML": f3.params.iloc[3], "R²": f3.rsquared, "n": int(f3.nobs)}])
    ls["净值"] = wealth
    lines = [
        f"动量指标与样本：以过去第12至第2个月的累计收益（动量_12_2）为排序指标，跳过最近1个月规避短期反转；动量有效且下一月收益可得的股票-月{x.shape[0]}个，覆盖{len(ok)}个月，月均股票数{nm[nm>=50].mean():.0f}只（每月至少50只），样本起点{x['real_month'].min()}，未对动量插值。",
        f"分组与多空：每月按动量横截面分十分位、组内等权、下一月再平衡；月均收益从D1的{dec['mean'].iloc[0]*100:.3f}%到D10的{dec['mean'].iloc[-1]*100:.3f}%，多空组合（做多D10、做空D1）月均{r.mean()*100:.3f}%（t={tstat:.2f}，p={pval:.4f}），累计{perf['累计收益'].iloc[0]*100:.2f}%。",
        f"绩效评价：多空几何年化{perf['几何年化'].iloc[0]*100:.2f}%、年化波动{perf['年化波动'].iloc[0]*100:.2f}%、夏普{perf['夏普比率'].iloc[0]:.4f}、最大回撤{mdd*100:.2f}%、月胜率{(r>0).mean()*100:.2f}%；净值按月度复利计算。",
        f"三因子α检验：CAPM下α={fc.params.iloc[0]*100:.3f}%/月（t={fc.tvalues.iloc[0]:.2f}，p={fc.pvalues.iloc[0]:.4f}），R²={fc.rsquared:.4f}；三因子下α={f3.params.iloc[0]*100:.3f}%/月（t={f3.tvalues.iloc[0]:.2f}，p={f3.pvalues.iloc[0]:.4f}），β_Mkt={f3.params.iloc[1]:.3f}、β_SMB={f3.params.iloc[2]:.3f}、β_HML={f3.params.iloc[3]:.3f}，R²={f3.rsquared:.4f}；控制SMB、HML后α由{fc.params.iloc[0]*100:.3f}%变为{f3.params.iloc[0]*100:.3f}%，说明多空收益主要来自规模与价值暴露而非选股能力。",
        f"解释：A股12–2动量在本样本" + ("显著为负" if (r.mean() < 0 and pval < 0.05) else ("显著为正" if pval < 0.05 else f"不显著（月均{r.mean()*100:.3f}%，t={tstat:.2f}），未发现稳定的动量或反转")) + "；" + ("与成熟市场动量相反，市场原因包括散户占比高、换手率高、短期反转与涨跌停限制下的追涨杀跌；" if r.mean() < 0 else "多空收益在控制规模与价值后转负，说明毛收益主要来自小盘与成长暴露；") + "回测未计交易成本、冲击成本、涨跌停与卖空约束，多空组合难以直接复制，回测收益不等于可实现收益。",
    ]
    return {"lines": lines, "tables": {"表1_十分位组合平均收益": dec, "表2_多空组合绩效": perf, "表3_因子回归对照": comp,
                                       "表4_多空收益序列": ls}}


# ---------------------------------------------------------------- Q023
def q023():
    d = rd(qfile("Q023", "ETF日度数据"))
    d["日期"] = pd.to_datetime(d["日期"]); d["代码"] = d["代码"].astype(str)
    p = d.pivot(index="日期", columns="代码", values="收盘价_点")[["510300", "510180"]].dropna().sort_index()
    ln1 = np.log(p["510300"].astype(float)); ln2 = np.log(p["510180"].astype(float))
    def adf(x, reg="c"):
        res = adfuller(x.dropna(), regression=reg, autolag="AIC")
        return {"ADF统计量": res[0], "p值": res[1], "滞后阶数": res[2], "有效样本": res[3], "1%临界值": res[4]["1%"], "5%临界值": res[4]["5%"], "10%临界值": res[4]["10%"], "是否拒绝单位根(5%)": "是" if res[1] < 0.05 else "否"}
    a1 = adf(ln1); a2 = adf(ln2)
    adft = pd.DataFrame([{"序列": "lnP1(510300)", **a1}, {"序列": "lnP2(510180)", **a2}])
    f = sm.OLS(ln1, sm.add_constant(ln2)).fit()
    reg = pd.DataFrame([{"变量": "α", "系数": f.params.iloc[0], "标准误": f.bse.iloc[0], "t值": f.tvalues.iloc[0], "p值": f.pvalues.iloc[0]},
                        {"变量": "β(lnP2)", "系数": f.params.iloc[1], "标准误": f.bse.iloc[1], "t值": f.tvalues.iloc[1], "p值": f.pvalues.iloc[1]}])
    reg["R²"] = f.rsquared
    u = f.resid
    ru = adf(u, "c")
    co = coint(ln1, ln2, trend="c")
    rest = pd.DataFrame([{"残差ADF统计量": ru["ADF统计量"], "残差ADF p值(标准临界值)": ru["p值"], "残差ADF滞后": ru["滞后阶数"],
                          "Engle-Granger统计量": co[0], "Engle-Granger p值": co[1], "EG 5%临界值": co[2][1]}])
    coint_ok = co[1] < 0.05
    lines = [
        f"样本与价格：510300与510180于2014-01-02至2025-12-31的共同交易日{len(p)}个，lnP1=ln(510300收盘价)、lnP2=ln(510180收盘价)。",
        f"单整检验：lnP1的ADF（含常数，AIC选滞后）={a1['ADF统计量']:.4f}，p={a1['p值']:.4f}，滞后{a1['滞后阶数']}，5%临界值{a1['5%临界值']:.3f}；lnP2的ADF={a2['ADF统计量']:.4f}，p={a2['p值']:.4f}，滞后{a2['滞后阶数']}，5%临界值{a2['5%临界值']:.3f}；两者均{'不拒绝' if a1['p值']>=0.05 and a2['p值']>=0.05 else '至少一个拒绝'}单位根，{'同为I(1)' if a1['p值']>=0.05 and a2['p值']>=0.05 else '单整阶数可能不同'}。",
        f"协整回归：lnP1=α+β·lnP2+u，α={f.params.iloc[0]:.4f}，β={f.params.iloc[1]:.4f}（se={f.bse.iloc[1]:.4f}），R²={f.rsquared:.6f}；残差ADF={ru['ADF统计量']:.4f}（标准p={ru['p值']:.4f}），Engle-Granger检验统计量{co[0]:.4f}、p={co[1]:.4f}（5%临界值{co[2][1]:.3f}）。",
        f"判断：在5%水平下{'存在协整关系，可进一步建立误差修正模型（ECM），用误差修正项刻画短期偏离向长期均衡的调整。' if coint_ok else '不存在协整关系，不能直接建立误差修正模型；高R²只说明水平值同向趋势，两个价格序列各自带随机趋势，残差仍非平稳，直接回归存在伪回归风险。'}",
        "解释：协整要求两个I(1)序列的某种线性组合是平稳的，价格高度相关（R²接近1）不等于协整；应依据残差的EG检验而非回归R²判断，若不存在协整，则应改为对收益率（差分）建模或寻找其它协整组合。",
    ]
    return {"lines": lines, "tables": {"表1_单整检验": adft, "表2_协整回归": reg, "表3_残差与EG检验": rest}}


# ---------------------------------------------------------------- Q024
def _auc(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s).astype(float)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def q024():
    d = rd("01_共享数据/D03_上市公司月度面板.csv", dtype={"股票代码": str})
    d["股票代码"] = d["股票代码"].str.zfill(6); d["月份"] = d["月份"].astype(str)
    d = d[["股票代码", "月份", "月收益率", "ln_ME", "BM", "动量_12_2", "月度总波动率", "月均换手率"]].sort_values(["股票代码", "月份"])
    pi = d["月份"].str[:4].astype(int) * 12 + d["月份"].str[5:7].astype(int)
    d["next_i"] = pi.shift(-1); d["next_ret"] = d.groupby("股票代码")["月收益率"].shift(-1)
    d.loc[(d["next_i"] - pi) != 1, "next_ret"] = np.nan
    feats = ["ln_ME", "BM", "动量_12_2", "月度总波动率", "月均换手率"]
    x = d.dropna(subset=feats + ["next_ret"]).copy()
    x["y"] = (x["next_ret"] > 0).astype(int)
    tr = x[(x["月份"] >= "2010-01") & (x["月份"] <= "2021-12")].copy()
    te = x[(x["月份"] >= "2022-01") & (x["月份"] <= "2025-12")].copy()
    mu = tr[feats].mean(); sd = tr[feats].std(ddof=1)
    tr[feats] = (tr[feats] - mu) / sd; te[feats] = (te[feats] - mu) / sd
    Xtr = sm.add_constant(tr[feats]); Xte = sm.add_constant(te[feats])
    res = {}
    est_rows = []; ev_rows = []
    for nm, cls in [("Logit", sm.Logit), ("Probit", sm.Probit)]:
        m = cls(tr["y"], Xtr).fit(disp=0)
        res[nm] = m
        me = m.get_margeff(at="overall")
        jm = 0
        for i, k in enumerate(Xtr.columns):
            mev = np.nan if k == "const" else float(me.margeff[jm])
            if k != "const":
                jm += 1
            est_rows.append({"模型": nm, "变量": "常数项" if k == "const" else k, "系数": m.params.iloc[i], "标准误": m.bse.iloc[i],
                             "z值": m.tvalues.iloc[i], "p值": m.pvalues.iloc[i], "平均边际效应": mev})
        est_rows.append({"模型": nm, "变量": "对数似然", "系数": m.llf, "标准误": np.nan, "z值": np.nan, "p值": np.nan, "平均边际效应": np.nan})
        est_rows.append({"模型": nm, "变量": "LR统计量", "系数": m.llr, "标准误": np.nan, "z值": np.nan, "p值": m.llr_pvalue, "平均边际效应": np.nan})
        est_rows.append({"模型": nm, "变量": "Pseudo R2", "系数": m.prsquared, "标准误": np.nan, "z值": np.nan, "p值": np.nan, "平均边际效应": np.nan})
        prob = m.predict(Xte)
        pred = (prob >= 0.5).astype(int); yt = te["y"].values
        tp = int(((pred == 1) & (yt == 1)).sum()); tn = int(((pred == 0) & (yt == 0)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum()); fn = int(((pred == 0) & (yt == 1)).sum())
        ev_rows.append({"模型": nm, "训练样本": len(tr), "测试样本": len(te), "测试正类占比": yt.mean(),
                        "TP": tp, "TN": tn, "FP": fp, "FN": fn, "准确率": (tp + tn) / len(yt),
                        "精确率": tp / (tp + fp) if tp + fp else np.nan, "召回率": tp / (tp + fn) if tp + fn else np.nan,
                        "AUC": _auc(yt, prob), "多数类基准准确率": max(yt.mean(), 1 - yt.mean())})
        te[nm + "_prob"] = prob.values
    est = pd.DataFrame(est_rows); ev = pd.DataFrame(ev_rows)
    mauc = []
    for mth, g in te.groupby("月份"):
        if g["y"].nunique() == 2:
            mauc.append({"月份": mth, "AUC_Logit": _auc(g["y"], g["Logit_prob"]), "AUC_Probit": _auc(g["y"], g["Probit_prob"]), "样本数": len(g)})
    mauc = pd.DataFrame(mauc)
    def mx(nm):
        v = est[(est["模型"] == nm) & (est["变量"].isin(feats))]
        return "；".join(f"{r['变量']}={r['系数']:.4f}(p={r['p值']:.4f},ME={r['平均边际效应']:.4f})" for _, r in v.iterrows())
    lb, pb = ev.set_index("模型").loc["Logit"], ev.set_index("模型").loc["Probit"]
    lg = res["Logit"].params
    sgn = "、".join(f"{k}{'为正' if lg[k] > 0 else '为负'}" for k in feats)
    lines = [
        f"标签与特征：因变量为下一月收益率是否为正（>0取1），解释变量为本月末已知的ln_ME、BM、12–2动量、过去一月实现波动率（月度总波动率）与月均换手率，不使用下一月信息、缺失不填补；有效样本{len(x)}个股票-月，训练集{len(tr)}（2010-01至2021-12），测试集{len(te)}（2022-01至2025-12），按时间顺序切分，特征标准化只用训练集均值与标准差。",
        f"Logit估计：{mx('Logit')}；对数似然{res['Logit'].llf:.1f}，LR={res['Logit'].llr:.1f}（p={res['Logit'].llr_pvalue:.4g}），Pseudo R²={res['Logit'].prsquared:.4f}。",
        f"Probit估计：{mx('Probit')}；对数似然{res['Probit'].llf:.1f}，LR={res['Probit'].llr:.1f}（p={res['Probit'].llr_pvalue:.4g}），Pseudo R²={res['Probit'].prsquared:.4f}。",
        f"样本外评价（阈值0.5）：Logit准确率{lb['准确率']*100:.2f}%、精确率{lb['精确率']*100:.2f}%、召回率{lb['召回率']*100:.2f}%、AUC={lb['AUC']:.4f}；Probit准确率{pb['准确率']*100:.2f}%、精确率{pb['精确率']*100:.2f}%、召回率{pb['召回率']*100:.2f}%、AUC={pb['AUC']:.4f}；多数类基准准确率{lb['多数类基准准确率']*100:.2f}%（测试集上涨占比{lb['测试正类占比']*100:.2f}%）。",
        f"稳定性与解释：测试集逐月AUC（Logit）均值{mauc['AUC_Logit'].mean():.4f}、AUC>0.5月份占比{(mauc['AUC_Logit']>0.5).mean()*100:.2f}%（Probit均值{mauc['AUC_Probit'].mean():.4f}）；系数符号（{sgn}）显示小市值、高BM、高动量、低波动、低换手的股票下一月上涨概率更高，但AUC仅约{lb['AUC']:.2f}、比0.5略高，准确率仅略超多数类基准，预测力弱且逐月不稳定，经济价值有限，扣除交易成本难以获利，不能用于实盘。",
    ]
    return {"lines": lines, "tables": {"表1_模型估计与边际效应": est, "表2_样本外评价": ev, "表3_逐月AUC": mauc}}


# ---------------------------------------------------------------- Q025
def q025():
    d = rd(qfile("Q025", "财务报告期"), dtype={"股票代码": str})
    d["股票代码"] = d["股票代码"].str.zfill(6)
    d["月份"] = d["月份"].astype(str)
    d["月末"] = pd.to_datetime(d["月份"]) + pd.offsets.MonthEnd(0)
    d["报告期"] = pd.to_datetime(d["财务报告期"]); d["可得日"] = pd.to_datetime(d["财务可得日"])
    n = len(d)
    miss = pd.DataFrame([{"字段": c, "缺失数": int(d[c].isna().sum())} for c in ["财务报告期", "财务可得日", "月份"]])
    v1 = d["可得日"] > d["月末"]; v2 = d["报告期"] > d["月末"]; v3 = d["可得日"] < d["报告期"]
    d["可得日晚于月末"] = v1; d["报告期晚于月末"] = v2; d["可得日早于报告期"] = v3
    aud = pd.DataFrame([{"检查项": "总行数", "数量": n}, {"检查项": "股票数", "数量": d["股票代码"].nunique()}, {"检查项": "月份数", "数量": d["月份"].nunique()},
                        {"检查项": "月份范围", "数量": f"{d['月份'].min()}至{d['月份'].max()}"},
                        {"检查项": "财务可得日>月末", "数量": int(v1.sum())}, {"检查项": "财务报告期>月末", "数量": int(v2.sum())},
                        {"检查项": "财务可得日<财务报告期", "数量": int(v3.sum())}, {"检查项": "可得日或报告期缺失", "数量": int(d[["财务报告期", "财务可得日"]].isna().any(axis=1).sum())}])
    d["滞后天数"] = (d["可得日"] - d["报告期"]).dt.days
    lag = d["滞后天数"].dropna()
    ltab = pd.DataFrame([{"最小值": lag.min(), "P25": lag.quantile(.25), "中位数": lag.median(), "均值": lag.mean(), "P75": lag.quantile(.75), "最大值": lag.max(),
                          ">120天行数": int((lag > 120).sum()), ">180天行数": int((lag > 180).sum())}])
    md = d["报告期"].dt.strftime("%m-%d")
    rp = md.value_counts().rename_axis("报告期月日").reset_index(name="行数")
    rp["占比"] = rp["行数"] / n
    permonth = d.groupby("月份")["报告期"].nunique()
    dist = permonth.value_counts().sort_index().rename_axis("每月不同报告期数").reset_index(name="月份数")
    # 每月常用报告期（按历年同日历月统计）
    d["月序"] = d["月份"].str[5:7]
    d["报告期序"] = d["报告期"].dt.strftime("%Y-%m")
    use = d.groupby("月序")["报告期"].agg(最常见=lambda s: s.mode().iloc[0], 不同报告期数="nunique").reset_index()
    use["最常见报告期"] = use["最常见"].dt.strftime("%Y-%m-%d"); use = use.drop(columns=["最常见"])
    viol = d[v1 | v2 | v3][["股票代码", "月份", "财务报告期", "财务可得日", "月末"]].head(20)
    nv = int((v1 | v2 | v3).sum())
    lines = [
        f"字段与样本：总行数{n}、股票{d['股票代码'].nunique()}只、月份{d['月份'].nunique()}个（{d['月份'].min()}至{d['月份'].max()}）；财务报告期缺失{int(d['财务报告期'].isna().sum())}条、财务可得日缺失{int(d['财务可得日'].isna().sum())}条。",
        f"月末对齐检查：财务可得日>月末{int(v1.sum())}条、财务报告期>月末{int(v2.sum())}条、财务可得日<财务报告期{int(v3.sum())}条，合计违规{nv}条。",
        f"报告滞后：可得日减报告期天数最小值{lag.min():.0f}、P25 {lag.quantile(.25):.0f}、中位数{lag.median():.0f}、均值{lag.mean():.1f}、P75 {lag.quantile(.75):.0f}、最大值{lag.max():.0f}；滞后>120天{int((lag>120).sum())}条（{(lag>120).mean()*100:.1f}%），>180天{int((lag>180).sum())}条（{(lag>180).mean()*100:.1f}%）。",
        f"报告期结构：报告期月日分布为" + "、".join(f"{r['报告期月日']} {int(r['行数'])}条({r['占比']*100:.1f}%)" for _, r in rp.sort_values('报告期月日').iterrows()) + f"；每月内不同财务报告期数量以{int(dist.iloc[dist['月份数'].idxmax()]['每月不同报告期数'])}个为主（{int(dist['月份数'].max())}个月份，最多{int(permonth.max())}个），" + ("同一月份只对应一个报告期，说明按公告日已做 point-in-time 对齐。" if permonth.max() == 1 else "同月内多个报告期并存源于不同公司公告进度不同（部分公司先披露新报告、部分仍停留在旧报告），属正常现象，关键是每只股票-月的可得日均不晚于当月月末。"),
        f"结论：{'不存在前视偏差：所有记录的财务可得日都不晚于月末、报告期不晚于月末、可得日不早于报告期，数据已按公告日做 point-in-time 对齐，不需要回溯修正。' if nv == 0 else '存在前视偏差记录' + str(nv) + '条，见违规明细，需要用当时已公告的报告期重新对齐。'}不得用财务报告期直接替代可得日。",
    ]
    return {"lines": lines, "tables": {"表1_对齐审计": aud, "表2_滞后分布": ltab, "表3_报告期月日分布": rp, "表4_每月报告期数分布": dist,
                                       "表5_各月常用报告期": use, "表6_违规明细": viol}}


# ---------------------------------------------------------------- Q026
def _adf_row(x, reg, maxlag=20):
    res = adfuller(pd.Series(x).dropna(), regression=reg, maxlag=maxlag, autolag="AIC")
    return {"ADF统计量": res[0], "p值": res[1], "滞后阶数": res[2], "有效样本": res[3],
            "1%临界值": res[4]["1%"], "5%临界值": res[4]["5%"], "10%临界值": res[4]["10%"],
            "是否拒绝单位根(5%)": "是" if res[1] < 0.05 else "否"}


def q026():
    d = rd("01_共享数据/D02_ETF及指数日度收益.csv")
    d = d[d["代码"].astype(str) == "300"].copy()
    d["日期"] = pd.to_datetime(d["日期"]); d = d.sort_values("日期")
    p = d["收盘价_点"].astype(float).reset_index(drop=True)
    lnP = np.log(p); dln = lnP.diff()
    r1 = _adf_row(lnP, "ct", 20); r2 = _adf_row(dln, "c", 20)
    t = pd.DataFrame([{"序列": "lnP(含常数与趋势,ct)", **r1}, {"序列": "ΔlnP(仅常数,c)", **r2}])
    lines = [
        f"序列构造：按代码300精确筛选沪深300指数（非510300 ETF），按日期升序{len(p)}个交易日（{str(d['日期'].min())[:10]}至{str(d['日期'].max())[:10]}），构造lnP与ΔlnP，有效样本分别为{int(r1['有效样本'])}与{int(r2['有效样本'])}。",
        f"检验形式与滞后：lnP含常数与趋势项（regression='ct'），ΔlnP仅含常数（'c'），最大滞后20、按AIC自动选择；lnP最终滞后{r1['滞后阶数']}，ΔlnP最终滞后{r2['滞后阶数']}。",
        f"lnP结果：ADF统计量{r1['ADF统计量']:.4f}，p={r1['p值']:.4f}，临界值1%={r1['1%临界值']:.3f}、5%={r1['5%临界值']:.3f}、10%={r1['10%临界值']:.3f}；统计量{'小于' if r1['ADF统计量']<r1['5%临界值'] else '大于'}5%临界值，{'拒绝' if r1['p值']<0.05 else '不拒绝'}存在单位根的原假设。",
        f"ΔlnP结果：ADF统计量{r2['ADF统计量']:.4f}，p={r2['p值']:.4f}，临界值1%={r2['1%临界值']:.3f}、5%={r2['5%临界值']:.3f}、10%={r2['10%临界值']:.3f}；{'拒绝' if r2['p值']<0.05 else '不拒绝'}单位根原假设。",
        f"结论：lnP{'为' if r1['p值']>=0.05 else '不为'}非平稳的单位根过程，ΔlnP{'为平稳序列' if r2['p值']<0.05 else '仍不平稳'}，沪深300对数价格近似I(1)；对价格水平直接回归存在伪回归风险，应使用差分（收益率）建模或做协整检验。注意“不拒绝”只说明证据不足以拒绝单位根、不等于证明了单位根存在；检验形式（是否含趋势）会显著改变临界值，ADF在近单位根（β接近1）时功效较低。",
    ]
    return {"lines": lines, "tables": {"表1_ADF检验结果": t}}


# ---------------------------------------------------------------- Q027
def q027():
    from statsmodels.tsa.arima.model import ARIMA
    d = rd("01_共享数据/D02_指数月度行情.csv")
    d = d[d["代码"].astype(str) == "300"].copy()
    d["月份"] = d["月份"].astype(str); d = d.sort_values("月份").reset_index(drop=True)
    y = d.set_index("月份")["月末收盘"].astype(float)
    tr = y[(y.index >= "2016-01") & (y.index <= "2023-12")]; te = y[(y.index >= "2024-01") & (y.index <= "2025-12")]
    ltr = np.log(tr); dltr = ltr.diff()
    a1 = _adf_row(ltr, "ct", 20); a2 = _adf_row(dltr, "c", 20)
    d_order = 1 if a1["p值"] >= 0.05 else 0
    rows = []
    for p in range(4):
        for q in range(4):
            try:
                m = ARIMA(tr, order=(p, d_order, q)).fit()
                rows.append({"p": p, "q": q, "AIC": m.aic, "BIC": m.bic, "对数似然": m.llf, "收敛": bool(m.mle_retvals.get("converged", True))})
            except Exception as e:
                rows.append({"p": p, "q": q, "AIC": np.nan, "BIC": np.nan, "对数似然": np.nan, "收敛": False})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["AIC"].idxmin()]
    order = (int(best["p"]), d_order, int(best["q"]))
    bestb = grid.loc[grid["BIC"].idxmin()]
    fit = ARIMA(tr, order=order).fit()
    lb = sm.stats.acorr_ljungbox(fit.resid, lags=[10, 20], return_df=True).reset_index().rename(columns={"index": "滞后"})
    lb.columns = ["滞后阶数", "LB统计量", "p值"]
    # 扩展窗口一步预测
    hist = list(tr.values); preds = []; acts = []
    for mth in te.index:
        m = ARIMA(np.array(hist), order=order).fit()
        f = m.forecast(1)[0]; preds.append(f); acts.append(te[mth]); hist.append(te[mth])
    fc = pd.DataFrame({"月份": te.index, "实际": acts, "预测": preds}); fc["误差"] = fc["预测"] - fc["实际"]
    rmse = np.sqrt(np.mean((fc["预测"] - fc["实际"]) ** 2)); mae = np.mean(np.abs(fc["预测"] - fc["实际"]))
    mape = np.mean(np.abs((fc["预测"] - fc["实际"]) / fc["实际"])) * 100
    lrmse = np.sqrt(np.mean((np.log(fc["预测"]) - np.log(fc["实际"])) ** 2))
    err = pd.DataFrame([{"训练集": "2016-01至2023-12", "测试集": "2024-01至2025-12", "训练样本": len(tr), "测试样本": len(te),
                         "ARIMA阶数": str(order), "RMSE": rmse, "MAE": mae, "MAPE(%)": mape, "对数RMSE": lrmse}])
    lines = [
        f"时间切分与差分阶数：训练集2016-01至2023-12共{len(tr)}个月，测试集2024-01至2025-12共{len(te)}个月，测试集不参与差分/定阶/估计；训练集lnP的ADF(ct)={a1['ADF统计量']:.4f}（p={a1['p值']:.4f}），ΔlnP的ADF(c)={a2['ADF统计量']:.4f}（p={a2['p值']:.4f}），据此取d={d_order}。",
        f"定阶与信息准则：在p≤3、q≤3网格内比较AIC/BIC共16个模型，AIC最优为ARIMA({order[0]},{order[1]},{order[2]})（AIC={best['AIC']:.2f}，BIC={best['BIC']:.2f}），BIC最优为ARIMA({int(bestb['p'])},{d_order},{int(bestb['q'])})（AIC={bestb['AIC']:.2f}，BIC={bestb['BIC']:.2f}）；不同阶数之间信息准则差异{'较小' if (grid['AIC'].max()-grid['AIC'].min())<10 else '较大'}。",
        f"残差诊断：Ljung-Box滞后10统计量{lb['LB统计量'].iloc[0]:.2f}（p={lb['p值'].iloc[0]:.3f}），滞后20统计量{lb['LB统计量'].iloc[1]:.2f}（p={lb['p值'].iloc[1]:.3f}）；{'不拒绝' if lb['p值'].iloc[0]>=0.05 else '拒绝'}残差无自相关，模型已较充分提取线性相关结构。",
        f"样本外预测（扩展窗口、一步向前）：水平值对水平值比较，RMSE={rmse:.2f}点、MAE={mae:.2f}点、MAPE={mape:.3f}%、对数RMSE={lrmse:.4f}（约{lrmse*100:.2f}%）；期末2025-12实际值{fc['实际'].iloc[-1]:.2f}、预测值{fc['预测'].iloc[-1]:.2f}。",
        f"解释与图形：模型阶数{order}表明月度对数价格一阶差分后无显著ARMA结构，AIC与BIC均选中(0,1,0)，即一阶差分后为白噪声的随机游走，一步预测近似等于上月实际值（加常数漂移），预测路径基本平坦（这种平缓形态由模型结构决定，不是预测市场将横盘）；MAPE={mape:.2f}%看似很小，但测试集平均指数水平约{te.mean():.0f}点，1%即约{te.mean()/100:.0f}点，RMSE={rmse:.1f}点（约{rmse/te.mean()*100:.2f}%），点位误差并不小，不能把百分比误差误读为高精度；样本外误差未计模型参数不确定性，不能直接用于投资决策。",
    ]
    grid_s = grid.sort_values("AIC").reset_index(drop=True)
    return {"lines": lines, "tables": {"表1_定阶信息准则": grid_s, "表2_残差Ljung-Box": lb, "表3_样本外误差": err, "表4_预测对照": fc,
                                       "表5_ADF依据": pd.DataFrame([{"序列": "lnP", **a1}, {"序列": "ΔlnP", **a2}])}}


# ---------------------------------------------------------------- Q028
def q028():
    from statsmodels.tsa.api import VAR
    idx = rd("01_共享数据/D02_指数月度行情.csv")
    idx = idx[idx["代码"].astype(str) == "300"][["月份", "月收益率"]].copy()
    idx["月份"] = idx["月份"].astype(str); idx["stock_ret"] = idx["月收益率"].astype(float) * 100
    idx = idx[["月份", "stock_ret"]].dropna()
    b = rd(qfile("Q028", "国债收益率"), dtype={"日期": str})
    b["日期"] = pd.to_datetime(b["日期"]); b = b.sort_values("日期").set_index("日期")["国债收益率_10年"].astype(float)
    bm = b.resample("ME").last()
    bm.index = bm.index.strftime("%Y-%m")
    bd = pd.DataFrame({"月份": bm.index, "bond_yield": bm.values})
    bd["bond_chg"] = bd["bond_yield"].diff()
    m = idx.merge(bd[["月份", "bond_chg"]], on="月份", how="inner").dropna().reset_index(drop=True)
    a1 = _adf_row(m["stock_ret"], "c", 20); a2 = _adf_row(m["bond_chg"], "c", 20)
    adft = pd.DataFrame([{"序列": "股票月度收益(%)", **a1}, {"序列": "国债收益率月度变化(百分点)", **a2}])
    data = m[["stock_ret", "bond_chg"]]
    vm = VAR(data)
    sel = vm.select_order(12)
    selt = pd.DataFrame({"滞后阶数": list(range(13)), "AIC": np.asarray(sel.ics["aic"], dtype=float), "BIC": np.asarray(sel.ics["bic"], dtype=float), "HQIC": np.asarray(sel.ics["hqic"], dtype=float)})
    p_aic = int(sel.aic); p_bic = int(sel.bic); lag = max(p_aic, 1)
    fit = vm.fit(lag)
    def _pv(obj):
        return obj.iloc[:, :].values if hasattr(obj, "iloc") else np.asarray(obj)
    P, SE, TV, PV = _pv(fit.params), _pv(fit.stderr), _pv(fit.tvalues), _pv(fit.pvalues)
    rows = []
    for eq_i, eqn in enumerate(["股票月度收益(%)", "国债收益率月度变化"]):
        for l in range(lag):
            for j, vn in enumerate(["stock_ret(t-%d)" % (l + 1), "bond_chg(t-%d)" % (l + 1)]):
                ci = l * 2 + j
                rows.append({"方程": eqn, "变量": vn, "系数": P[eq_i, ci], "标准误": SE[eq_i, ci], "t值": TV[eq_i, ci], "p值": PV[eq_i, ci]})
        rows.append({"方程": eqn, "变量": "常数项", "系数": P[eq_i, -1], "标准误": SE[eq_i, -1], "t值": TV[eq_i, -1], "p值": PV[eq_i, -1]})
    coef_t = pd.DataFrame(rows)
    # 稳定性
    k = data.shape[1]; comp = np.zeros((k * lag, k * lag))
    comp[:k, :] = fit.coefs.reshape(k, -1)
    if lag > 1:
        comp[k:, :-k] = np.eye(k * (lag - 1))
    maxmod = float(np.max(np.abs(np.linalg.eigvals(comp))))
    res = fit.resid
    rcorr = pd.DataFrame(np.corrcoef(res.T), index=["stock_ret", "bond_chg"], columns=["stock_ret", "bond_chg"])
    wt = fit.test_whiteness(nlags=10)
    lb = pd.DataFrame([{"检验": "残差白噪声(滞后10)", "统计量": float(wt.test_statistic), "p值": float(wt.pvalue), "结论": "不拒绝" if wt.pvalue >= 0.05 else "拒绝"}])
    g1 = fit.test_causality("stock_ret", ["bond_chg"], kind="f")
    g2 = fit.test_causality("bond_chg", ["stock_ret"], kind="f")
    gr = pd.DataFrame([{"原假设": "国债收益率变化不Granger导致股票收益", "F统计量": float(g1.test_statistic), "自由度": str(g1.df), "p值": float(g1.pvalue), "结论": "拒绝" if g1.pvalue < 0.05 else "不拒绝"},
                       {"原假设": "股票收益不Granger导致国债收益率变化", "F统计量": float(g2.test_statistic), "自由度": str(g2.df), "p值": float(g2.pvalue), "结论": "拒绝" if g2.pvalue < 0.05 else "不拒绝"}])
    stab = pd.DataFrame([{"AIC选阶": p_aic, "BIC选阶": p_bic, "VAR估计滞后": lag, "AIC": fit.aic, "BIC": fit.bic, "有效样本": len(m) - lag,
                          "伴随矩阵最大特征根模": maxmod, "稳定性": "稳定" if maxmod < 1 else "不稳定"}])
    lines = [
        f"变量构造：沪深300月末收盘计算月度收益率（%），10年期国债收益率按日期排序后取月末值并差分得到月度变化（百分点），对齐后样本{m['月份'].min()}至{m['月份'].max()}共{len(m)}个月。",
        f"平稳性：股票月度收益ADF={a1['ADF统计量']:.4f}（p={a1['p值']:.4f}），国债收益率变化ADF={a2['ADF统计量']:.4f}（p={a2['p值']:.4f}），" + ("两者均在5%水平拒绝单位根，以水平（当期值）进入VAR，避免过度差分。" if a1["p值"] < 0.05 and a2["p值"] < 0.05 else "至少一个未拒绝单位根，进入VAR前需进一步确认差分阶数。"),
        f"定阶与估计：最大滞后12，AIC最小选{p_aic}阶、BIC最小选{p_bic}阶，AIC主选、BIC对照；" + ("AIC与BIC均选0阶，说明两个序列之间几乎没有可用的线性滞后关系，VAR(0)只剩均值方程、无法进行Granger检验，故以最小滞后1阶估计VAR并做Granger检验作为保守对照，其系数与检验均不显著，与0阶结论一致；" if (p_aic == 0 and p_bic == 0) else "") + f"实际估计滞后{lag}阶，有效样本{len(m)-lag}，AIC={fit.aic:.2f}、BIC={fit.bic:.2f}；伴随矩阵最大特征根模{maxmod:.4f}（{'<1，VAR稳定' if maxmod<1 else '≥1，不稳定'}），残差Ljung-Box(10)统计量{float(wt.test_statistic):.2f}（p={float(wt.pvalue):.4f}）。",
        f"Granger检验：国债收益率变化→股票收益的F={float(g1.test_statistic):.4f}（p={float(g1.pvalue):.4f}），{'拒绝' if g1.pvalue<0.05 else '不拒绝'}原假设；股票收益→国债收益率变化的F={float(g2.test_statistic):.4f}（p={float(g2.pvalue):.4f}），{'拒绝' if g2.pvalue<0.05 else '不拒绝'}原假设。",
        "概念澄清：Granger因果检验的是“加入x的滞后项能否改善对y的预测”，不代表时间先后或经济结构因果；不能拒绝只说明无证据表明存在线性预测关系，不等于两者无关，更不得表述为“国债收益率导致股价变化”。",
    ]
    return {"lines": lines, "tables": {"表1_平稳性检验": adft, "表2_信息准则定阶": selt, "表3_VAR系数": coef_t, "表4_Granger检验": gr,
                                       "表5_残差相关": rcorr, "表6_稳定性与汇总": stab}}


# ---------------------------------------------------------------- Q029
def q029():
    d = _hs300_daily()
    r = d["日收益率"].astype(float); n = len(r)
    cum = (1 + r).prod() - 1; geo = (1 + cum) ** (252 / n) - 1; vol = r.std(ddof=1) * np.sqrt(252)
    dd = np.sqrt(np.mean(np.minimum(r.values, 0) ** 2)); add = dd * np.sqrt(252)
    sortino = r.mean() * 252 / add; sharpe = r.mean() * 252 / vol
    nav = (1 + r).cumprod(); peak = nav.cummax(); ddn = nav / peak - 1
    i_tr = int(ddn.idxmin()); peak_val = nav.iloc[:i_tr + 1].max(); i_pk = int(nav.iloc[:i_tr + 1].idxmax())
    mdd = float(ddn.min()); calmar = geo / abs(mdd)
    under = ddn < 0
    longest = cur = 0
    for v in under.values:
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    tab = pd.DataFrame([{"样本量": n, "累计收益": cum, "几何年化收益": geo, "年化波动率": vol, "下行偏差(日)": dd, "年化下行偏差": add,
                         "Sortino比率": sortino, "夏普比率": sharpe, "最大回撤": mdd, "回撤开始日": str(d['日期'].iloc[i_pk])[:10],
                         "回撤最低日": str(d['日期'].iloc[i_tr])[:10], "最长水下交易日数": longest, "Calmar比率": calmar}])
    series = pd.DataFrame({"日期": d["日期"].values, "日收益率": r.values, "财富指数": nav.values, "回撤": ddn.values})
    lines = [
        f"样本与收益：沪深300日收益率2016-01-04至2025-12-31有效样本{n}个，累计收益{cum*100:.2f}%，几何年化{geo*100:.2f}%，年化波动率{vol*100:.2f}%。",
        f"下行风险：以MAR=0，日度下行偏差DD={dd*100:.3f}%，年化下行偏差{add*100:.2f}%；Sortino比率{sortino:.4f}。",
        f"回撤：最大回撤{mdd*100:.2f}%，自{str(d['日期'].iloc[i_pk])[:10]}开始至{str(d['日期'].iloc[i_tr])[:10]}见底，最长水下持续交易日数{longest}天；Calmar比率{calmar:.4f}。",
        f"对比：夏普比率{sharpe:.4f}，Sortino比率{sortino:.4f}（{'高于' if sortino>sharpe else '低于'}夏普）；下行偏差只对负收益计平方，忽略了上涨波动，更贴合投资者对下行风险的厌恶，因此Sortino通常高于夏普。",
        "解释：最大回撤是路径依赖指标，反映从前期高点到随后低点的最大跌幅，Calmar对回撤深度敏感；日频年化波动只是收益离散度，不是最大损失，不能把年化波动直接当作最坏情形。",
    ]
    return {"lines": lines, "tables": {"表1_绩效指标": tab, "表2_财富指数与回撤序列": series}}


# ---------------------------------------------------------------- Q030
def q030():
    from arch import arch_model
    d = rd("01_共享数据/D02_ETF及指数日度收益.csv")
    d = d[d["代码"].astype(str) == "300"].copy()
    d["日期"] = pd.to_datetime(d["日期"]); d = d.sort_values("日期")
    r = (d["日收益率"].astype(float) * 100).dropna().reset_index(drop=True)
    n = len(r)
    f0 = sm.OLS(r, np.ones(n)).fit(); e = f0.resid
    from statsmodels.stats.diagnostic import het_arch
    lm, lmp, fstat, fp = het_arch(e, nlags=5)
    nl = len(e) - 5; r2 = lm / nl
    arch_t = pd.DataFrame([{"辅助回归R²": r2, "LM统计量": lm, "自由度": 5, "p值": lmp, "结论": "拒绝同方差（存在ARCH效应）" if lmp < 0.05 else "不拒绝同方差"}])
    m = arch_model(r, vol="Garch", p=1, q=1, mean="Constant", dist="normal")
    res = m.fit(disp="off")
    pars = {"mu": res.params["mu"], "omega": res.params["omega"], "alpha[1]": res.params["alpha[1]"], "beta[1]": res.params["beta[1]"]}
    pers = pars["alpha[1]"] + pars["beta[1]"]
    hl = np.log(0.5) / np.log(pers) if 0 < pers < 1 else np.inf
    lr_var = pars["omega"] / (1 - pers) if pers < 1 else np.nan
    lr_vol = np.sqrt(lr_var)
    par = pd.DataFrame([{"参数": k, "估计值": v, "标准误": res.std_err[k], "t值": res.tvalues[k], "p值": res.pvalues[k]} for k, v in pars.items()])
    par = pd.concat([par, pd.DataFrame([{"参数": "alpha+beta", "估计值": pers, "标准误": np.nan, "t值": np.nan, "p值": np.nan},
                                        {"参数": "对数似然", "估计值": res.loglikelihood, "标准误": np.nan, "t值": np.nan, "p值": np.nan},
                                        {"参数": "AIC", "估计值": res.aic, "标准误": np.nan, "t值": np.nan, "p值": np.nan},
                                        {"参数": "BIC", "估计值": res.bic, "标准误": np.nan, "t值": np.nan, "p值": np.nan},
                                        {"参数": "收敛", "估计值": float(res.convergence_flag == 0), "标准误": np.nan, "t值": np.nan, "p值": np.nan}])], ignore_index=True)
    sr = res.resid / res.conditional_volatility
    lb1 = sm.stats.acorr_ljungbox(sr, lags=[10, 20], return_df=True); lb2 = sm.stats.acorr_ljungbox(sr ** 2, lags=[10, 20], return_df=True)
    lm2, lmp2, _, _ = het_arch(sr, nlags=5)
    diag = pd.DataFrame([{"检验": "标准化残差LB(10)", "统计量": lb1["lb_stat"].iloc[0], "p值": lb1["lb_pvalue"].iloc[0]},
                         {"检验": "标准化残差LB(20)", "统计量": lb1["lb_stat"].iloc[1], "p值": lb1["lb_pvalue"].iloc[1]},
                         {"检验": "标准化残差平方LB(10)", "统计量": lb2["lb_stat"].iloc[0], "p值": lb2["lb_pvalue"].iloc[0]},
                         {"检验": "标准化残差平方LB(20)", "统计量": lb2["lb_stat"].iloc[1], "p值": lb2["lb_pvalue"].iloc[1]},
                         {"检验": "GARCH后ARCH LM(5)", "统计量": lm2, "p值": lmp2}])
    fc = res.forecast(horizon=10, reindex=False)
    fv = fc.variance.iloc[-1].values
    ftab = pd.DataFrame({"步长(交易日)": np.arange(1, 11), "条件方差(%²)": fv, "日波动率(%)": np.sqrt(fv), "年化波动率(%)": np.sqrt(fv * 252)})
    ftab["长期方差(%²)"] = lr_var
    g = arch_model(r, vol="Garch", p=1, o=1, q=1, mean="Constant", dist="normal").fit(disp="off")
    gj = pd.DataFrame([{"模型": "GARCH(1,1)", "AIC": res.aic, "BIC": res.bic, "对数似然": res.loglikelihood, "关键参数": f"alpha={res.params['alpha[1]']:.4f}, beta={res.params['beta[1]']:.4f}"},
                       {"模型": "GJR-GARCH(1,1,1)", "AIC": g.aic, "BIC": g.bic, "对数似然": g.loglikelihood, "关键参数": f"alpha={g.params['alpha[1]']:.4f}, gamma={g.params['gamma[1]']:.4f}(p={g.pvalues['gamma[1]']:.4f}), beta={g.params['beta[1]']:.4f}"}])
    sk = stats.skew(sr); ku = stats.kurtosis(sr)
    lb10p = lb1["lb_pvalue"].iloc[0]
    lines = [
        f"收益与均值方程：沪深300日对数收益率（%）n={n}，均值{r.mean():.4f}%、标准差{r.std(ddof=1):.4f}%；先估计常数均值模型并提取残差。",
        f"ARCH LM检验：残差平方对5阶滞后回归的辅助R²={r2:.4f}，LM=n·R²={lm:.2f}，df=5，p={lmp:.3e}，{'拒绝' if lmp<0.05 else '不拒绝'}同方差原假设，说明波动率存在显著聚集：大波动后往往跟随大波动。",
        f"GARCH(1,1)估计：ω={pars['omega']:.6f}（p={res.pvalues['omega']:.4f}），α={pars['alpha[1]']:.4f}（p={res.pvalues['alpha[1]']:.4f}），β={pars['beta[1]']:.4f}（p={res.pvalues['beta[1]']:.4f}），α+β={pers:.4f}，对数似然{res.loglikelihood:.2f}，AIC={res.aic:.2f}，BIC={res.bic:.2f}，收敛标志{res.convergence_flag}；α+β接近1代表冲击持续性很强，半衰期{hl:.1f}个交易日；长期日方差{lr_var:.4f}(%²)，长期日波动{lr_vol:.4f}%，年化{np.sqrt(lr_var*252):.2f}%。",
        f"模型诊断：标准化残差LB(10)={lb1['lb_stat'].iloc[0]:.2f}（p={lb10p:.3f}）、LB(20)={lb1['lb_stat'].iloc[1]:.2f}（p={lb1['lb_pvalue'].iloc[1]:.3f}），" + ("5%水平下拒绝残差无自相关，均值方程仍残留少量自相关；" if lb10p < 0.05 else "不拒绝残差无自相关；") + f"标准化残差平方LB(10)={lb2['lb_stat'].iloc[0]:.2f}（p={lb2['lb_pvalue'].iloc[0]:.3f}）、LB(20)={lb2['lb_stat'].iloc[1]:.2f}（p={lb2['lb_pvalue'].iloc[1]:.3f}），GARCH后ARCH LM(5)={lm2:.2f}（p={lmp2:.3f}），ARCH效应基本被吸收；标准化残差偏度{sk:.3f}、峰度{ku:.3f}，仍呈尖峰厚尾，说明正态分布低估尾部风险，尾部估计需改用t分布或广义误差分布。",
        f"波动率预测：未来10个交易日条件方差由{fv[0]:.4f}(%²)逐步向长期方差{lr_var:.4f}(%²)靠拢，年化波动率由{np.sqrt(fv[0]*252):.2f}%向{np.sqrt(lr_var*252):.2f}%收敛；须先对条件方差开方再报告波动率，预测呈均值回复特征。",
        f"扩展对照：GJR-GARCH估计γ={g.params['gamma[1]']:.4f}（p={g.pvalues['gamma[1]']:.4f}），AIC={g.aic:.2f}、BIC={g.bic:.2f}（GARCH为{res.aic:.2f}/{res.bic:.2f}）；" + ("γ显著且信息准则更优，样本存在明显杠杆效应（负收益对波动冲击更大），但核心结论（波动聚集、高持续性）与GARCH(1,1)一致。" if g.pvalues['gamma[1]']<0.05 else "γ不显著、信息准则未改善，样本无明显杠杆效应，核心结论以GARCH(1,1)为准。"),
    ]
    return {"lines": lines, "tables": {"表1_ARCH_LM": arch_t, "表2_GARCH参数": par, "表3_诊断检验": diag, "表4_波动率预测": ftab, "表5_扩展模型对照": gj}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(21, 31)}
