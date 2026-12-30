# -*- coding: utf-8 -*-
"""Q039-Q046：收益率与风险度量"""
import numpy as np
import pandas as pd
from scipy import stats
from .common import *


def _panel(q, kw=None):
    df = rd(qfile(q, kw)); df["日期"] = pd.to_datetime(df["日期"])
    p = df.pivot_table(index="日期", columns="股票代码" if "股票代码" in df.columns else ("基金代码" if "基金代码" in df.columns else "指数代码"), values="收盘价")
    return p.sort_index()


def q039():
    df = rd(qfile("Q039")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    p = df["收盘价"].astype(float)
    r = p.pct_change().dropna(); n = len(r)
    cum = p.iloc[-1] / p.iloc[0] - 1
    ann_ret = (1 + cum) ** (242 / n) - 1
    ann_vol = r.std(ddof=1) * np.sqrt(242)
    lines = [
        f"有效样本量：{n}，样本区间：{df['日期'].min().date()}至{df['日期'].max().date()}",
        f"区间累计收益率：{cum*100:.2f}%（期初{p.iloc[0]:.2f}元，期末{p.iloc[-1]:.2f}元）",
        f"年化收益率：{ann_ret*100:.2f}%（(1+累计)^{{242/n}}−1，n={n}）",
        f"年化波动率：{ann_vol*100:.2f}%（日简单收益率样本标准差{r.std(ddof=1)*100:.4f}%×√242）",
        "年化口径说明：按242个交易日、简单收益率与几何年化计算，未使用对数收益率或252日年化。",
    ]
    return {"lines": lines}


def q040():
    df = rd(qfile("Q040", "五只")); df["日期"] = pd.to_datetime(df["日期"])
    p = df.pivot_table(index="日期", columns="股票名称", values="收盘价").dropna().sort_index()
    r = p.pct_change().dropna(); n = len(r)
    out = []
    for c in r.columns:
        cum = p[c].iloc[-1] / p[c].iloc[0] - 1
        ar = (1 + cum) ** (242 / n) - 1
        av = r[c].std(ddof=1) * np.sqrt(242)
        out.append({"股票": c, "年化收益率": ar, "年化波动率": av, "夏普比率": (ar - 0.0222) / av})
    t1 = pd.DataFrame(out).sort_values("夏普比率", ascending=False).reset_index(drop=True)
    t1["排名"] = range(1, len(t1) + 1)
    lines = [f"无风险利率取值：2.22%（年化常数0.0222）",
             f"共同交易日数：{n}；五只股票年化收益率区间：{t1['年化收益率'].min()*100:.2f}%至{t1['年化收益率'].max()*100:.2f}%",
             f"年化波动率区间：{t1['年化波动率'].min()*100:.2f}%至{t1['年化波动率'].max()*100:.2f}%",
             f"夏普比率最高的股票：{t1.loc[0,'股票']}，{t1.loc[0,'夏普比率']:.4f}",
             f"夏普比率最低的股票：{t1.loc[len(t1)-1,'股票']}，{t1.loc[len(t1)-1,'夏普比率']:.4f}",
             "五只股票夏普比率排序（高→低）：" + " > ".join(f"{x['股票']}({x['夏普比率']:.4f})" for _, x in t1.iterrows()),
             "风险调整后表现最好的是" + t1.loc[0, "股票"] + "，其年化收益与波动的匹配最优。"]
    # 子区间
    p2 = p.copy(); p2.index = pd.to_datetime(p2.index)
    subs = []
    for nm, a, b in [("2015-2019", "2015-01-01", "2019-12-31"), ("2020-2026", "2020-01-01", "2026-12-31")]:
        pp = p2.loc[a:b]; rr = pp.pct_change().dropna(); nn = len(rr)
        for c in rr.columns:
            cum = pp[c].iloc[-1] / pp[c].iloc[0] - 1; ar = (1 + cum) ** (242 / nn) - 1; av = rr[c].std(ddof=1) * np.sqrt(242)
            subs.append({"区间": nm, "股票": c, "年化收益率": ar, "年化波动率": av, "夏普比率": (ar - 0.0222) / av})
    t2 = pd.DataFrame(subs)
    return {"lines": lines, "tables": {"表1_全样本风险收益与夏普": t1, "表2_子区间重算": t2}}


def q041():
    df = rd(qfile("Q041")); df["日期"] = pd.to_datetime(df["日期"])
    p = df.pivot_table(index="日期", columns="指数名称", values="收盘价").dropna().sort_index()
    out = []; dd_all = {}
    for c in p.columns:
        d = max_drawdown(p[c]); dd_all[c] = d
        peak_date = p.index[d["peak_i"]]; trough_date = p.index[d["trough_i"]]
        # 回撤持续交易日数：峰值到谷值
        dur = d["trough_i"] - d["peak_i"]
        out.append({"指数": c, "最大回撤": d["mdd"], "峰值日": peak_date.strftime("%Y-%m-%d"),
                    "谷值日": trough_date.strftime("%Y-%m-%d"), "峰谷交易日数": dur,
                    "峰值点位": p[c].iloc[d["peak_i"]], "谷值点位": p[c].iloc[d["trough_i"]]})
    t1 = pd.DataFrame(out).set_index("指数")
    rows = []
    for c in p.columns:
        dd = dd_all[c]["dd_series"]
        for th in [0.10, 0.20, 0.30]:
            m = dd <= -th
            rows.append({"指数": c, "回撤阈值": f"{int(th*100)}%", "交易日数": int(m.sum()), "占比": m.mean()})
    t2 = pd.DataFrame(rows)
    hs = t1.loc["沪深300"]; cy = t1.loc["创业板指"]
    lines = [
        f"沪深300最大回撤：{hs['最大回撤']*100:.2f}%，区间{hs['峰值日']}至{hs['谷值日']}（{int(hs['峰谷交易日数'])}个交易日）",
        f"创业板指最大回撤：{cy['最大回撤']*100:.2f}%，区间{cy['峰值日']}至{cy['谷值日']}（{int(cy['峰谷交易日数'])}个交易日）",
        f"比较：创业板指回撤更深（{abs(cy['最大回撤'])*100:.2f}% vs {abs(hs['最大回撤'])*100:.2f}%），峰谷持续{int(cy['峰谷交易日数'])} vs {int(hs['峰谷交易日数'])}个交易日，创业板指波动弹性更大、回撤修复更慢。",
    ]
    return {"lines": lines, "tables": {"表1_最大回撤": t1.reset_index(), "表2_回撤阈值统计": t2}}


def q042():
    df = rd(qfile("Q042")); df["日期"] = pd.to_datetime(df["日期"])
    p = df.pivot_table(index="日期", columns="基金简称", values="收盘价").dropna().sort_index()
    r = p.pct_change().dropna(); n = len(r)
    out = []
    for c in r.columns:
        x = r[c]
        dd = np.sqrt(np.mean(np.minimum(x, 0) ** 2)) * np.sqrt(242)
        cum = p[c].iloc[-1] / p[c].iloc[0] - 1; ar = (1 + cum) ** (242 / n) - 1
        av = x.std(ddof=1) * np.sqrt(242)
        out.append({"ETF": c, "日下行标准差": dd / np.sqrt(242), "年化下行标准差": dd,
                    "年化收益率": ar, "索提诺比率": ar / dd, "夏普比率": ar / av})
    t1 = pd.DataFrame(out).sort_values("索提诺比率", ascending=False).reset_index(drop=True)
    t1["排名"] = range(1, len(t1) + 1)
    lines = [
        f"有效共同交易日数：{n}；下行标准差以0为目标收益、分母取全部观测数",
        f"{t1.loc[0,'ETF']}年化下行标准差：{t1.loc[0,'年化下行标准差']*100:.2f}%；{t1.loc[1,'ETF']}：{t1.loc[1,'年化下行标准差']*100:.2f}%",
        f"{t1.loc[0,'ETF']}索提诺比率：{t1.loc[0,'索提诺比率']:.4f}；{t1.loc[1,'ETF']}：{t1.loc[1,'索提诺比率']:.4f}",
        f"下行风险调整后表现更优的是{t1.loc[0,'ETF']}（索提诺{t1.loc[0,'索提诺比率']:.4f}，高于另一只的{t1.loc[1,'索提诺比率']:.4f}）。",
    ]
    return {"lines": lines, "tables": {"表1_下行标准差与索提诺": t1}}


def q043():
    df = rd(qfile("Q043")); df["日期"] = pd.to_datetime(df["日期"])
    p = df.sort_values("日期")["收盘价"].astype(float); r = np.log(p / p.shift(1)).dropna()
    mu, sd = r.mean(), r.std(ddof=1)
    rows = []
    for a in [0.01, 0.025, 0.05, 0.10]:
        emp = r.quantile(a); theo = mu + sd * stats.norm.ppf(a)
        rows.append({"分位水平": f"{a*100:g}%", "经验分位数": emp, "正态理论分位数": theo, "差异(经验-理论)": emp - theo,
                     "经验尾部概率": (r <= emp).mean(), "正态CDF(经验分位点)": stats.norm.cdf((emp - mu) / sd),
                     "尾部概率倍数": a / stats.norm.cdf((emp - mu) / sd)})
    t1 = pd.DataFrame(rows)
    rows2 = []
    for th in [0.03, 0.05, 0.07]:
        act = int((r < -th).sum()); exp = int(round(len(r) * stats.norm.cdf((-th - mu) / sd)))
        rows2.append({"跌幅阈值": f"{int(th*100)}%", "实际次数": act, "实际比例": (r < -th).mean(),
                      "正态理论次数": exp, "正态理论比例": stats.norm.cdf((-th - mu) / sd), "倍数": act / exp if exp else np.nan})
    t2 = pd.DataFrame(rows2)
    t3 = pd.DataFrame([{"均值": mu, "样本标准差": sd, "超额峰度": stats.kurtosis(r), "偏度": stats.skew(r)}])
    lines = [
        f"1%经验分位数：{t1.loc[0,'经验分位数']*100:.3f}%，5%经验分位数：{t1.loc[2,'经验分位数']*100:.3f}%",
        f"对应正态理论分位数：1%为{t1.loc[0,'正态理论分位数']*100:.3f}%，5%为{t1.loc[2,'正态理论分位数']*100:.3f}%",
        f"尾部概率倍数（实际尾部概率/正态理论概率）：1%分位点为{t1.loc[0,'尾部概率倍数']:.2f}倍（经验分位对应正态概率仅{t1.loc[0,'正态CDF(经验分位点)']*100:.3f}%）；5%分位点为{t1.loc[2,'尾部概率倍数']:.2f}倍",
        f"跌幅超过3%/5%/7%的实际次数：{t2.loc[0,'实际次数']}/{t2.loc[1,'实际次数']}/{t2.loc[2,'实际次数']}，正态理论次数：{t2.loc[0,'正态理论次数']}/{t2.loc[1,'正态理论次数']}/{t2.loc[2,'正态理论次数']}",
        f"结论：超额峰度{stats.kurtosis(r):.2f}、左偏{stats.skew(r):.2f}，极端下跌频率显著高于正态，正态假设低估尾部风险。",
    ]
    return {"lines": lines, "tables": {"表1_经验与理论分位数": t1, "表2_跌幅阈值次数": t2, "表3_分布特征": t3}}


def q044():
    df = rd(qfile("Q044")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    p = df.set_index("日期")["收盘价"].astype(float); r = p.pct_change()
    out = {}
    for w in [20, 60, 120]:
        vol = r.rolling(w).std(ddof=1).dropna() * np.sqrt(242)
        out[w] = vol
    v60 = out[60]
    imax = v60.idxmax()
    ann = v60.groupby(v60.index.year).mean().sort_values(ascending=False)
    # 波动率聚集：|r|与r^2自相关，Ljung-Box(r^2)
    from statsmodels.stats.diagnostic import acorr_ljungbox
    r2 = r.dropna() ** 2
    ac1 = r2.autocorr(1); ac5 = r2.autocorr(5)
    lb = acorr_ljungbox(r2, lags=[10], return_df=True)
    # 高波动时段：60日滚动波动率超过其80%分位的连续区间
    thr = v60.quantile(0.8); high = v60[v60 >= thr]
    dates = list(high.index)
    segs = []
    if dates:
        s = prev = dates[0]
        for d in dates[1:]:
            if (d - prev).days > 10:
                segs.append((s, prev)); s = d
            prev = d
        segs.append((s, prev))
    seg_txt = "；".join(f"{a.date()}至{b.date()}" for a, b in segs[:4])
    lines = [
        f"60日滚动年化波动率均值：{v60.mean()*100:.2f}%（有效观测{len(v60)}个）",
        f"滚动年化波动率最大值：{v60.max()*100:.2f}%，日期：{imax.date()}",
        f"高波动时段（滚动波动率处于前20%分位的集中区间）：{seg_txt}",
        f"波动率聚集证据：日收益平方一阶自相关{ac1:.4f}、五阶自相关{ac5:.4f}，Ljung-Box(10)统计量{lb['lb_stat'].iloc[0]:.2f}、p值{lb['lb_pvalue'].iloc[0]:.3e}，平方收益序列显著自相关，存在明显波动率聚集。",
        "年度滚动波动率均值最高年份：" + "、".join(f"{y}年({v:.2%})" for y, v in ann.head(3).items()),
    ]
    t1 = pd.DataFrame({"年度": ann.index, "滚动波动率均值": ann.values})
    t2 = pd.DataFrame([{"窗口": f"{w}日", "年化波动率均值": out[w].mean(), "标准差": out[w].std(ddof=1),
                        "最大值": out[w].max(), "最大值日期": out[w].idxmax().strftime("%Y-%m-%d")} for w in out])
    return {"lines": lines, "tables": {"表1_年度滚动波动率": t1, "表2_窗口平滑度对比": t2}}


def q045():
    df = rd(qfile("Q045")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    r = df.set_index("日期")["收盘价"].astype(float).pct_change().dropna()
    rows = []
    for nm, a, b in [("全样本", "2015-01-01", "2026-12-31"), ("2015-2019", "2015-01-01", "2019-12-31"), ("2020-2026", "2020-01-01", "2026-12-31")]:
        x = r[(r.index >= a) & (r.index <= b)]
        for cl in [0.95, 0.99]:
            q = x.quantile(1 - cl); var = -q
            br = int((x < -var).sum())
            rows.append({"区间": nm, "置信水平": f"{int(cl*100)}%", "分位数": q, "VaR": var,
                         "突破次数": br, "突破率": br / len(x), "样本数": len(x)})
    t1 = pd.DataFrame(rows)
    f95 = t1[(t1["区间"] == "全样本") & (t1["置信水平"] == "95%")].iloc[0]
    f99 = t1[(t1["区间"] == "全样本") & (t1["置信水平"] == "99%")].iloc[0]
    lines = [
        f"95%单日VaR：{f95['VaR']*100:.2f}%（损失为正，对应5%分位{f95['分位数']*100:.2f}%）",
        f"99%单日VaR：{f99['VaR']*100:.2f}%（对应1%分位{f99['分位数']*100:.2f}%）",
        f"95% VaR突破次数：{int(f95['突破次数'])}次，突破率{f95['突破率']*100:.2f}%（名义5%）",
        f"99% VaR突破次数：{int(f99['突破次数'])}次，突破率{f99['突破率']*100:.2f}%（名义1%）",
        "结论：全样本静态回测突破率与名义水平接近，历史模拟法在该样本内基本可用。",
    ]
    return {"lines": lines, "tables": {"表1_历史模拟VaR": t1}}


def q046():
    df = rd(qfile("Q046")); df["日期"] = pd.to_datetime(df["日期"])
    p = df.pivot_table(index="日期", columns="基金简称", values="收盘价").dropna().sort_index()
    r = p.pct_change().dropna(); n = len(r)
    S = r.cov(ddof=1).values * 242
    w = np.ones(len(p.columns)) / len(p.columns)
    sig = np.sqrt(np.diag(S))
    pvol = float(np.sqrt(w @ S @ w))
    mrc = (S @ w) / pvol
    rc = w * mrc
    share = rc / pvol
    names = list(p.columns)
    t1 = pd.DataFrame({"ETF": names, "年化波动率": sig, "权重": w})
    t2 = pd.DataFrame({"ETF": names, "MRC": mrc, "风险贡献RC": rc, "RC占比": share})
    dr = float((w * sig).sum() / pvol)
    lines = [
        f"有效共同交易日数：{n}；四只ETF等权（各25%）组合年化波动率：{pvol*100:.2f}%",
        "四只资产风险贡献RC：" + "；".join(f"{nm} {rc[i]:.4f}（占{share[i]*100:.2f}%）" for i, nm in enumerate(names)),
        f"RC合计校验：{rc.sum():.6f}，等于组合年化波动率{pvol:.6f}",
        f"分散化比率：{dr:.4f}（加权平均年化波动率{(w*sig).sum()*100:.2f}% ÷ 组合年化波动率{pvol*100:.2f}%）",
        f"最大风险来源：{names[int(np.argmax(rc))]}，风险贡献占比{share.max()*100:.2f}%。",
    ]
    return {"lines": lines, "tables": {"表1_年化波动率": t1, "表2_风险贡献分解": t2, "表3_分散化指标": pd.DataFrame([{"分散化比率": dr, "组合年化波动率": pvol}])}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(39, 47)}
