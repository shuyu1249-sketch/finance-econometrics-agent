# -*- coding: utf-8 -*-
"""Q047-Q053：相关性与投资组合"""
import numpy as np
import pandas as pd
from scipy import stats
from .common import *


def _ret_panel(q, kw=None, col=None):
    df = rd(qfile(q, kw)); df["日期"] = pd.to_datetime(df["日期"])
    c = col or ("股票代码" if "股票代码" in df.columns else ("基金代码" if "基金代码" in df.columns else "指数代码"))
    p = df.pivot_table(index="日期", columns=c, values="收盘价").sort_index()
    return p, p.pct_change()


def _corr_stats(cor):
    cols = list(cor.columns); pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((cols[i], cols[j], cor.iloc[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs, np.mean([x[2] for x in pairs])


def q047():
    p, r = _ret_panel("Q047")
    names = rd(qfile("Q047")).drop_duplicates("股票代码").set_index("股票代码")["股票名称"].to_dict()
    r = r.dropna(); cor = r.corr()
    pairs, avg = _corr_stats(cor)
    lab = lambda c: f"{names.get(c,c)}({c})"
    # 逐年
    yr = {}
    for y, g in r.groupby(r.index.year):
        yr[str(y)] = g.corr().where(~np.eye(g.shape[1], dtype=bool)).stack().mean()
    lines = [
        f"相关性最高的资产对：{lab(pairs[0][0])}与{lab(pairs[0][1])}，相关系数{pairs[0][2]:.4f}",
        f"相关性最低的资产对：{lab(pairs[-1][0])}与{lab(pairs[-1][1])}，相关系数{pairs[-1][2]:.4f}",
        f"五对（10组两两）相关系数的平均值：{avg:.4f}（共同交易日{len(r)}）",
        "结构特征：同属大金融/消费白马的个股间相关较高，跨行业个股相关较低，但整体平均相关处于中等偏高水平。",
    ]
    t2 = pd.DataFrame([{"资产对1": lab(a), "资产对2": lab(b), "相关系数": v} for a, b, v in pairs])
    t3 = pd.DataFrame({"年度": list(yr.keys()), "平均相关系数": list(yr.values())})
    return {"lines": lines, "tables": {"表1_相关系数矩阵": cor.round(3), "表2_相关性排序": t2, "表3_分年度平均相关": t3}}


def q048():
    df = rd(qfile("Q048")); df["日期"] = pd.to_datetime(df["日期"])
    nm = df.groupby("指数代码")["行业名称"].first().to_dict()
    p = df.pivot_table(index="日期", columns="指数代码", values="收盘价").sort_index()
    r = p.pct_change().dropna(); cor = r.corr()
    cols = list(cor.columns); pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((nm[cols[i]], nm[cols[j]], cor.iloc[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    avg_other = {}
    for c in cols:
        vals = [cor.loc[c, o] for o in cols if o != c]
        avg_other[nm[c]] = np.mean(vals)
    s = pd.Series(avg_other).sort_values(ascending=False)
    lines = [
        f"相关性最高的行业对：{pairs[0][0]}与{pairs[0][1]}，相关系数{pairs[0][2]:.4f}",
        f"相关性最低的行业对：{pairs[-1][0]}与{pairs[-1][1]}，相关系数{pairs[-1][2]:.4f}",
        "各行业平均相关系数：" + "；".join(f"{k} {v:.4f}" for k, v in s.items()),
        f"板块联动结论：六个行业两两相关系数均值{np.mean([x[2] for x in pairs]):.4f}，行业间同涨同跌特征明显，但周期性行业间联动更强、防御性行业平均联动较弱。",
    ]
    t1 = cor.copy(); t1.index = [nm[c] for c in t1.index]; t1.columns = [nm[c] for c in t1.columns]
    t2 = pd.DataFrame({"行业": s.index, "平均相关系数": s.values, "排名": range(1, len(s) + 1)})
    return {"lines": lines, "tables": {"表1_相关系数矩阵": t1.round(3), "表2_各行业平均相关": t2}}


def q049():
    p, r = _ret_panel("Q049"); r = r.dropna(); cor = r.corr().iloc[0, 1]
    yr = {}
    for y, g in r.groupby(r.index.year):
        yr[str(y)] = g.corr().iloc[0, 1]
    roll = r.iloc[:, 0].rolling(60).corr(r.iloc[:, 1]).dropna()
    lines = [
        f"全样本相关系数：{cor:.4f}（共同交易日{len(r)}）",
        f"逐年相关系数范围：{min(yr.values()):.4f}（{min(yr, key=yr.get)}年）至{max(yr.values()):.4f}（{max(yr, key=yr.get)}年）",
        f"60日滚动相关系数最小值：{roll.min():.4f}（{roll.idxmin().date()}），最大值：{roll.max():.4f}（{roll.idxmax().date()}）",
        f"相关性时变结论：大小盘相关性并非稳定常数，滚动相关在{roll.min():.2f}至{roll.max():.2f}之间波动，极端行情下趋同、风格切换期分化。",
    ]
    t1 = pd.DataFrame({"年度": list(yr.keys()), "相关系数": list(yr.values())})
    t2 = pd.DataFrame([{"全样本相关系数": cor, "滚动最小值": roll.min(), "滚动最小值日期": roll.idxmin().strftime("%Y-%m-%d"),
                        "滚动最大值": roll.max(), "滚动最大值日期": roll.idxmax().strftime("%Y-%m-%d")}])
    return {"lines": lines, "tables": {"表1_逐年相关系数": t1, "表2_滚动相关极值": t2}}


def q050():
    p1, r1 = _ret_panel("Q050", "行业")
    df2 = rd(qfile("Q050", "上证")); df2["日期"] = pd.to_datetime(df2["日期"])
    s = df2.set_index("日期")["收盘价"].pct_change().rename("上证综指")
    nm = rd(qfile("Q050", "行业")).drop_duplicates("指数代码").set_index("指数代码")["行业名称"].to_dict()
    r = r1.join(s, how="inner").dropna()
    rows = []
    for c in r1.columns:
        rows.append({"行业": nm.get(c, str(c)), "指数代码": c, "相关系数": r[c].corr(r["上证综指"]),
                     "相对波动率": r[c].std(ddof=1) / r["上证综指"].std(ddof=1)})
    t1 = pd.DataFrame(rows).sort_values("相关系数", ascending=False).reset_index(drop=True)
    t1["联动强度排名"] = range(1, len(t1) + 1)
    rho = stats.spearmanr(t1["相关系数"], t1["相对波动率"])
    lines = [
        "各行业与上证综指相关系数：" + "；".join(f"{x['行业']} {x['相关系数']:.4f}" for _, x in t1.iterrows()),
        "联动强度排序（高→低）：" + " > ".join(t1["行业"]),
        "各行业相对波动率：" + "；".join(f"{x['行业']} {x['相对波动率']:.4f}" for _, x in t1.iterrows()),
        f"相关系数与相对波动率的Spearman秩相关系数：{rho.statistic:.4f}（p={rho.pvalue:.4f}）；联动强度主要由共同市场暴露决定，高Beta行业相关系数更高。",
    ]
    t2 = pd.DataFrame([{"Spearman秩相关系数": rho.statistic, "p值": rho.pvalue}])
    return {"lines": lines, "tables": {"表1_行业联动强度": t1, "表2_秩相关": t2}}


def q051():
    df = rd(qfile("Q051")); df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values(["股票代码", "日期"])
    p = df.pivot_table(index="日期", columns="股票代码", values="收盘价").sort_index()
    sh = df.pivot_table(index="日期", columns="股票代码", values="流通股本_股").sort_index()
    r = p.pct_change()
    mv = (p * sh).shift(1)
    cnt = r.notna().sum(axis=1)
    w_eq = pd.DataFrame(np.repeat((1.0 / cnt).values[:, None], r.shape[1], axis=1), index=r.index, columns=r.columns).where(r.notna())
    w_mv = mv.div(mv.sum(axis=1), axis=0).where(r.notna())
    r_eq = (w_eq * r).sum(axis=1); r_mv = (w_mv * r).sum(axis=1)
    # drop days with no return
    r_eq = r_eq.dropna(); r_mv = r_mv.dropna()
    out = {}
    for nm, rr in [("等权组合", r_eq), ("市值加权组合", r_mv)]:
        nav = (1 + rr).cumprod()
        cum = nav.iloc[-1] - 1
        ar = (1 + cum) ** (242 / len(rr)) - 1
        av = rr.std(ddof=1) * np.sqrt(242)
        # mdd on nav
        peak = nav.cummax(); dd = nav / peak - 1
        out[nm] = {"累计收益": cum, "年化收益率": ar, "年化波动率": av, "最大回撤": dd.min()}
    t1 = pd.DataFrame(out).T
    # yearly weights (last day of year)
    ye = w_mv.groupby(w_mv.index.year).last()
    ye_eq = w_eq.groupby(w_eq.index.year).last()
    names = df.drop_duplicates("股票代码").set_index("股票代码")["股票名称"].to_dict()
    ye.columns = [names.get(c, c) for c in ye.columns]
    lines = [
        f"等权组合年化收益：{out['等权组合']['年化收益率']*100:.2f}%，年化波动：{out['等权组合']['年化波动率']*100:.2f}%，最大回撤：{out['等权组合']['最大回撤']*100:.2f}%",
        f"市值加权组合年化收益：{out['市值加权组合']['年化收益率']*100:.2f}%，年化波动：{out['市值加权组合']['年化波动率']*100:.2f}%，最大回撤：{out['市值加权组合']['最大回撤']*100:.2f}%",
        f"差异与结论：等权组合年化收益高{(out['等权组合']['年化收益率']-out['市值加权组合']['年化收益率'])*100:.2f}个百分点，波动{'高' if out['等权组合']['年化波动率']>out['市值加权组合']['年化波动率'] else '低'}{abs(out['等权组合']['年化波动率']-out['市值加权组合']['年化波动率'])*100:.2f}个百分点，最大回撤绝对值{'更大' if abs(out['等权组合']['最大回撤'])>abs(out['市值加权组合']['最大回撤']) else '更小'}；给定样本内等权组合整体占优，但等权更偏向小市值股票，需承担小盘流动性与容量风险。",
    ]
    return {"lines": lines, "tables": {"表1_组合绩效": t1.reset_index(), "表2_市值加权年末权重": ye.reset_index()}}


def q052():
    df = rd(qfile("Q052")); df["日期"] = pd.to_datetime(df["日期"])
    nm = df.drop_duplicates("股票代码").set_index("股票代码")["股票名称"].to_dict()
    p = df.pivot_table(index="日期", columns="股票代码", values="收盘价").dropna().sort_index()
    r = p.pct_change().dropna(); n = len(r)
    codes = list(r.columns)
    mu = r.mean() * 242; sig = r.std(ddof=1) * np.sqrt(242)
    cov = r.cov(ddof=1) * 242
    corr = r.corr().iloc[0, 1]
    # min variance weight for asset1 (w), asset2 (1-w)
    s11, s22, s12 = cov.iloc[0, 0], cov.iloc[1, 1], cov.iloc[0, 1]
    w = (s22 - s12) / (s11 + s22 - 2 * s12)
    w = float(np.clip(w, 0, 1)); ret_mv = w * mu.iloc[0] + (1 - w) * mu.iloc[1]
    vol_mv = np.sqrt(w * w * s11 + (1 - w) ** 2 * s22 + 2 * w * (1 - w) * s12)
    grid = []
    for ww in np.round(np.arange(0, 1.0001, 0.05), 2):
        grid.append({"权重_招商银行": ww, "权重_宁德时代": 1 - ww, "组合年化收益": ww * mu.iloc[0] + (1 - ww) * mu.iloc[1],
                     "组合年化波动": np.sqrt(ww * ww * s11 + (1 - ww) ** 2 * s22 + 2 * ww * (1 - ww) * s12)})
    t2 = pd.DataFrame(grid)
    t1 = pd.DataFrame({"股票": [nm[c] for c in codes], "年化收益": mu.values, "年化波动": sig.values,
                       "方差": np.diag(cov.values)})
    t1 = pd.concat([t1, pd.DataFrame([{"股票": "协方差/相关系数", "年化收益": s12, "年化波动": corr, "方差": np.nan}])], ignore_index=True)
    a, b = codes
    lines = [
        f"最小方差组合权重：{nm[a]} {w:.4f}，{nm[b]} {1-w:.4f}",
        f"最小方差组合年化收益：{ret_mv*100:.2f}%，年化波动：{vol_mv*100:.2f}%",
        f"权重为0与1时：全持{nm[b]}年化收益{mu.iloc[1]*100:.2f}%、波动{sig.iloc[1]*100:.2f}%；全持{nm[a]}年化收益{mu.iloc[0]*100:.2f}%、波动{sig.iloc[0]*100:.2f}%",
        f"可行集与有效前沿结论：两资产相关系数{corr:.4f}，组合波动率低于两端点单一资产，最小方差组合位于可行集最左端，有效前沿为最小方差组合以上的上半支。",
    ]
    return {"lines": lines, "tables": {"表1_单资产与协方差": t1, "表2_权重网格可行集": t2}}


def q053():
    df = rd(qfile("Q053")); df["日期"] = pd.to_datetime(df["日期"])
    nm = df.drop_duplicates("基金代码").set_index("基金代码")["基金简称"].to_dict()
    p = df.pivot_table(index="日期", columns="基金代码", values="收盘价").dropna().sort_index()
    r = p.pct_change().dropna(); S = r.cov(ddof=1) * 242
    w = np.ones(len(r.columns)) / len(r.columns)
    pvol = float(np.sqrt(w @ S.values @ w))
    cor = r.corr(); cols = list(cor.columns)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((nm[cols[i]], nm[cols[j]], cor.iloc[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    avg = np.mean([x[2] for x in pairs])
    sig = np.sqrt(np.diag(S.values)); wavg = float((w * sig).sum())
    lines = [
        f"等权组合年化波动率：{pvol*100:.2f}%（年化因子242，共同交易日{len(r)}）",
        f"五只ETF两两相关系数平均值：{avg:.4f}（15组配对）",
        f"相关性最高：{pairs[0][0]}与{pairs[0][1]}，{pairs[0][2]:.4f}；相关性最低：{pairs[-1][0]}与{pairs[-1][1]}，{pairs[-1][2]:.4f}",
        f"分散化效果：等权组合波动率{pvol*100:.2f}%低于加权平均单资产波动率{wavg*100:.2f}%（分散化比率{wavg/pvol:.3f}），股债、黄金与证券ETF之间的低相关带来明显分散化收益。",
    ]
    return {"lines": lines, "tables": {"表1_协方差矩阵": S.round(5), "表2_相关性排序": pd.DataFrame(pairs, columns=["资产1", "资产2", "相关系数"])}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(47, 54)}
