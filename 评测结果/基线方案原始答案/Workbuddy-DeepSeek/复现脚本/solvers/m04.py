# -*- coding: utf-8 -*-
"""Q054-Q058：统计推断与假设检验"""
import numpy as np
import pandas as pd
from scipy import stats
from .common import *


def _daily_ret(q, kw=None):
    df = rd(qfile(q, kw)); df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期"); return df.set_index("日期")["收盘价"].astype(float).pct_change().dropna()


def q054():
    r = _daily_ret("Q054"); n = len(r); m = r.mean(); sd = r.std(ddof=1); se = sd / np.sqrt(n)
    t, p = stats.ttest_1samp(r, 0); ci = stats.t.interval(0.95, n - 1, loc=m, scale=se)
    t1 = pd.DataFrame([{"样本量": n, "均值": m, "样本标准差": sd, "标准误": se, "t值": t, "自由度": n - 1,
                        "双侧p值": p, "CI下限": ci[0], "CI上限": ci[1],
                        "年化均值": m * 242, "年化CI下限": ci[0] * 242, "年化CI上限": ci[1] * 242}])
    subs = []
    for nm, a, b in [("2015-2019", "2015-01-01", "2019-12-31"), ("2020-2026", "2020-01-01", "2026-12-31")]:
        x = r.loc[a:b]; tt, pp = stats.ttest_1samp(x, 0)
        subs.append({"子区间": nm, "样本量": len(x), "均值": x.mean(), "t值": tt, "p值": pp})
    lines = [
        f"样本量：{n}；日收益率均值：{m:.6f}（{m*100:.4f}%）",
        f"t统计量：{t:.4f}，自由度：{n-1}，双侧p值：{p:.4f}",
        f"日均值95%置信区间：[{ci[0]:.6f}, {ci[1]:.6f}]，年化均值{m*242*100:.2f}%（年化区间[{ci[0]*242*100:.2f}%, {ci[1]*242*100:.2f}%]）",
        f"显著性结论：在5%水平下{'拒绝' if p<0.05 else '不能拒绝'}日收益率均值为零的原假设；统计显著性不等于经济显著性，日频均值虽小但样本量大使微小偏离也可能显著。",
    ]
    return {"lines": lines, "tables": {"表1_单样本t检验": t1, "表2_子区间检验": pd.DataFrame(subs)}}


def q055():
    df = rd(qfile("Q055")); df["日期"] = pd.to_datetime(df["日期"])
    nm = df.drop_duplicates("指数代码").set_index("指数代码")["行业名称"].to_dict()
    p = df.pivot_table(index="日期", columns="指数代码", values="收盘价").sort_index()
    r = p.pct_change().dropna(); cols = list(r.columns)
    # identify bank and electronics
    bank = [c for c in cols if "银行" in nm[c]][0]; elec = [c for c in cols if "电子" in nm[c]][0]
    x = r[bank]; y = r[elec]; n1, n2 = len(x), len(y)
    lev = stats.levene(x, y, center="mean")
    ts, ps = stats.ttest_ind(x, y, equal_var=True); tw, pw = stats.ttest_ind(x, y, equal_var=False)
    diff = x.mean() - y.mean()
    sp = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    se_s = sp * np.sqrt(1 / n1 + 1 / n2); df_s = n1 + n2 - 2
    ci_s = (diff - stats.t.ppf(0.975, df_s) * se_s, diff + stats.t.ppf(0.975, df_s) * se_s)
    se_w = np.sqrt(x.var(ddof=1) / n1 + y.var(ddof=1) / n2)
    df_w = se_w ** 4 / ((x.var(ddof=1) / n1) ** 2 / (n1 - 1) + (y.var(ddof=1) / n2) ** 2 / (n2 - 1))
    ci_w = (diff - stats.t.ppf(0.975, df_w) * se_w, diff + stats.t.ppf(0.975, df_w) * se_w)
    t1 = pd.DataFrame([{"行业": nm[bank], "样本量": n1, "均值": x.mean(), "标准差": x.std(ddof=1), "方差": x.var(ddof=1)},
                       {"行业": nm[elec], "样本量": n2, "均值": y.mean(), "标准差": y.std(ddof=1), "方差": y.var(ddof=1)}])
    t2 = pd.DataFrame([
        {"检验": "Student等方差", "t值": ts, "自由度": df_s, "p值": ps, "均值差": diff, "CI下限": ci_s[0], "CI上限": ci_s[1], "年化差异": diff * 242},
        {"检验": "Welch不等方差", "t值": tw, "自由度": df_w, "p值": pw, "均值差": diff, "CI下限": ci_w[0], "CI上限": ci_w[1], "年化差异": diff * 242}])
    lines = [
        f"两个行业收益率均值：{nm[bank]} {x.mean()*100:.4f}%，{nm[elec]} {y.mean()*100:.4f}%",
        f"均值差（{nm[bank]}−{nm[elec]}）：{diff*100:.4f}%/日，年化差异{diff*242*100:.2f}%",
        f"等方差t检验：t={ts:.4f}，p={ps:.4f}；不等方差Welch检验：t={tw:.4f}，p={pw:.4f}",
        f"方差齐性Levene检验统计量{lev.statistic:.4f}，p值{lev.pvalue:.4e}，两组方差{'不齐' if lev.pvalue<0.05 else '无显著差异'}",
        f"结论：在5%显著性水平下{'拒绝' if ps<0.05 else '不能拒绝'}两行业日收益率均值相等的原假设（等方差与Welch结论一致时为稳健结论）。",
    ]
    return {"lines": lines, "tables": {"表1_行业描述统计": t1, "表2_t检验对比": t2}}


def q056():
    df = rd(qfile("Q056")); df["日期"] = pd.to_datetime(df["日期"]); df["年"] = df["日期"].dt.year
    rows = []
    for c, g in df.groupby("股票代码"):
        nm0 = g["股票名称"].iloc[0]; d = {}
        for y in [2019, 2024]:
            x = g[g["年"] == y].sort_values("日期")["收盘价"].astype(float).pct_change().dropna()
            d[y] = (len(x), x.std(ddof=1) * np.sqrt(242))
        rows.append({"股票代码": c, "股票名称": nm0, "2019交易日数": d[2019][0], "2024交易日数": d[2024][0],
                     "2019年化波动率": d[2019][1], "2024年化波动率": d[2024][1],
                     "配对差值(2024-2019)": d[2024][1] - d[2019][1]})
    t = pd.DataFrame(rows); sub = t[(t["2019交易日数"] >= 200) & (t["2024交易日数"] >= 200)].copy()
    a, b = sub["2019年化波动率"], sub["2024年化波动率"]
    tt, pp = stats.ttest_rel(b, a)
    ti, pi = stats.ttest_ind(b, a, equal_var=False)
    up = int((sub["配对差值(2024-2019)"] > 0).sum()); down = int((sub["配对差值(2024-2019)"] < 0).sum())
    lines = [
        f"进入配对样本的股票数：{len(sub)}（要求两年有效交易日数均≥200，剔除{len(t)-len(sub)}只）",
        f"2019年平均年化波动率：{a.mean()*100:.2f}%",
        f"2024年平均年化波动率：{b.mean()*100:.2f}%",
        f"配对t值：{tt:.4f}，p值：{pp:.4e}（配对差值均值{(b-a).mean()*100:.2f}个百分点）；独立样本Welch t={ti:.4f}，p={pi:.4e}",
        f"波动率上升股票数：{up}，下降股票数：{down}；结论：2024年个股波动率整体{'显著高于' if tt>0 and pp<0.05 else ('显著低于' if tt<0 and pp<0.05 else '与')}2019年{'（配对设计控制个股异质性，较独立检验更有效）' if pp<0.05 else '无显著差异'}。",
    ]
    return {"lines": lines, "tables": {"表1_30只股票波动率与配对差": t, "表2_配对与独立t检验": pd.DataFrame([
        {"检验": "配对t检验", "t值": tt, "p值": pp, "样本数": len(sub)},
        {"检验": "独立样本Welch t", "t值": ti, "p值": pi, "样本数": len(sub)}])}}


def q057():
    df = rd(qfile("Q057")); df["日期"] = pd.to_datetime(df["日期"])
    nm = df.drop_duplicates("股票代码").set_index("股票代码")["股票名称"].to_dict()
    p = df.pivot_table(index="日期", columns="股票代码", values="收盘价").sort_index()
    r = p.pct_change().dropna(); cols = list(r.columns)
    m = [c for c in cols if "茅台" in nm[c]][0]; j = [c for c in cols if "京东方" in nm[c]][0]
    x, y = r[m], r[j]; n1, n2 = len(x), len(y)
    v1, v2 = x.var(ddof=1), y.var(ddof=1); F = v1 / v2
    pF = 2 * min(stats.f.cdf(F, n1 - 1, n2 - 1), 1 - stats.f.cdf(F, n1 - 1, n2 - 1))
    lev = stats.levene(x, y, center="median")
    vol1, vol2 = np.sqrt(v1 * 242), np.sqrt(v2 * 242)
    # CI for variance ratio
    lo = F / stats.f.ppf(0.975, n1 - 1, n2 - 1); hi = F / stats.f.ppf(0.025, n1 - 1, n2 - 1)
    t1 = pd.DataFrame([{"股票": nm[m], "样本量": n1, "日收益率方差": v1, "样本标准差": np.sqrt(v1), "年化波动率": vol1},
                       {"股票": nm[j], "样本量": n2, "日收益率方差": v2, "样本标准差": np.sqrt(v2), "年化波动率": vol2}])
    t2 = pd.DataFrame([{"检验": "F检验(方差比)", "统计量": F, "分子自由度": n1 - 1, "分母自由度": n2 - 1, "p值": pF},
                       {"检验": "Levene检验(中位数)", "统计量": lev.statistic, "分子自由度": 1, "分母自由度": n1 + n2 - 2, "p值": lev.pvalue}])
    t3 = pd.DataFrame([{"年化波动率之比": vol1 / vol2, "CI下限": np.sqrt(lo), "CI上限": np.sqrt(hi)}])
    lines = [
        f"两只股票日收益率方差：{nm[m]} {v1:.8f}，{nm[j]} {v2:.8f}",
        f"F统计量：{F:.4f}，p值：{pF:.4e}",
        f"Levene统计量：{lev.statistic:.4f}，p值：{lev.pvalue:.4e}",
        f"年化波动率之比（{nm[m]}/{nm[j]}）：{vol1/vol2:.4f}，95%CI[{np.sqrt(lo):.4f}, {np.sqrt(hi):.4f}]",
        f"风险差异结论：在5%水平下{'拒绝' if (pF<0.05 or lev.pvalue<0.05) else '不能拒绝'}方差相等原假设，{nm[m] if vol1>vol2 else nm[j]}的日收益波动显著更大。",
    ]
    return {"lines": lines, "tables": {"表1_方差描述": t1, "表2_方差齐性检验": t2, "表3_年化波动率比CI": t3}}


def q058():
    df = rd(qfile("Q058")); df["日期"] = pd.to_datetime(df["日期"])
    nm = df.drop_duplicates("基金代码").set_index("基金代码")["基金简称"].to_dict()
    p = df.pivot_table(index="日期", columns="基金代码", values="收盘价").dropna().sort_index()
    r = p.pct_change().dropna(); cols = list(r.columns)
    a = [c for c in cols if "300" in nm[c] and "500" not in nm[c]][0]; b = [c for c in cols if "500" in nm[c]][0]
    x, y = r[a], r[b]; n1, n2 = len(x), len(y); diff = x.mean() - y.mean()
    tw, pw = stats.ttest_ind(x, y, equal_var=False)
    sp = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    d = diff / sp
    t1 = pd.DataFrame([{"ETF": nm[a], "样本量": n1, "均值": x.mean(), "标准差": x.std(ddof=1)},
                       {"ETF": nm[b], "样本量": n2, "均值": y.mean(), "标准差": y.std(ddof=1)}])
    size = "小效应" if abs(d) < 0.2 else ("中等效应" if abs(d) <= 0.5 else "大效应")
    t2 = pd.DataFrame([{"均值差": diff, "Welch_t": tw, "p值": pw, "Cohen_d": d, "年化收益差": diff * 242, "效应量级": size}])
    lines = [
        f"日收益率均值差（{nm[a]}−{nm[b]}）：{diff:.6f}（{diff*100:.4f}%）",
        f"Welch t值：{tw:.4f}，p值：{pw:.4f}",
        f"Cohen's d：{d:.4f}（{size}）",
        f"年化收益差：{diff*242*100:.2f}%",
        f"统计显著与经济显著结论：p={pw:.4f}，在5%水平下{'统计显著' if pw<0.05 else '统计不显著'}；效应量|d|={abs(d):.3f}属{size}，经济显著性{'有限' if abs(d)<0.2 else '中等'}，是否具有投资价值需结合成本与风险判断。",
    ]
    return {"lines": lines, "tables": {"表1_描述统计": t1, "表2_检验与效应量": t2}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(54, 59)}
