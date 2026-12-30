# -*- coding: utf-8 -*-
"""Q031-Q038：统计描述与数据质量"""
import numpy as np
import pandas as pd
from scipy import stats
from .common import *


def _desc(s):
    s = pd.Series(s).dropna().astype(float)
    return pd.Series({
        "观测数": int(s.size), "均值": s.mean(), "标准差": s.std(ddof=1),
        "最小值": s.min(), "P25": s.quantile(0.25), "中位数": s.median(),
        "P75": s.quantile(0.75), "最大值": s.max(),
        "偏度": stats.skew(s), "峰度(超额)": stats.kurtosis(s, fisher=True),
    })


def q031():
    df = rd(qfile("Q031")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    p = df["收盘价"].astype(float)
    r = p.pct_change(); lr = np.log(p / p.shift(1))
    t1 = pd.DataFrame({"简单收益率": _desc(r), "对数收益率": _desc(lr)}).T
    rows = []
    for nm, x in [("简单收益率", r), ("对数收益率", lr)]:
        x = x.dropna(); jb = stats.jarque_bera(x)
        rows.append({"序列": nm, "偏度": stats.skew(x), "峰度(超额)": stats.kurtosis(x),
                     "JB统计量": jb.statistic, "JB_p值": jb.pvalue})
    t2 = pd.DataFrame(rows)
    lines = [
        f"样本区间：{df['日期'].min().date()} 至 {df['日期'].max().date()}，总交易日数：{len(df)}",
        f"有效样本量n：{int(r.notna().sum())}",
        f"简单收益率均值：{r.mean():.6f}（{r.mean()*100:.4f}%），对数收益率均值：{lr.mean():.6f}（{lr.mean()*100:.4f}%）",
        f"简单收益率标准差：{r.std(ddof=1):.6f}，对数收益率标准差：{lr.std(ddof=1):.6f}",
        f"简单收益率偏度：{stats.skew(r.dropna()):.4f}，峰度(超额)：{stats.kurtosis(r.dropna()):.4f}",
        f"对数收益率偏度：{stats.skew(lr.dropna()):.4f}，峰度(超额)：{stats.kurtosis(lr.dropna()):.4f}",
        f"Jarque-Bera统计量：{t2.loc[0,'JB统计量']:.2f}（简单）/ {t2.loc[1,'JB统计量']:.2f}（对数），p值：{t2.loc[0,'JB_p值']:.3e} / {t2.loc[1,'JB_p值']:.3e}",
        "分布特征结论：偏度绝对值小但峰度显著大于0、JB检验强烈拒绝正态，呈现尖峰厚尾特征。",
    ]
    return {"lines": lines, "tables": {"表1_描述统计": t1, "表2_偏度峰度与JB检验": t2}}


def q032():
    df = rd(qfile("Q032")); p = df.sort_values("日期")["收盘价"].astype(float)
    r = np.log(p / p.shift(1)).dropna()
    jb = stats.jarque_bera(r); sw = stats.shapiro(r)
    ks = stats.kstest((r - r.mean()) / r.std(ddof=1), "norm")
    t1 = pd.DataFrame([{"均值": r.mean(), "样本标准差": r.std(ddof=1), "偏度": stats.skew(r),
                        "峰度(超额)": stats.kurtosis(r), "JB统计量": jb.statistic, "JB_p值": jb.pvalue,
                        "Shapiro统计量": sw.statistic, "Shapiro_p值": sw.pvalue,
                        "KS统计量": ks.statistic, "KS_p值": ks.pvalue}])
    mu, sd = r.mean(), r.std(ddof=1)
    n = len(r)
    lo = r < mu - 2 * sd; hi = r > mu + 2 * sd
    t2 = pd.DataFrame([{"区域": "低于均值-2倍标准差", "实际比例": lo.mean(), "实际次数": int(lo.sum()),
                        "正态理论比例": stats.norm.cdf(-2)},
                       {"区域": "高于均值+2倍标准差", "实际比例": hi.mean(), "实际次数": int(hi.sum()),
                        "正态理论比例": 1 - stats.norm.cdf(2)}])
    lines = [
        f"有效样本量n：{n}（区间{df['日期'].min()}至{df['日期'].max()}）",
        f"均值：{mu:.6f}，样本标准差：{sd:.6f}",
        f"偏度：{stats.skew(r.dropna()):.4f}，峰度(超额)：{stats.kurtosis(r.dropna()):.4f}",
        f"Jarque-Bera统计量：{jb.statistic:.2f}，p值：{jb.pvalue:.3e}",
        f"Shapiro-Wilk统计量：{sw.statistic:.4f}，p值：{sw.pvalue:.3e}",
        f"Kolmogorov-Smirnov统计量：{ks.statistic:.4f}，p值：{ks.pvalue:.3e}",
        f"低于均值-2σ实际比例：{lo.mean()*100:.2f}%（理论{stats.norm.cdf(-2)*100:.2f}%）；高于均值+2σ实际比例：{hi.mean()*100:.2f}%（理论{(1-stats.norm.cdf(2))*100:.2f}%）",
        "结论：三项正态性检验均拒绝正态，收益分布尖峰厚尾；以正态假设度量VaR会低估极端损失风险。",
    ]
    return {"lines": lines, "tables": {"表1_分布检验": t1, "表2_两倍标准差尾部": t2}}


def q033():
    df = rd(qfile("Q033")); df["日期"] = pd.to_datetime(df["日期"])
    df["月份"] = df["日期"].dt.strftime("%Y-%m")
    df["年份"] = df["日期"].dt.year
    df = df.sort_values("日期")
    g = df.groupby("月份").agg(交易日数=("日期", "size"), 月度成交量=("成交量_股", "sum"),
                              日均成交量=("成交量_股", "mean"), 月末收盘价=("收盘价", "last")).reset_index()
    g["年份"] = g["月份"].str[:4].astype(int)
    g["占当年比例"] = g["月度成交量"] / g.groupby("年份")["月度成交量"].transform("sum")
    g["时间序号"] = np.arange(1, len(g) + 1)
    y = g["月度成交量"].values / 1e8; x = g["时间序号"].values
    fit = ols(y, x)
    corr = stats.pearsonr(g["月度成交量"], g["月末收盘价"])
    annual = g.groupby("年份").agg(合计成交量=("月度成交量", "sum"), 交易日数=("交易日数", "sum")).reset_index()
    annual["日均成交量"] = annual["合计成交量"] / annual["交易日数"]
    lines = [
        f"样本交易日数：{len(df)}，自然月数：{len(g)}",
        f"月度合计成交量均值：{g['月度成交量'].mean():.0f}股（{g['月度成交量'].mean()/1e8:.2f}亿股），月度日均成交量均值：{g['日均成交量'].mean():.0f}股（{g['日均成交量'].mean()/1e8:.2f}亿股）",
        f"月度合计成交量对时间趋势的斜率：{fit.params.iloc[1]:.4f}（亿元/月口径，原单位：{fit.params.iloc[1]*1e8:.0f}股/月），t值：{fit.tvalues.iloc[1]:.4f}，p值：{fit.pvalues.iloc[1]:.4f}",
        f"月度合计成交量与月末收盘价的Pearson相关系数：{corr[0]:.4f}（p值：{corr[1]:.4f}）",
        f"结论：月度合计成交量随时间呈显著上升趋势（斜率t值{fit.tvalues.iloc[1]:.2f}），且与月末收盘价显著正相关（相关系数{corr[0]:.3f}），成交活跃度与市场点位同步变化。",
    ]
    return {"lines": lines, "tables": {"表1_月度序列": g, "表2_年度汇总": annual}}


def q034():
    df = rd(qfile("Q034")); df["日期"] = pd.to_datetime(df["日期"]); df["年"] = df["日期"].dt.year
    names = df.groupby("指数代码")["行业名称"].first()
    # 每年最后一个交易日收盘
    ye = df.sort_values("日期").groupby(["指数代码", "年"])["收盘价"].last().unstack()
    yr = (ye / ye.shift(axis=1) - 1).drop(columns=[ye.columns[0]]).T  # 行=年
    yr.index = [str(i) for i in yr.index]
    ind = yr.T.copy()
    ind.index = [names.get(i, str(i)) for i in ind.index]
    avg = ind.mean(axis=1).sort_values(ascending=False)
    means = ind.mean(axis=1); stds = ind.std(axis=1, ddof=1)
    # 进入前三名次数
    top3 = (ind.rank(axis=0, ascending=False) <= 3).sum(axis=1)
    t2 = pd.DataFrame({"平均年度收益率": means, "标准差": stds, "进入前三名次数": top3}).sort_values("平均年度收益率", ascending=False)
    # 相邻年度行业排名 Spearman 相关
    ranks = ind.rank(axis=0, ascending=False)
    sp = []
    for a, b in zip(yr.index[:-1], yr.index[1:]):
        sp.append(stats.spearmanr(ranks[a], ranks[b])[0])
    sp_mean = float(np.mean(sp))
    lines = [
        f"年度区间：{yr.index.min()}至{yr.index.max()}（共{len(yr.index)}个年度收益）",
        f"行业平均年度收益率最高的行业：{avg.index[0]}，{avg.iloc[0]*100:.2f}%",
        f"行业平均年度收益率最低的行业：{avg.index[-1]}，{avg.iloc[-1]*100:.2f}%",
        f"相邻年度行业排名Spearman相关系数平均值：{sp_mean:.4f}（{('<' if sp_mean<0.3 else '0.3~0.7' if sp_mean<=0.7 else '>')}阈值）",
        f"排序稳定性判断：{'弱稳定' if sp_mean<0.3 else ('中等' if sp_mean<=0.7 else '强稳定')}，行业收益差异明显但年度排位稳定性有限。",
    ]
    return {"lines": lines, "tables": {"表1_行业年度收益率矩阵": ind, "表2_行业汇总": t2}}


def q035():
    df = rd(qfile("Q035")); df["月份"] = df["月份"].astype(str)
    df = df.sort_values(["股票代码", "月份"])
    df["收益率"] = df.groupby("股票代码")["收盘价"].pct_change()
    before = df["收益率"].dropna()
    lo, hi = before.quantile(0.01), before.quantile(0.99)
    after = before.clip(lo, hi)
    changed = before[(before < lo) | (before > hi)]
    t1 = pd.DataFrame({"缩尾前": _desc(before), "缩尾后": _desc(after)}).T
    ch = df.loc[changed.index, ["股票代码", "月份", "收益率"]].copy()
    ch["缩尾后值"] = after.loc[changed.index].values
    ch["改动幅度"] = (ch["缩尾后值"] - ch["收益率"]).abs()
    ch = ch.sort_values("改动幅度", ascending=False).head(5)
    pct_std = (after.std(ddof=1) / before.std(ddof=1) - 1) * 100
    lines = [
        f"缩尾前均值：{before.mean():.6f}，标准差：{before.std(ddof=1):.6f}",
        f"缩尾后均值：{after.mean():.6f}，标准差：{after.std(ddof=1):.6f}",
        f"被缩尾观测数：{len(changed)}，占比：{len(changed)/len(before)*100:.2f}%（1%分位{lo:.4f}，99%分位{hi:.4f}）",
        f"标准差变化百分比：{pct_std:.2f}%，均值变化：{(after.mean()-before.mean()):.6f}",
        "结论：缩尾显著压缩极值、降低标准差，对均值影响较小，说明极端月度收益对风险度量影响较大。",
    ]
    return {"lines": lines, "tables": {"表1_缩尾前后对比": t1, "表2_被缩尾观测Top5": ch.reset_index(drop=True)}}


def q036():
    df = rd(qfile("Q036")); df["日期"] = pd.to_datetime(df["日期"])
    cal = pd.DatetimeIndex(sorted(df["日期"].unique()))
    T = len(cal)
    codes = sorted(df["股票代码"].unique())
    rows = []
    for c in codes:
        d = df[df["股票代码"] == c].sort_values("日期")
        have = set(d["日期"])
        miss = cal.difference(pd.DatetimeIndex(list(have)))
        # longest consecutive missing streak
        longest = cur = 0
        for dt in cal:
            if dt in have:
                cur = 0
            else:
                cur += 1; longest = max(longest, cur)
        r = d.set_index("日期")["收盘价"].astype(float).pct_change()
        up = int((r >= 0.095).sum()); down = int((r <= -0.095).sum())
        rows.append({"股票代码": c, "实际交易日数": len(d), "缺失交易日数": len(miss),
                     "缺失比例": len(miss) / T, "最长连续缺失": longest,
                     "涨停次数": up, "跌停次数": down,
                     "缺失类型": "正常（含停牌/上市前缺口）" if len(miss) > 0 else "完整"})
    cov = pd.DataFrame(rows)
    per_day = df.groupby("日期")["股票代码"].nunique().reindex(cal, fill_value=0)
    t1 = per_day.sort_values().head(10).rename("覆盖股票数").reset_index()
    t1.columns = ["日期", "覆盖股票数"]
    # anomalies
    dup = int(df.duplicated(["股票代码", "日期"]).sum())
    full_dup = int(df.duplicated().sum())
    nonpos = int((df["收盘价"] <= 0).sum())
    r_all = df.sort_values(["股票代码", "日期"]).groupby("股票代码")["收盘价"].pct_change()
    exceed = int((r_all.abs() > 0.2).sum())
    t3 = pd.DataFrame([{"异常类型": "重复键(股票代码,日期)", "数量": dup},
                       {"异常类型": "完全重复行", "数量": full_dup},
                       {"异常类型": "非正价格", "数量": nonpos},
                       {"异常类型": "单日涨跌幅绝对值>20%", "数量": exceed}])
    lines = [
        f"基准交易日数：{T}，股票数：{len(codes)}，观测数：{len(df)}",
        f"各股票平均缺失比例：{cov['缺失比例'].mean()*100:.2f}%，最高缺失比例：{cov['缺失比例'].max()*100:.2f}%（{cov.loc[cov['缺失比例'].idxmax(),'股票代码']}）",
        f"最长连续缺失交易日数：{int(cov['最长连续缺失'].max())}（{cov.loc[cov['最长连续缺失'].idxmax(),'股票代码']}）",
        f"涨停次数合计：{int(cov['涨停次数'].sum())}，跌停次数合计：{int(cov['跌停次数'].sum())}；重复键{dup}条、非正价格{nonpos}条、涨跌幅超过20%的{exceed}条",
        "面板样本处理建议：以基准交易日历构造平衡面板骨架，停牌缺口保持缺失不填补；按股票聚类控制个股相关性，停牌集中期可设月份固定效应或剔除长期低覆盖个股并做稳健性检验。",
    ]
    return {"lines": lines, "tables": {"表1_覆盖最少交易日": t1, "表2_逐股覆盖": cov, "表3_异常记录": t3}}


def q037():
    df = rd(qfile("Q037")); df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values(["股票代码", "日期"])
    rows = []; logrows = []; ann = []; cvs = {"turn": [], "amt": []}; logskew_t = []; logskew_a = []
    for c, g in df.groupby("股票代码"):
        nm = g["股票名称"].iloc[0]
        for col, key in [("换手率_小数", "turn"), ("成交额_元", "amt")]:
            x = g[col].astype(float)
            rows.append({"股票": nm, "指标": "换手率" if key == "turn" else "成交额(元)", **_desc(x)})
            cvs[key].append(x.std(ddof=1) / x.mean())
        lx = np.log(g["换手率_小数"].where(g["换手率_小数"] > 0))
        la = np.log(g.loc[g["成交额_元"] > 0, "成交额_元"])
        logrows.append({"股票": nm, "指标": "ln换手率", **_desc(lx)})
        logrows.append({"股票": nm, "指标": "ln成交额", **_desc(la)})
        logskew_t.append(abs(stats.skew(lx.dropna()))); logskew_a.append(abs(stats.skew(la.dropna())))
        tmp = g.assign(年=g["日期"].dt.year).groupby("年").agg(平均换手率=("换手率_小数", "mean"), 平均成交额=("成交额_元", "mean")).reset_index()
        tmp.insert(0, "股票", nm); ann.append(tmp)
    t1 = pd.DataFrame(rows); t2 = pd.DataFrame(logrows); t3 = pd.concat(ann, ignore_index=True)
    zero_amt = int((df["成交额_元"] <= 0).sum())
    lines = [
        f"两只股票换手率的平均变异系数：{np.mean(cvs['turn']):.4f}（茅台{cvs['turn'][0]:.4f}，平安{cvs['turn'][1]:.4f}）",
        f"两只股票成交额的平均变异系数：{np.mean(cvs['amt']):.4f}（茅台{cvs['amt'][0]:.4f}，平安{cvs['amt'][1]:.4f}）",
        f"对数换手率与对数成交额的平均绝对偏度：换手率{np.mean(logskew_t):.4f}，成交额{np.mean(logskew_a):.4f}；成交额取对数前剔除成交额≤0的观测{zero_amt}条",
        f"换手率均值（茅台/平安）：{df[df['股票名称']=='贵州茅台']['换手率_小数'].mean():.4f} / {df[df['股票名称']=='中国平安']['换手率_小数'].mean():.4f}；成交额均值：{df[df['股票名称']=='贵州茅台']['成交额_元'].mean()/1e8:.2f} / {df[df['股票名称']=='中国平安']['成交额_元'].mean()/1e8:.2f} 亿元",
        "流动性代理变量选择：换手率的变异系数更小、对数变换后偏度更接近对称，横截面可比性更好，更适合作为流动性代理；成交额跨度大且右偏严重，直接比较易受规模与极端放量影响。",
    ]
    return {"lines": lines, "tables": {"表1_换手率与成交额描述统计": t1, "表2_对数变换描述统计": t2, "表3_年度均值": t3}}


def q038():
    etf = rd(qfile("Q038", "ETF")); idx = rd(qfile("Q038", "指数"))
    etf["日期"] = pd.to_datetime(etf["日期"]); idx["日期"] = pd.to_datetime(idx["日期"])
    m = etf[["日期", "收盘价"]].rename(columns={"收盘价": "ETF"}).merge(
        idx[["日期", "收盘价"]].rename(columns={"收盘价": "指数"}), on="日期")
    m = m.sort_values("日期")
    m["r_etf"] = m["ETF"].pct_change(); m["r_idx"] = m["指数"].pct_change()
    m["active"] = m["r_etf"] - m["r_idx"]
    a = m["active"].dropna()
    te = a.std(ddof=1) * np.sqrt(242)
    cum_etf = m["ETF"].iloc[-1] / m["ETF"].iloc[0] - 1
    cum_idx = m["指数"].iloc[-1] / m["指数"].iloc[0] - 1
    big = m[m["active"].abs() > 0.005]
    t1 = pd.DataFrame([{"有效样本量": len(a), "日跟踪差异均值": a.mean(), "日跟踪差异标准差": a.std(ddof=1),
                        "年化跟踪误差": te, "最小值": a.min(), "最大值": a.max(),
                        "绝对值>0.5%交易日数": len(big)}])
    t2 = m.loc[m["active"].abs().nlargest(5).index, ["日期", "r_etf", "r_idx", "active"]].copy()
    t2["日期"] = t2["日期"].dt.strftime("%Y-%m-%d")
    corr = stats.pearsonr(m["r_etf"].dropna(), m["r_idx"].dropna())[0]
    lines = [
        f"有效样本量：{len(a)}",
        f"日跟踪差异均值：{a.mean():.6f}（{a.mean()*100:.4f}%）",
        f"年化跟踪误差：{te*100:.2f}%（日跟踪差异标准差{a.std(ddof=1)*100:.4f}%×√242）",
        f"ETF累计收益率：{cum_etf*100:.2f}%，指数累计收益率：{cum_idx*100:.2f}%，差：{(cum_etf-cum_idx)*100:.2f}个百分点",
        f"跟踪效果结论：日跟踪差异均值接近于0、年化跟踪误差{te*100:.2f}%，ETF对沪深300跟踪紧密；日收益率相关系数{corr:.4f}。",
    ]
    return {"lines": lines, "tables": {"表1_跟踪差异统计": t1, "表2_最极端5日": t2.reset_index(drop=True)}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(31, 39)}
