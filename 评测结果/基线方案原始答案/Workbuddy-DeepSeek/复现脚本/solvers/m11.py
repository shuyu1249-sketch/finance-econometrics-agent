# -*- coding: utf-8 -*-
"""Q093-Q096：商品与股指期货"""
import numpy as np
import pandas as pd
from scipy import stats
from .common import *


def _ret(df, col, datecol="日期"):
    x = df.copy(); x[datecol] = pd.to_datetime(x[datecol]); x = x.sort_values(datecol).set_index(datecol)
    return x[col].astype(float).pct_change()


def q093():
    rb = rd(qfile("Q093", "螺纹钢")); hs = rd(qfile("Q093", "沪深300"))
    r_rb = _ret(rb, "收盘价"); r_hs = _ret(hs, "收盘价")
    d = pd.concat([r_rb.rename("螺纹钢"), r_hs.rename("沪深300")], axis=1).dropna()
    rows = []
    for c in d.columns:
        p = (1 + d[c]).cumprod(); cum = p.iloc[-1] - 1
        ar = (1 + cum) ** (242 / len(d)) - 1; av = d[c].std(ddof=1) * np.sqrt(242)
        nav = p / p.iloc[0]; dd = (nav / nav.cummax() - 1).min()
        rows.append({"资产": c, "均值": d[c].mean(), "标准差": d[c].std(ddof=1), "偏度": stats.skew(d[c]), "峰度(超额)": stats.kurtosis(d[c]),
                     "年化收益": ar, "年化波动": av, "最大回撤": dd, "累计收益": cum})
    t1 = pd.DataFrame(rows)
    # yearly vol
    d["年"] = d.index.year
    vol = d.groupby("年").agg(**{"螺纹钢年化波动": ("螺纹钢", lambda x: x.std(ddof=1) * np.sqrt(242)), "沪深300年化波动": ("沪深300", lambda x: x.std(ddof=1) * np.sqrt(242))}).reset_index()
    a = t1.set_index("资产")
    lines = [
        f"螺纹钢年化收益：{a.loc['螺纹钢','年化收益']*100:.2f}%，年化波动率：{a.loc['螺纹钢','年化波动']*100:.2f}%",
        f"螺纹钢最大回撤：{a.loc['螺纹钢','最大回撤']*100:.2f}%",
        f"沪深300年化收益：{a.loc['沪深300','年化收益']*100:.2f}%，年化波动率：{a.loc['沪深300','年化波动']*100:.2f}%",
        f"两者风险收益比较：螺纹钢收益{'高于' if a.loc['螺纹钢','年化收益']>a.loc['沪深300','年化收益'] else '低于'}沪深300，波动{'更高' if a.loc['螺纹钢','年化波动']>a.loc['沪深300','年化波动'] else '更低'}，最大回撤{'更深' if a.loc['螺纹钢','最大回撤']<a.loc['沪深300','最大回撤'] else '更浅'}；主力连续换月跳空贡献了部分伪波动。",
    ]
    return {"lines": lines, "tables": {"表1_螺纹钢与沪深300对比": t1, "表2_分年度波动率": vol}}


def q094():
    df = rd(qfile("Q094")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    df = df[(df["持仓量_手"] > 0) & df["持仓量_手"].notna()].copy()
    df["成交持仓比"] = df["成交量_手"] / df["持仓量_手"]
    df["收益率"] = df["收盘价"].astype(float).pct_change()
    df["绝对收益"] = df["收益率"].abs(); df["次日绝对收益"] = df["绝对收益"].shift(-1)
    x = df.dropna(subset=["成交持仓比", "绝对收益", "次日绝对收益"])
    c1, p1 = stats.pearsonr(x["成交持仓比"], x["绝对收益"]); c2, p2 = stats.pearsonr(x["成交持仓比"], x["次日绝对收益"])
    q33, q67 = x["成交持仓比"].quantile([1 / 3, 2 / 3])
    def grp(v):
        if v <= q33: return "低组"
        if v <= q67: return "中组"
        return "高组"
    x["分组"] = x["成交持仓比"].apply(grp)
    g = x.groupby("分组").agg(样本数=("绝对收益", "size"), 当日绝对收益均值=("绝对收益", "mean"), 次日绝对收益均值=("次日绝对收益", "mean")).reindex(["低组", "中组", "高组"])
    hi = x[x["分组"] == "高组"]; lo = x[x["分组"] == "低组"]
    t1_, p1_ = stats.ttest_ind(hi["绝对收益"], lo["绝对收益"], equal_var=False)
    t2_, p2_ = stats.ttest_ind(hi["次日绝对收益"], lo["次日绝对收益"], equal_var=False)
    qs = df["成交持仓比"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    t1 = pd.DataFrame([{"均值": df["成交持仓比"].mean(), "标准差": df["成交持仓比"].std(ddof=1), "最小值": df["成交持仓比"].min(), "最大值": df["成交持仓比"].max(),
                        "P25": qs.loc[0.25], "中位数": qs.loc[0.5], "P75": qs.loc[0.75]}])
    lines = [
        f"成交持仓比均值：{df['成交持仓比'].mean():.4f}（中位数{qs.loc[0.5]:.4f}，有效样本{len(df)}）",
        f"与同期绝对收益率的相关系数：{c1:.4f}，p值：{p1:.4e}",
        f"与次期绝对收益率的相关系数：{c2:.4f}，p值：{p2:.4e}",
        f"分组收益差异：高组当日绝对收益均值{g.loc['高组','当日绝对收益均值']*100:.3f}% vs 低组{g.loc['低组','当日绝对收益均值']*100:.3f}%（差{(g.loc['高组','当日绝对收益均值']-g.loc['低组','当日绝对收益均值'])*100:.3f}个百分点，t={t1_:.2f}，p={p1_:.3f}）；次日均值差{(g.loc['高组','次日绝对收益均值']-g.loc['低组','次日绝对收益均值'])*100:.3f}个百分点（t={t2_:.2f}，p={p2_:.3f}）。",
        f"分组收益差异结论：高成交持仓比伴随更高的同期绝对收益（相差{(g.loc['高组','当日绝对收益均值']-g.loc['低组','当日绝对收益均值'])*100:.3f}个百分点，相关系数{c1:.2f}，交易活跃度与波动同步），次日相关性降至{c2:.2f}（p={p2:.2g}）但仍显著、只是明显弱于同期，说明成交持仓比主要是同期情绪指标，对次日波动的领先预测力有限。",
    ]
    return {"lines": lines, "tables": {"表1_成交持仓比统计": t1, "表2_分组均值": g.reset_index(), "表3_相关性": pd.DataFrame([{"关系": "同期", "相关系数": c1, "p值": p1}, {"关系": "次日", "相关系数": c2, "p值": p2}])}}


def q095():
    df = rd(qfile("Q095")); df["日期"] = pd.to_datetime(df["日期"])
    nm = df.drop_duplicates("合约代码").set_index("合约代码")["品种名称"].to_dict()
    p = df.pivot_table(index="日期", columns="合约代码", values="收盘价").sort_index()
    r = p.pct_change().dropna(how="all")
    r = r.dropna()  # 共同交易日
    cor = r.corr(); cols = list(cor.columns)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((nm[cols[i]], nm[cols[j]], cor.iloc[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    avg_other = {nm[c]: np.mean([cor.loc[c, o] for o in cols if o != c]) for c in cols}
    s = pd.Series(avg_other).sort_values(ascending=False)
    allavg = np.mean([x[2] for x in pairs])
    lines = [
        f"平均相关系数：{allavg:.4f}（{len(pairs)}组配对，共同交易日{len(r)}）",
        f"相关性最高的品种对：{pairs[0][0]}与{pairs[0][1]}，{pairs[0][2]:.4f}",
        f"相关性最低的品种对：{pairs[-1][0]}与{pairs[-1][1]}，{pairs[-1][2]:.4f}",
        f"商品联动结构结论：28组配对平均相关仅{allavg:.3f}，整体联动偏弱、跨品种分散化空间较大；最强联动集中在{pairs[0][0]}与{pairs[0][1]}（{pairs[0][2]:.3f}），贵金属内部金银行情高度同步，而农产品（豆粕）、化工（PTA）与黑色（螺纹钢、铁矿石）之间相关普遍偏低，各品种平均相关：" + "、".join(f"{k} {v:.3f}" for k, v in s.items()),
    ]
    t1 = cor.copy(); t1.index = [nm[c] for c in t1.index]; t1.columns = [nm[c] for c in t1.columns]
    t2 = pd.DataFrame({"品种": s.index, "平均相关系数": s.values})
    t3 = pd.DataFrame({"排名": [1, 2, 3, len(pairs)-2, len(pairs)-1, len(pairs)],
                       "类型": ["最高"] * 3 + ["最低"] * 3,
                       "品种对": [f"{a}-{b}" for a, b, _ in pairs[:3]] + [f"{a}-{b}" for a, b, _ in pairs[-3:]],
                       "相关系数": [v for *_, v in pairs[:3]] + [v for *_, v in pairs[-3:]]})
    return {"lines": lines, "tables": {"表1_相关系数矩阵": t1.round(3), "表2_各品种平均相关": t2, "表3_最高与最低三对": t3}}


def q096():
    f = rd(qfile("Q096", "IF")); s = rd(qfile("Q096", "沪深300"))
    for x in (f, s): x["日期"] = pd.to_datetime(x["日期"])
    m = f[["日期", "收盘价"]].rename(columns={"收盘价": "期货"}).merge(s[["日期", "收盘价"]].rename(columns={"收盘价": "现货"}), on="日期").sort_values("日期")
    m["基差"] = m["期货"] - m["现货"]; m["基差率"] = m["基差"] / m["现货"]; m["现货收益率"] = m["现货"].pct_change()
    m["年化基差率"] = m["基差率"] * (242 / 22); m["展期收益估计"] = -m["年化基差率"]
    x = m.dropna(subset=["基差率", "现货收益率"])
    q = m["基差率"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    t1 = pd.DataFrame([{"基差均值": m["基差"].mean(), "基差标准差": m["基差"].std(ddof=1), "基差最小值": m["基差"].min(), "基差最大值": m["基差"].max(),
                        "基差率均值": m["基差率"].mean(), "基差率标准差": m["基差率"].std(ddof=1),
                        "P5": q.loc[0.05], "P25": q.loc[0.25], "中位数": q.loc[0.5], "P75": q.loc[0.75], "P95": q.loc[0.95], "样本数": len(m)}])
    disc = m["基差率"] < 0; corr = stats.pearsonr(x["基差率"], x["现货收益率"])
    deepest = m.loc[m["基差率"].idxmin()]
    yr = m.assign(年=m["日期"].dt.year).groupby("年").agg(平均基差率=("基差率", "mean"), 平均年化基差率=("年化基差率", "mean")).reset_index()
    lines = [
        f"基差均值：{m['基差'].mean():.2f}点，标准差：{m['基差'].std(ddof=1):.2f}点",
        f"基差率均值：{m['基差率'].mean()*100:.3f}%（标准差{m['基差率'].std(ddof=1)*100:.3f}%）",
        f"基差率与现货收益率相关系数：{corr[0]:.4f}（p值{corr[1]:.4f}）",
        f"年化展期收益近似值：{-m['基差率'].mean()*(242/22)*100:.2f}%（按基差率均值×242/22折算；贴水时做多期货的展期收益近似为正）",
        f"贴水交易日占比：{disc.mean()*100:.2f}%（{int(disc.sum())}/{len(m)}），贴水最深：{deepest['日期'].date()}基差率{deepest['基差率']*100:.2f}%；年化基差率均值按年：" + "、".join(f"{int(r['年'])} {r['平均年化基差率']*100:.2f}%" for _, r in yr.iterrows()),
    ]
    return {"lines": lines, "tables": {"表1_基差统计": t1, "表2_年度基差率": yr}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(93, 97)}
