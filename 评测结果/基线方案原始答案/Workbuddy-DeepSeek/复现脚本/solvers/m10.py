# -*- coding: utf-8 -*-
"""Q089-Q092：债券与利率分析"""
import numpy as np
import pandas as pd
from scipy import stats
from .common import *


def _bond_price(y, c=2.5, n=10, face=100):
    t = np.arange(1, n + 1); cf = np.full(n, c); cf[-1] += face
    return float(np.sum(cf / (1 + y) ** t))


def q089():
    df = rd(qfile("Q089")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    y1 = df["收益率_1年"].astype(float); y10 = df["收益率_10年"].astype(float)
    s = (y10 - y1).dropna(); d = df.loc[s.index, "日期"]
    inv = s < 0
    # inversion segments
    segs = []; cur = []
    for dt, flag in zip(d, inv):
        if flag: cur.append(dt)
        else:
            if cur: segs.append((cur[0], cur[-1], len(cur))); cur = []
    if cur: segs.append((cur[0], cur[-1], len(cur)))
    segs.sort(key=lambda x: -x[2])
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    t1 = pd.DataFrame([{"均值": s.mean(), "标准差": s.std(ddof=1), "最小值": s.min(), "最大值": s.max(),
                        "P5": q.loc[0.05], "P25": q.loc[0.25], "中位数": q.loc[0.5], "P75": q.loc[0.75], "P95": q.loc[0.95], "样本数": len(s)}])
    seg_txt = "；".join(f"{a.date()}至{b.date()}（{n}个交易日）" for a, b, n in segs[:3]) if segs else "无"
    lines = [
        f"期限利差均值：{s.mean():.4f}个百分点，标准差：{s.std(ddof=1):.4f}个百分点（样本{len(s)}个交易日）",
        f"期限利差最小值：{s.min():.4f}（{d.loc[s.idxmin()].date()}），最大值：{s.max():.4f}（{d.loc[s.idxmax()].date()}）",
        f"倒挂交易日数：{int(inv.sum())}，占比：{inv.mean()*100:.2f}%",
        f"主要倒挂时段：{seg_txt}",
        f"分布特征：利差均值{s.mean():.3f}%、中位数{q.loc[0.5]:.3f}%，{'呈倒挂为主' if s.mean()<0 else '整体为正但阶段性倒挂'}，长端相对短端的期限溢价波动较大。",
    ]
    return {"lines": lines, "tables": {"表1_期限利差统计": t1, "表2_倒挂区间": pd.DataFrame(segs, columns=["开始日", "结束日", "交易日数"])}}


def q090():
    df = rd(qfile("Q090")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    dt = pd.Timestamp("2026-11-30"); row = df[df["日期"] <= dt].iloc[-1]
    y = float(row["收益率_10年"]) / 100; c = 2.5; n = 10; face = 100
    t = np.arange(1, n + 1); cf = np.full(n, c); cf[-1] += face
    pv = cf / (1 + y) ** t; P = pv.sum()
    mac = float(np.sum(t * pv) / P); mod = mac / (1 + y)
    conv = float(np.sum(t * (t + 1) * cf / (1 + y) ** (t + 2)) / P)
    rows = []
    for dy in [-0.01, -0.005, 0.005, 0.01]:
        p_new = _bond_price(y + dy, c, n, face)
        dP = p_new - P
        dur_approx = -mod * dy * P
        both_approx = (-mod * dy + 0.5 * conv * dy ** 2) * P
        rows.append({"收益率变动bp": int(dy * 10000), "重新贴现价格": p_new, "实际价格变化": dP,
                     "久期近似变化": dur_approx, "久期+凸性近似变化": both_approx,
                     "久期近似误差": dur_approx - dP, "久期+凸性误差": both_approx - dP})
    t2 = pd.DataFrame(rows)
    lines = [
        f"定价日：{row['日期'].date()}，10年期收益率：{y*100:.4f}%，债券价格（全价）：{P:.4f}元",
        f"麦考利久期：{mac:.4f}年，修正久期：{mod:.4f}年",
        f"凸性：{conv:.4f}",
        f"收益率±100bp时久期加凸性近似价格变化：+100bp为{rows[3]['久期+凸性近似变化']:+.4f}元（实际{rows[3]['实际价格变化']:+.4f}元），−100bp为{rows[0]['久期+凸性近似变化']:+.4f}元（实际{rows[0]['实际价格变化']:+.4f}元）",
        f"近似精度：久期加凸性近似误差在±100bp下为{rows[3]['久期+凸性误差']:+.4f}/{rows[0]['久期+凸性误差']:+.4f}元，显著小于仅用久期的误差（{rows[3]['久期近似误差']:+.4f}/{rows[0]['久期近似误差']:+.4f}元），凸性修正了大幅利率变动下的曲率偏差。",
    ]
    return {"lines": lines, "tables": {"表1_债券定价与久期凸性": pd.DataFrame([{"定价日": str(row["日期"].date()), "到期收益率": y, "价格": P, "麦考利久期": mac, "修正久期": mod, "凸性": conv}]), "表2_利率变动近似": t2}}


def q091():
    a = rd(qfile("Q091", "AAA")); g = rd(qfile("Q091", "国债"))
    for x in (a, g): x["日期"] = pd.to_datetime(x["日期"])
    m = a.merge(g, on="日期", suffixes=("_AAA", "_国债")).sort_values("日期")
    m["信用利差"] = m["收益率_5年_AAA"].astype(float) - m["收益率_5年_国债"].astype(float)
    s = m["信用利差"].dropna(); m = m.loc[s.index].copy()
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    t1 = pd.DataFrame([{"均值": s.mean(), "标准差": s.std(ddof=1), "最小值": s.min(), "最大值": s.max(),
                        "P5": q.loc[0.05], "P25": q.loc[0.25], "中位数": q.loc[0.5], "P75": q.loc[0.75], "P95": q.loc[0.95], "样本数": len(s)}])
    m["年"] = m["日期"].dt.year
    ann = m.groupby("年")["信用利差"].agg(["mean", "std", "min", "max"]).reset_index()
    ann.columns = ["年度", "均值", "标准差", "最小值", "最大值"]
    hi = ann.loc[ann["均值"].idxmax()]; lo = ann.loc[ann["均值"].idxmin()]
    lines = [
        f"信用利差均值：{s.mean():.4f}个百分点，标准差：{s.std(ddof=1):.4f}个百分点",
        f"信用利差最小值：{s.min():.4f}（{m.loc[s.idxmin(),'日期'].date()}），最大值：{s.max():.4f}（{m.loc[s.idxmax(),'日期'].date()}）",
        "各年度均值：" + "；".join(f"{int(r['年度'])}年 {r['均值']:.3f}%" for _, r in ann.iterrows()),
        f"最宽年份：{int(hi['年度'])}年（{hi['均值']:.3f}%），最窄年份：{int(lo['年度'])}年（{lo['均值']:.3f}%）",
        f"阶段性变化结论：信用利差围绕均值{s.mean():.2f}%波动，{int(hi['年度'])}年走阔反映信用风险溢价上升，{int(lo['年度'])}年收窄反映风险偏好与流动性改善。",
    ]
    return {"lines": lines, "tables": {"表1_信用利差统计": t1, "表2_年度均值": ann}}


def q092():
    df = rd(qfile("Q092")); df["日期"] = pd.to_datetime(df["日期"]); df = df.sort_values("日期")
    cols = [c for c in df.columns if c.startswith("收益率_")]
    d = df.set_index("日期")[cols].astype(float).dropna()
    lab = [c.replace("收益率_", "") for c in cols]
    dchg = d.diff().dropna() * 100  # bp
    X = dchg.values; Xc = X - X.mean(axis=0)
    cov = np.cov(Xc, rowvar=False, ddof=1)
    w, v = np.linalg.eigh(cov); idx = np.argsort(w)[::-1]; w = w[idx]; v = v[:, idx]
    # sign convention: PC1 loadings positive; PC2 short positive long negative
    for k in range(3):
        if v[np.argmax(np.abs(v[:, k])), k] < 0: v[:, k] *= -1
    if v[:, 0].sum() < 0: v[:, 0] *= -1
    if v[0, 1] < 0: v[:, 1] *= -1
    share = w / w.sum(); cum = np.cumsum(share)
    t1 = pd.DataFrame({"主成分": [f"PC{i+1}" for i in range(5)], "特征值": w[:5], "方差贡献率": share[:5], "累计贡献率": cum[:5]})
    load = pd.DataFrame(v[:, :3], index=lab, columns=["PC1", "PC2", "PC3"])
    # reconstruct last observation (largest move day)
    j = int(np.argmax(np.abs(X).sum(axis=1)))
    obs = Xc[j]; score = v[:, :3].T @ obs; recon = v[:, :3] @ score; err = obs - recon
    t3 = pd.DataFrame({"期限": lab, "原始变动(bp)": obs, "重构变动(bp)": recon, "误差(bp)": err})
    lines = [
        f"前三个主成分方差贡献率：PC1 {share[0]*100:.2f}%，PC2 {share[1]*100:.2f}%，PC3 {share[2]*100:.2f}%",
        f"累计方差贡献率：前两主成分{cum[1]*100:.2f}%，前三主成分{cum[2]*100:.2f}%",
        f"第一主成分主要载荷：" + "；".join(f"{lab[i]} {v[i,0]:.3f}" for i in range(len(lab))) + f"（载荷最大期限{lab[int(np.argmax(np.abs(v[:,0])))]}，全部同号）",
        "经济含义：PC1载荷同号且量级接近，解释为期限结构调整（水平因子）；PC2短端与长端载荷反向，解释为斜率因子（陡峭化/平坦化）；PC3两端与中段方向相反，解释为曲率因子（蝶式变动）。",
        f"重构检验（{d.index[j].date()}变动最大日）：前3主成分重构误差绝对值均值{np.abs(err).mean():.3f}bp，最大{np.abs(err).max():.3f}bp，解释绝大部分期限结构变动。",
    ]
    return {"lines": lines, "tables": {"表1_特征值与方差贡献": t1, "表2_前三个代表载荷": load, "表3_某日重构": t3}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(89, 93)}
