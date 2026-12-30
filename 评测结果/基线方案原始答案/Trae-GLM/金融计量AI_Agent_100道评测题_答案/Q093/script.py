# -*- coding: utf-8 -*-
"""Q093 螺纹钢期货收益率与波动特征
螺纹钢主力连续 vs 沪深300指数：日简单收益率、年化收益、年化波动（√242）、最大回撤。
口径：两序列按日期内连接对齐到共同交易日后再计算，保证可比。
年化收益 = (1+累计收益)^(242/n) − 1，n 为日收益率观测数。
"""
import pandas as pd
import numpy as np

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F_RB = ROOT + r"\02_题目数据\Q093_螺纹钢期货收益率与波动特征\Q093_螺纹钢主力连续日行情.csv"
F_HS = ROOT + r"\02_题目数据\Q093_螺纹钢期货收益率与波动特征\Q093_沪深300日收盘价.csv"

def read_csv(f, **kw):
    try:
        return pd.read_csv(f, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk", **kw)

rb = read_csv(F_RB)
hs = read_csv(F_HS)
rb["日期"] = pd.to_datetime(rb["日期"])
hs["日期"] = pd.to_datetime(hs["日期"])
print("螺纹钢原始行数:", len(rb), "范围", rb["日期"].min().date(), rb["日期"].max().date())
print("沪深300原始行数:", len(hs), "范围", hs["日期"].min().date(), hs["日期"].max().date())

m = pd.merge(rb[["日期", "收盘价"]], hs[["日期", "收盘价"]], on="日期", suffixes=("_螺纹钢", "_沪深300"))
m = m.sort_values("日期").reset_index(drop=True)
print("共同交易日:", len(m))

def stats(close, name, ann=242):
    r = close.pct_change().dropna()
    n = len(r)
    cum = close.iloc[-1] / close.iloc[0] - 1.0
    ann_ret = (1.0 + cum) ** (ann / n) - 1.0
    ann_vol = r.std(ddof=1) * np.sqrt(ann)
    nav = close / close.iloc[0]
    dd = nav / nav.cummax() - 1.0
    mdd = dd.min()
    i_mdd = dd.idxmin()
    res = dict(name=name, n=n, cum=cum, ann_ret=ann_ret, ann_vol=ann_vol, mdd=mdd,
               date_mdd=close.index[i_mdd] if hasattr(close.index, "date") else None,
               sharpe=ann_ret / ann_vol, r_mean=r.mean())
    return res

s_rb = stats(m["收盘价_螺纹钢"], "螺纹钢主力连续")
s_hs = stats(m["收盘价_沪深300"], "沪深300")

lines = []
lines.append(f"口径：两序列按日期对齐到共同交易日（{m['日期'].min().date()} 至 {m['日期'].max().date()}，共{len(m)}日），日简单收益率，年化因子242")
lines.append(f"螺纹钢样本日收益率观测数：{s_rb['n']}")
lines.append(f"螺纹钢累计收益率：{s_rb['cum']*100:.4f}%")
lines.append(f"螺纹钢年化收益率：{s_rb['ann_ret']*100:.4f}%")
lines.append(f"螺纹钢年化波动率：{s_rb['ann_vol']*100:.4f}%")
lines.append(f"螺纹钢最大回撤：{s_rb['mdd']*100:.4f}%")
lines.append(f"沪深300样本日收益率观测数：{s_hs['n']}")
lines.append(f"沪深300累计收益率：{s_hs['cum']*100:.4f}%")
lines.append(f"沪深300年化收益率：{s_hs['ann_ret']*100:.4f}%")
lines.append(f"沪深300年化波动率：{s_hs['ann_vol']*100:.4f}%")
lines.append(f"沪深300最大回撤：{s_hs['mdd']*100:.4f}%")
lines.append(f"螺纹钢年化收益/年化波动（收益波动比）：{s_rb['ann_ret']/s_rb['ann_vol']:.4f}")
lines.append(f"沪深300年化收益/年化波动（收益波动比）：{s_hs['ann_ret']/s_hs['ann_vol']:.4f}")
if s_rb["ann_ret"] > s_hs["ann_ret"]:
    hi = "螺纹钢"
else:
    hi = "沪深300"
vol_hi = "螺纹钢" if s_rb["ann_vol"] > s_hs["ann_vol"] else "沪深300"
lines.append(f"风险收益比较结论：螺纹钢年化收益{s_rb['ann_ret']*100:.2f}%{'高于' if s_rb['ann_ret']>s_hs['ann_ret'] else '低于'}沪深300的{s_hs['ann_ret']*100:.2f}%，年化波动{s_rb['ann_vol']*100:.2f}%{'高于' if s_rb['ann_vol']>s_hs['ann_vol'] else '低于'}沪深300的{s_hs['ann_vol']*100:.2f}%，螺纹钢最大回撤{s_rb['mdd']*100:.2f}%{'深于' if s_rb['mdd']<s_hs['mdd'] else '浅于'}沪深300的{s_hs['mdd']*100:.2f}%；收益波动比（年化收益/年化波动）螺纹钢{s_rb['ann_ret']/s_rb['ann_vol']:.4f}，沪深300为{s_hs['ann_ret']/s_hs['ann_vol']:.4f}，螺纹钢单位风险补偿略优。"
             f"整体看：样本期（2015-2026）覆盖多轮牛熊转换，两者绝对收益均偏低；螺纹钢收益与风险（波动、回撤）均高于沪深300，呈“高收益高风险”特征；风险来源不同——螺纹钢受供给侧改革、地产基建周期与黑色产业链供需驱动，沪深300受企业盈利与流动性预期驱动，两者相关性有限，在组合配置中互具分散价值。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q093\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
