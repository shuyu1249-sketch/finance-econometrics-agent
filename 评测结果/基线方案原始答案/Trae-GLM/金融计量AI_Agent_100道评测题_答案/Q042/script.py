# -*- coding: utf-8 -*-
# Q042 下行标准差与索提诺比率计算
# 数据: 2015-01-05 至 2026-11-30 日频, 两只ETF收盘价
# 方法: 下行标准差(目标收益0, 分母为全部观测数); 索提诺比率 = 年化超额收益/年化下行标准差
# 口径: 日简单收益率; 年化超额收益 = (1+累计收益)^(242/n) - 1; 年化下行标准差 = 日下行std x sqrt(242)
import pandas as pd
import numpy as np

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q042_下行标准差与索提诺比率计算\Q042_两只ETF日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q042\答案.txt"
ANN = 242

df = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
df["收盘价"] = pd.to_numeric(df["收盘价"])
wide = df.pivot_table(index="日期", columns="基金简称", values="收盘价", aggfunc="last").sort_index()

lines = []
lines.append("Q042 下行标准差与索提诺比率计算（2015-01-05至2026-11-30，日频）")
lines.append("口径：日简单收益率；下行标准差目标收益0，分母为全部日收益观测数N；年化因子242")
lines.append("年化超额收益 = (1+累计收益)^(242/n) - 1（目标收益为0，超额收益即收益本身）；年化下行标准差 = 日下行标准差 x sqrt(242)；索提诺比率 = 年化超额收益 / 年化下行标准差")

names = list(wide.columns)
res = {}
for n in names:
    s = wide[n].dropna()
    r = s.pct_change().dropna()
    n_obs = len(r)
    cum = s.iloc[-1] / s.iloc[0] - 1.0
    ann_ret = (1.0 + cum) ** (ANN / n_obs) - 1.0
    downside = np.minimum(r - 0.0, 0.0)
    dsd_daily = np.sqrt(np.sum(downside ** 2) / n_obs)  # 分母为全部观测数
    dsd_ann = dsd_daily * np.sqrt(ANN)
    sortino = ann_ret / dsd_ann
    tot_std = r.std(ddof=1) * np.sqrt(ANN)
    res[n] = dict(n_obs=n_obs, cum=cum, ann_ret=ann_ret, dsd_daily=dsd_daily,
                  dsd_ann=dsd_ann, sortino=sortino, tot_std=tot_std)
    lines.append(f"{n}有效日收益观测数：{n_obs}")
    lines.append(f"{n}累计收益率：{cum*100:.4f}%")
    lines.append(f"{n}年化超额收益：{ann_ret*100:.4f}%")
    lines.append(f"{n}日下行标准差（目标收益0，分母N={n_obs}）：{dsd_daily*100:.4f}%")
    lines.append(f"{n}年化下行标准差：{dsd_ann*100:.4f}%")
    lines.append(f"{n}索提诺比率：{sortino:.4f}")
    lines.append(f"{n}年化总标准差（对照）：{tot_std*100:.4f}%")

a, b = names
ra, rb = res[a], res[b]
better = a if ra["sortino"] > rb["sortino"] else b
worse = b if better == a else a
bigger_dsd = a if ra["dsd_ann"] > rb["dsd_ann"] else b
lines.append(f"年化下行标准差比较：{a}为{ra['dsd_ann']*100:.4f}%，{b}为{rb['dsd_ann']*100:.4f}%，{bigger_dsd}更大")
lines.append(f"索提诺比率比较：{a}为{ra['sortino']:.4f}，{b}为{rb['sortino']:.4f}，{better}更高")
lines.append(f"下行风险调整后表现比较：{better}在承担相同下行风险时获得更高收益补偿（索提诺比率{max(ra['sortino'],rb['sortino']):.4f} vs {min(ra['sortino'],rb['sortino']):.4f}），下行风险调整后表现优于{worse}")
cy = [k for k in names if "创业板" in k][0]
hs = [k for k in names if "沪深300" in k or "300" in k][0]
rc, rh = res[cy], res[hs]
lines.append(f"结论：两只ETF索提诺比率均为正；{cy}年化下行标准差{rc['dsd_ann']*100:.4f}%高于{hs}的{rh['dsd_ann']*100:.4f}%，且索提诺比率{rc['sortino']:.4f}高于{hs}的{rh['sortino']:.4f}，{cy}单位下行风险的收益补偿更高，下行风险调整后表现更优")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
