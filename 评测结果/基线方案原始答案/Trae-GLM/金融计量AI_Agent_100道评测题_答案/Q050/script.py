# -*- coding: utf-8 -*-
# Q050 行业指数与大盘的联动强度测算
# 数据: 2015-01-05 至 2026-11-30 日频, 五个申万行业指数 + 上证综指
# 方法: Pearson相关系数; 日简单收益率; 相对波动率 = 行业标准差/上证综指标准差
import pandas as pd
import numpy as np

DATA1 = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q050_行业指数与大盘的联动强度测算\Q050_五个行业指数日收盘价.csv"
DATA2 = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q050_行业指数与大盘的联动强度测算\Q050_上证综指日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q050\答案.txt"

d1 = pd.read_csv(DATA1, dtype=str, encoding="utf-8-sig")
d1["日期"] = pd.to_datetime(d1["日期"])
d1["收盘价"] = pd.to_numeric(d1["收盘价"])
ind = d1.pivot_table(index="日期", columns="行业名称", values="收盘价", aggfunc="last").sort_index().pct_change()

d2 = pd.read_csv(DATA2, dtype=str, encoding="utf-8-sig")
d2["日期"] = pd.to_datetime(d2["日期"])
d2["收盘价"] = pd.to_numeric(d2["收盘价"])
mkt = d2.sort_values("日期").set_index("日期")["收盘价"].pct_change()
mkt.name = "上证综指"

rets = ind.join(mkt, how="inner").dropna()
names = [c for c in rets.columns if c != "上证综指"]

lines = []
lines.append("Q050 行业指数与大盘的联动强度测算（五行业 vs 上证综指，2015-01-05至2026-11-30，日频）")
lines.append("口径：日简单收益率；行业与上证综指同期对齐样本；Pearson相关系数；相对波动率 = 行业日收益标准差 / 上证综指日收益标准差（ddof=1）")
lines.append(f"对齐日收益观测数：{len(rets)}（{rets.index[0].date()}至{rets.index[-1].date()}）")
mstd = rets["上证综指"].std(ddof=1)
lines.append(f"上证综指日收益标准差：{mstd*100:.4f}%（年化{mstd*np.sqrt(242)*100:.4f}%）")

res = {}
for n in names:
    rho = rets[n].corr(rets["上证综指"])
    v = rets[n].std(ddof=1)
    rel_vol = v / mstd
    res[n] = dict(rho=rho, vol=v, rel=rel_vol, beta=rho * rel_vol)
    lines.append(f"{n}与上证综指Pearson相关系数：{rho:.4f}")
    lines.append(f"{n}日收益标准差：{v*100:.4f}%（年化{v*np.sqrt(242)*100:.4f}%），相对波动率：{rel_vol:.4f}")

order = sorted(names, key=lambda n: res[n]["rho"], reverse=True)
lines.append("联动强度排序（主口径：按与上证综指的Pearson相关系数降序）：" + " > ".join(f"{n}({res[n]['rho']:.4f})" for n in order))
lines.append("联动强度排序（参考口径：相关系数x相对波动率，即对上证综指的beta）：" + " > ".join(f"{n}({res[n]['beta']:.4f})" for n in sorted(names, key=lambda n: res[n]['beta'], reverse=True)))
hi, lo = order[0], order[-1]
beta_order = sorted(names, key=lambda n: res[n]["beta"], reverse=True)
beta_hi, beta_lo = beta_order[0], beta_order[-1]
min_rho = min(res[n]["rho"] for n in names)
lines.append(f"结论：五个行业与上证综指日收益相关性均在{min_rho:.4f}以上，板块与大盘联动紧密；按相关系数口径，{hi}联动最强（{res[hi]['rho']:.4f}）、{lo}联动最弱（{res[lo]['rho']:.4f}）；按相关x相对波动率（beta）口径，{beta_hi}联动强度最大（{res[beta_hi]['beta']:.4f}）、{beta_lo}最小（{res[beta_lo]['beta']:.4f}），两种口径排序不完全一致——{hi}收益方向与大盘最同步，而{beta_hi}因相对波动率最高（{res[beta_hi]['rel']:.4f}）对大盘波动放大最明显；各行业相对波动率均大于1（{min(res[n]['rel'] for n in names):.4f}~{max(res[n]['rel'] for n in names):.4f}），行业波动普遍大于大盘，{lo}在两种口径下联动强度均最低")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
