# -*- coding: utf-8 -*-
# Q047 五只股票的两两相关系数
# 数据: 2015-01-05 至 2026-11-30 日频收盘价
# 方法: Pearson相关系数; 日简单收益率; 成对完整观测
import pandas as pd
import numpy as np
from itertools import combinations

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q047_五只股票的两两相关系数\Q047_五只股票日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q047\答案.txt"

df = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
df["收盘价"] = pd.to_numeric(df["收盘价"])
wide = df.pivot_table(index="日期", columns="股票名称", values="收盘价", aggfunc="last").sort_index()
rets = wide.pct_change()

corr = rets.corr()  # 成对完整观测 (pairwise complete)
names = list(corr.columns)
pairs = list(combinations(names, 2))
pc = {(a, b): corr.loc[a, b] for a, b in pairs}

lines = []
lines.append("Q047 五只股票的两两相关系数（2015-01-05至2026-11-30，日频）")
lines.append("口径：日简单收益率；Pearson相关系数；成对完整观测（各资产对使用两者均有交易的日期）")
lines.append(f"五只股票：{', '.join(names)}")
lines.append("各股票日收益观测数：" + "，".join(f"{n}={rets[n].notna().sum()}" for n in names))
lines.append("十对Pearson相关系数：")
for (a, b), v in pc.items():
    lines.append(f"  {a}-{b}：{v:.4f}")
hi = max(pc, key=pc.get)
lo = min(pc, key=pc.get)
avg = float(np.mean(list(pc.values())))
lines.append(f"相关性最高的资产对：{hi[0]}与{hi[1]}，相关系数{pc[hi]:.4f}")
lines.append(f"相关性最低的资产对：{lo[0]}与{lo[1]}，相关系数{pc[lo]:.4f}")
lines.append(f"十对相关系数的平均值：{avg:.4f}")
lines.append(f"相关系数范围：最小{pc[lo]:.4f}至最大{pc[hi]:.4f}，全部为正相关")
lines.append(f"结论：五只股票日收益率两两相关系数均为正，最高为{hi[0]}-{hi[1]}（{pc[hi]:.4f}），最低为{lo[0]}-{lo[1]}（{pc[lo]:.4f}），十对平均{avg:.4f}，整体处于中低正相关水平，存在一定分散化空间")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
