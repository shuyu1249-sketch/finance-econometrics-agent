# -*- coding: utf-8 -*-
# Q048 行业指数相关性与板块联动
# 数据: 2015-01-05 至 2026-11-30 日频, 申万六个一级行业指数
# 方法: Pearson相关系数; 日简单收益率; 行业平均相关系数
import pandas as pd
import numpy as np
from itertools import combinations

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q048_行业指数相关性与板块联动\Q048_申万六个行业指数日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q048\答案.txt"

df = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
df["收盘价"] = pd.to_numeric(df["收盘价"])
wide = df.pivot_table(index="日期", columns="行业名称", values="收盘价", aggfunc="last").sort_index()
rets = wide.pct_change()

corr = rets.corr()
names = list(corr.columns)
pairs = list(combinations(names, 2))
pc = {(a, b): corr.loc[a, b] for a, b in pairs}

lines = []
lines.append("Q048 行业指数相关性与板块联动（申万六个一级行业，2015-01-05至2026-11-30，日频）")
lines.append("口径：日简单收益率；Pearson相关系数；成对完整观测")
lines.append(f"六个行业：{', '.join(names)}")
lines.append(f"各行业日收益观测数：" + "，".join(f"{n}={rets[n].notna().sum()}" for n in names))
lines.append("十五对Pearson相关系数：")
for (a, b), v in pc.items():
    lines.append(f"  {a}-{b}：{v:.4f}")
hi = max(pc, key=pc.get)
lo = min(pc, key=pc.get)
avg_all = float(np.mean(list(pc.values())))
lines.append(f"相关性最高的行业对：{hi[0]}与{hi[1]}，相关系数{pc[hi]:.4f}")
lines.append(f"相关性最低的行业对：{lo[0]}与{lo[1]}，相关系数{pc[lo]:.4f}")
lines.append(f"十五对相关系数的平均值：{avg_all:.4f}")
lines.append("各行业平均相关系数（与其它5个行业相关系数的均值）：")
for n in names:
    others = [m for m in names if m != n]
    lines.append(f"  {n}：{corr.loc[n, others].mean():.4f}")
avg_by_ind = {n: corr.loc[n, [m for m in names if m != n]].mean() for n in names}
hi_ind = max(avg_by_ind, key=avg_by_ind.get)
lo_ind = min(avg_by_ind, key=avg_by_ind.get)
lines.append(f"平均相关系数最高的行业：{hi_ind}（{avg_by_ind[hi_ind]:.4f}）；最低的行业：{lo_ind}（{avg_by_ind[lo_ind]:.4f}）")
lines.append(f"结论：六个申万一级行业日收益率两两相关系数全部为正（{pc[lo]:.4f}~{pc[hi]:.4f}），十五对平均{avg_all:.4f}，各行业平均相关系数均在{min(avg_by_ind.values()):.4f}以上，板块联动性强；{hi_ind}与其它行业联动最强，{lo_ind}相对最独立，行业间同涨同跌特征明显，跨行业股票分散化效果有限")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
