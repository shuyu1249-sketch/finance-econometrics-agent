# -*- coding: utf-8 -*-
# Q049 大小盘指数相关性的时变特征
# 数据: 2015-01-05 至 2026-11-30 日频, 沪深300与中证500
# 方法: Pearson相关系数; 逐年相关; 60日滚动相关
import pandas as pd
import numpy as np

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q049_大小盘指数相关性的时变特征\Q049_沪深300与中证500日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q049\答案.txt"

df = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
df["收盘价"] = pd.to_numeric(df["收盘价"])
wide = df.pivot_table(index="日期", columns="指数名称", values="收盘价", aggfunc="last").sort_index()
rets = wide.pct_change().dropna()
a, b = list(rets.columns)  # 沪深300, 中证500

full_corr = rets[a].corr(rets[b])

yearly = rets.groupby(rets.index.year).apply(lambda g: g[a].corr(g[b]))
roll = rets[a].rolling(60).corr(rets[b]).dropna()
roll_min = roll.min()
roll_min_date = roll.idxmin()
roll_max = roll.max()
roll_max_date = roll.idxmax()

lines = []
lines.append("Q049 大小盘指数相关性的时变特征（沪深300 vs 中证500，2015-01-05至2026-11-30，日频）")
lines.append("口径：日简单收益率；Pearson相关系数；逐年相关按日历年分组；60日滚动窗口")
lines.append(f"对齐日收益观测数：{len(rets)}")
lines.append(f"全样本相关系数：{full_corr:.4f}")
lines.append("逐年相关系数：")
for y, v in yearly.items():
    lines.append(f"  {y}年：{v:.4f}（当年观测{int((rets.index.year==y).sum())}个）")
lines.append(f"逐年相关系数范围：最小{yearly.min():.4f}（{yearly.idxmin()}年）至最大{yearly.max():.4f}（{yearly.idxmax()}年）")
lines.append(f"60日滚动相关系数最小值：{roll_min:.4f}（{roll_min_date.date()}）")
lines.append(f"60日滚动相关系数最大值：{roll_max:.4f}（{roll_max_date.date()}）")
lines.append(f"60日滚动相关系数均值：{roll.mean():.4f}；低于0.5的观测占比：{(roll<0.5).mean()*100:.4f}%")
lines.append(f"结论：沪深300与中证500日收益全样本相关系数{full_corr:.4f}，整体高度正相关；但相关性明显时变，逐年相关在{yearly.min():.4f}~{yearly.max():.4f}间波动，60日滚动相关最低降至{roll_min:.4f}（{roll_min_date.date()}）、最高达{roll_max:.4f}（{roll_max_date.date()}）；大小盘联动程度随市场环境（风格分化/趋同）显著变化，基于固定相关系数的组合配置需考虑相关性时变风险")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
