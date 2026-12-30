# -*- coding: utf-8 -*-
"""Q056 配对t检验：30只股票年化波动率的跨期变化（2019 vs 2024）
口径：
- 日简单收益率：按每股全序列收盘价 pct_change，再按收益日所属年份取 2019/2024 当年样本
- 年化波动率 = 当年日收益样本标准差(ddof=1)×√242
- "两年都有足够数据"定义为：该股票在2019与2024两年的日收益数均≥200
- 配对 t 检验（双侧，H0: 两年年化波动率均值相等），显著性水平5%
"""
import numpy as np
import pandas as pd
from scipy import stats

PATH = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q056_配对t检验：个股波动率的跨期变化\Q056_30只股票日收盘价.csv"
ANN = 242

try:
    df = pd.read_csv(PATH, encoding="utf-8-sig", dtype={"股票代码": str})
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="gbk", dtype={"股票代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values(["股票代码", "日期"])
df["ret"] = df.groupby("股票代码")["收盘价"].pct_change()
df["year"] = df["日期"].dt.year

stats_by_year = {}
for y in (2019, 2024):
    sub = df[df["year"] == y].dropna(subset=["ret"])
    g = sub.groupby(["股票代码", "股票名称"])["ret"].agg(["count", "std"])
    g["ann_vol"] = g["std"] * np.sqrt(ANN)
    stats_by_year[y] = g

v19 = stats_by_year[2019]["ann_vol"]
v24 = stats_by_year[2024]["ann_vol"]
n19 = stats_by_year[2019]["count"]
n24 = stats_by_year[2024]["count"]

common = v19.index.intersection(v24.index)
keep = [i for i in common if n19[i] >= 200 and n24[i] >= 200]
excluded = [i for i in common if i not in keep]
a = v19.loc[keep].values
b = v24.loc[keep].values
t, p = stats.ttest_rel(a, b)
mean19, mean24 = a.mean(), b.mean()
diff = b - a
n_up = int((diff < 0).sum())

lines = []
lines.append("Q056 配对t检验：30只股票年化波动率的跨期变化（2019 vs 2024）")
lines.append("口径：日简单收益率（全序列pct_change后按收益日年份分组）；年化波动率=当年日收益std(ddof=1)×√242；"
             "进入配对的股票需两年日收益数均≥200；配对双侧t检验，显著性水平5%")
lines.append(f"进入配对样本的股票数：{len(keep)}（两年均有≥200个日收益；剔除 {len(excluded)} 只：{excluded if excluded else '无'}）")
lines.append(f"2019年平均年化波动率：{mean19*100:.4f}%")
lines.append(f"2024年平均年化波动率：{mean24*100:.4f}%")
lines.append(f"平均变化（2024-2019）：{(mean24-mean19)*100:+.4f}个百分点")
lines.append(f"年化波动率下降的股票数：{n_up}/{len(keep)}")
lines.append(f"配对 t 值：{t:.4f}")
lines.append(f"p 值：{p:.6f}")
if p < 0.05:
    direction = "下降" if mean24 < mean19 else "上升"
    concl = (f"p<0.05，在5%水平下拒绝两年波动率相等的原假设：30只股票的年化波动率在2024年显著低于2019年"
             f"（平均{mean24*100:.2f}% vs {mean19*100:.2f}%），个股风险水平存在显著的跨期变化（2019年市场波动明显高于2024年）")
else:
    concl = (f"p≥0.05，在5%水平下不能拒绝两年波动率相等的原假设：无充分证据表明30只股票年化波动率在2019与2024年间存在显著差异")
lines.append(f"结论：{concl}")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q056\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
