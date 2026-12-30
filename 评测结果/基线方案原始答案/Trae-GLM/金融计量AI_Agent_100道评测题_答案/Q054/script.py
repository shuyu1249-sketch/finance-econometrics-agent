# -*- coding: utf-8 -*-
"""Q054 单样本t检验：贵州茅台日收益率均值是否为零
口径：日简单收益率；单样本双侧 t 检验，H0: 均值=0；显著性水平5%；自由度 n-1
"""
import numpy as np
import pandas as pd
from scipy import stats

PATH = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q054_单样本t检验：日收益率均值是否为零\Q054_贵州茅台日收盘价.csv"
ANN = 242

try:
    df = pd.read_csv(PATH, encoding="utf-8-sig", dtype={"股票代码": str})
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="gbk", dtype={"股票代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期")
r = df["收盘价"].pct_change().dropna()
n = len(r)
mean = r.mean()
sd = r.std(ddof=1)
t, p = stats.ttest_1samp(r, 0.0)
ann_arith = mean * ANN
ann_geo = (1 + np.prod(1 + r)) ** (ANN / n) - 1

lines = []
lines.append("Q054 单样本t检验：贵州茅台日收益率均值是否为零")
lines.append(f"样本区间：{df['日期'].min().date()} 至 {df['日期'].max().date()}（日收益样本 n={n}，自由度 {n-1}）")
lines.append("口径：日简单收益率；单样本双侧 t 检验，H0: μ=0；显著性水平5%")
lines.append(f"样本均值（日均收益率）：{mean*100:.6f}%（{mean:.8f}）")
lines.append(f"样本标准差（日）：{sd*100:.4f}%")
lines.append(f"t 统计量：{t:.4f}")
lines.append(f"p 值：{p:.4f}")
if p < 0.05:
    sig = "拒绝原假设，日均收益率在5%水平下显著异于零"
else:
    sig = "不能拒绝原假设，日均收益率在5%水平下与零无显著差异"
lines.append(f"统计显著性结论：{sig}")
lines.append(f"经济含义：样本日均收益 {mean*100:.4f}% 对应年化收益约 {ann_arith*100:.4f}%（日均×242，算术）；按复利口径 (1+累计)^(242/n)-1 为 {ann_geo*100:.4f}%")
if p >= 0.05:
    lines.append(f"经济含义说明：虽然样本期茅台累计涨幅可观，但日收益率波动大（日std {sd*100:.3f}%），均值与零的差异相对波动不够显著，体现个股日收益均值通常难以显著异于零的市场规律")
else:
    lines.append(f"经济含义说明：日均收益显著为正，意味着样本期茅台具备显著的正向平均日收益，年化约{ann_arith*100:.2f}%")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q054\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
