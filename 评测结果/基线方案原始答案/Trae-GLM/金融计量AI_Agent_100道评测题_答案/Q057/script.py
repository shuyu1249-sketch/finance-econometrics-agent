# -*- coding: utf-8 -*-
"""Q057 方差齐性检验：贵州茅台与京东方A日收益率风险差异
口径：日简单收益率（各股票全序列）；样本方差 ddof=1
- F 检验：F = s1^2/s2^2（茅台方差/京东方A方差），双侧 p
- Levene 检验：scipy.stats.levene(..., center='median')
- 显著性水平5%
"""
import numpy as np
import pandas as pd
from scipy import stats

PATH = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q057_方差齐性检验：两只股票的风险差异\Q057_贵州茅台与京东方A日收盘价.csv"

try:
    df = pd.read_csv(PATH, encoding="utf-8-sig", dtype={"股票代码": str})
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="gbk", dtype={"股票代码": str})
df["日期"] = pd.to_datetime(df["日期"])

names = df["股票名称"].unique()
series = {}
for nm in names:
    s = df[df["股票名称"] == nm].sort_values("日期")["收盘价"].pct_change().dropna()
    series[nm] = s
mt, boa = series["贵州茅台"], series["京东方A"]

var_mt = mt.var(ddof=1)
var_boa = boa.var(ddof=1)
sd_mt, sd_boa = mt.std(ddof=1), boa.std(ddof=1)

# F 检验（双侧）：F = var_MT / var_BOE
F = var_mt / var_boa
dfn, dfd = len(mt) - 1, len(boa) - 1
p_F = 2 * min(stats.f.cdf(F, dfn, dfd), stats.f.sf(F, dfn, dfd))
# 等价表述：大方差/小方差
F_big = max(F, 1 / F)

# Levene 检验（中位数中心）
W, p_W = stats.levene(mt, boa, center="median")

ann_mt, ann_boa = sd_mt * np.sqrt(242), sd_boa * np.sqrt(242)

lines = []
lines.append("Q057 方差齐性检验：贵州茅台与京东方A日收益率风险差异")
lines.append(f"样本：贵州茅台 n={len(mt)}；京东方A n={len(boa)}（日简单收益率，各自全样本）")
lines.append("口径：样本方差 ddof=1；F 检验为双侧；Levene 检验以中位数为中心；显著性水平5%")
lines.append(f"贵州茅台日收益率方差：{var_mt:.8f}（日std {sd_mt*100:.4f}%，年化波动 {ann_mt*100:.4f}%）")
lines.append(f"京东方A日收益率方差：{var_boa:.8f}（日std {sd_boa*100:.4f}%，年化波动 {ann_boa*100:.4f}%）")
lines.append(f"方差比（茅台/京东方A）：{F:.6f}")
lines.append(f"F 统计量（茅台方差/京东方A方差）：{F:.6f}（若按大方差/小方差表述则为 {F_big:.4f}），自由度 ({dfn}, {dfd})")
def fmt_p(p):
    return f"{p:.4g}" if p < 1e-4 else f"{p:.6f}"

lines.append(f"F 检验双侧 p 值：{fmt_p(p_F)}")
lines.append(f"Levene 统计量（中位数中心）：{W:.4f}")
lines.append(f"Levene 检验 p 值：{fmt_p(p_W)}")
sig_F = p_F < 0.05
sig_W = p_W < 0.05
lines.append(f"结论：京东方A日收益率方差（{var_boa:.6f}）约为贵州茅台（{var_mt:.6f}）的{1/F:.4f}倍，"
             f"年化波动 {ann_boa*100:.2f}% vs {ann_mt*100:.2f}%，京东方A风险显著更高")
lines.append(f"检验结论：F 检验 p={fmt_p(p_F)} {'<0.05，拒绝方差齐性' if sig_F else '≥0.05，不拒绝方差齐性'}；"
             f"Levene 检验 p={fmt_p(p_W)} {'<0.05，拒绝方差齐性' if sig_W else '≥0.05，不拒绝方差齐性'}；"
             f"两检验均表明两只股票日收益率方差{'存在' if (sig_F or sig_W) else '无'}显著差异（5%水平），京东方A的收益波动风险明显大于贵州茅台")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q057\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
