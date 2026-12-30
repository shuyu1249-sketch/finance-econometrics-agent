# -*- coding: utf-8 -*-
# Q043 创业板指收益率的尾部风险特征
# 数据: 2015-01-05 至 2026-11-30 日频收盘价
# 方法: 对数收益率; 经验分位数; 正态理论分位数; 尾部概率比较
import pandas as pd
import numpy as np
from scipy import stats

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q043_创业板指收益率的尾部风险特征\Q043_创业板指日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q043\答案.txt"

df = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
df["收盘价"] = pd.to_numeric(df["收盘价"])
df = df.sort_values("日期")
r = np.log(df["收盘价"] / df["收盘价"].shift(1)).dropna()

mu = r.mean()
sd = r.std(ddof=1)  # 样本标准差
n = len(r)

lines = []
lines.append("Q043 创业板指收益率的尾部风险特征（2015-01-05至2026-11-30，日频）")
lines.append("口径：日对数收益率 r_t = ln(P_t/P_{t-1})；经验分位数取线性插值（numpy默认）；正态理论分位数 = norm.ppf(p, 样本均值, 样本标准差ddof=1)")
lines.append(f"日对数收益率观测数：{n}")
lines.append(f"日对数收益率均值：{mu*100:.4f}%；样本标准差：{sd*100:.4f}%")

R = {}
for p in (0.05, 0.01):
    q_emp = np.quantile(r, p)  # 线性插值
    q_norm = stats.norm.ppf(p, loc=mu, scale=sd)
    diff = q_emp - q_norm  # 经验 - 理论（负值表示经验分位数更极端）
    p_norm = stats.norm.cdf(q_emp, loc=mu, scale=sd)  # 正态下 r<=经验分位数的理论概率
    mult = p / p_norm  # 实际尾部概率 / 正态理论尾部概率
    R[p] = (q_emp, q_norm, diff, p_norm, mult)
    tag = f"{int(p*100)}%"
    lines.append(f"{tag}经验分位数：{q_emp*100:.4f}%")
    lines.append(f"{tag}正态理论分位数：{q_norm*100:.4f}%")
    lines.append(f"{tag}经验与理论分位数差异（经验-理论）：{diff*100:.4f}个百分点，经验分位数{('更极端（更低）' if diff<0 else '更高')}")
    lines.append(f"{tag}尾部概率：正态假设下 P(r<=经验分位数) = {p_norm*100:.4f}%，而实际发生频率为{p*100:.0f}%")
    lines.append(f"{tag}尾部概率倍数（实际/正态理论）：{mult:.4f}倍，即该极端损失实际发生频率是正态假设估计的{mult:.2f}倍")

q5_emp, q5_norm, _, _, _ = R[0.05]
q1_emp, q1_norm, _, _, mult1 = R[0.01]
lines.append(f"结论：创业板指日收益率在1%极端分位上，经验分位数{q1_emp*100:.4f}%远比正态理论分位数{q1_norm*100:.4f}%极端，极端损失实际发生频率为正态假设估计的{mult1:.2f}倍，正态假设显著低估尾部风险；在5%分位上，经验分位数{q5_emp*100:.4f}%略高于正态理论分位数{q5_norm*100:.4f}%，正态假设在该分位略偏保守；分位越极端正态低估越严重，正态分布不适合刻画创业板指日收益率的极端尾部风险")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
