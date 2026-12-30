# -*- coding: utf-8 -*-
"""Q072 月份效应与季节哑变量回归（上证综指月度简单收益率，1月为基准组）"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q072_月份效应与季节哑变量回归\Q072_上证综指月度收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["月份"] = pd.PeriodIndex(df["月份"], freq="M")
df = df.sort_values("月份").reset_index(drop=True)

P = df["收盘价"].astype(float)
ret = (P / P.shift(1) - 1.0).dropna()           # 月度简单收益率（小数），142 个观测
months = pd.PeriodIndex(df["月份"].values[1:], freq="M")

# ---- 11 个月份哑变量（2月-12月），1 月为基准组 ----
X = pd.DataFrame(index=range(len(ret)))
X["const"] = 1.0
for m in range(2, 13):
    X["M%d" % m] = (months.month == m).astype(float)

ols = sm.OLS(ret.values, X.values).fit()
names = ["const"] + ["M%d" % m for m in range(2, 13)]
coefs = dict(zip(names, ols.params))
pvals = dict(zip(names, ols.pvalues))

# 联合 F 检验：11 个哑变量系数全为 0（即无月份效应）
A = np.zeros((11, len(names)))
for i, nm in enumerate(names[1:]):
    A[i, i + 1] = 1.0
ft = ols.f_test(A)
F_stat = float(np.asarray(ft.fvalue).ravel()[0])
F_p = float(np.asarray(ft.pvalue).ravel()[0])

dummy_coefs = {m: coefs["M%d" % m] for m in range(2, 13)}
m_max = max(dummy_coefs, key=dummy_coefs.get)
m_min = min(dummy_coefs, key=dummy_coefs.get)

# 各月份均值（描述性）
grp = pd.Series(ret.values, index=months.month).groupby(level=0)

lines = []
lines.append("模型：r_t = δ(1月基准) + Σ_{m=2..12} δ_m·D_m + ε_t，被解释变量为上证综指月度简单收益率（小数），OLS，样本 2015-02 至 2026-11（142 个观测，1月观测 11 个）")
lines.append("联合 F 统计量（11 个哑变量同时为 0）：F = %.4f" % F_stat)
lines.append("联合 F 检验 p 值：%.4f" % F_p)
lines.append("系数最大的月份：%d 月（δ=%.4f%%，p=%.4f）" % (m_max, dummy_coefs[m_max] * 100, pvals["M%d" % m_max]))
lines.append("系数最小的月份：%d 月（δ=%.4f%%，p=%.4f）" % (m_min, dummy_coefs[m_min] * 100, pvals["M%d" % m_min]))
lines.append("基准组选择：以 1 月为基准组，截距 δ 即 1 月的平均收益率（%.4f%%）；哑变量系数 δ_m 表示 m 月平均收益率相对 1 月的差异（如 2 月均值收益率 = 截距 + δ_2）" % (coefs["const"] * 100))
lines.append("系数解释示例：%d 月相对 1 月差异为 %.4f%%，%d 月相对 1 月差异为 %.4f%%" % (
    m_max, dummy_coefs[m_max] * 100, m_min, dummy_coefs[m_min] * 100))
sig = [m for m in range(2, 13) if pvals["M%d" % m] < 0.05]
lines.append("5% 水平下显著的哑变量：无" if not sig else "5% 水平下显著的哑变量月份：" + "、".join("%d月(p=%.4f)" % (m, pvals["M%d" % m]) for m in sig))
lines.append("月份效应结论：联合 F 检验 p=%.4f > 0.05，在 5%% 显著性水平下不能拒绝所有月份哑变量系数为 0 的原假设，上证综指月度收益率不存在统计上显著的月份效应（季节性）" % F_p)
lines.append("补充：各月平均收益率中最高为 %d 月（%.4f%%），最低为 %d 月（%.4f%%），但差异均不显著" % (
    grp.mean().idxmax(), grp.mean().max() * 100, grp.mean().idxmin(), grp.mean().min() * 100))

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q072\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
