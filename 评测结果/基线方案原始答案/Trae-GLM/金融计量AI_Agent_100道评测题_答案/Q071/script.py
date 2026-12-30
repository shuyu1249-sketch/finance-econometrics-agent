# -*- coding: utf-8 -*-
"""Q071 AR(1)模型的多步预测与预测区间（上证综指月度收益率）"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q071_AR(1)模型的多步预测与预测区间\Q071_上证综指月度收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["月份"] = pd.PeriodIndex(df["月份"], freq="M")
df = df.sort_values("月份").reset_index(drop=True)

P = df["收盘价"].astype(float)
r = (P / P.shift(1) - 1.0).dropna()          # 月度简单收益率（小数），142 个观测
r.index = df["月份"].values[1:]

# ---- AR(1)：r_t = c + φ r_{t-1} + ε_t，OLS ----
y = r.values[1:]
x = sm.add_constant(r.values[:-1])
ols = sm.OLS(y, x).fit()
c, phi = ols.params
se_phi = ols.bse[1]
t_phi = ols.tvalues[1]
p_phi = ols.pvalues[1]
n = int(ols.nobs)
sigma_e = np.sqrt(ols.ssr / (n - 2))          # 残差标准差（df 修正）

r_T = float(r.values[-1])                      # 末期（2026-11）收益率
last_month = str(r.index[-1])

# ---- 多步预测（均值方程迭代）----
def forecast(h):
    f = r_T
    for _ in range(h):
        f = c + phi * f
    return f

def sigma_h(h):
    # σ_h^2 = σ_ε^2 * (1 + φ^2 + ... + φ^{2(h-1)})
    s = 0.0
    for i in range(h):
        s += phi ** (2 * i)
    return sigma_e * np.sqrt(s)

rows = []
for h in [1, 3, 6, 12]:
    f = forecast(h)
    s = sigma_h(h)
    lo, hi = f - 1.96 * s, f + 1.96 * s
    rows.append((h, f * 100, lo * 100, hi * 100, s * 100))

long_run_mean = c / (1 - phi)

lines = []
lines.append("模型：r_t = c + φ·r_(t-1) + ε_t，r 为上证综指月度简单收益率（小数），OLS 估计，样本 2015-02 至 2026-11（142 个收益率观测）")
lines.append("样本末期：%s，末期收益率：%.4f%%" % (last_month, r_T * 100))
lines.append("AR(1) 常数项 c：%.6f（t=%.3f）" % (c, ols.tvalues[0]))
lines.append("AR(1) 系数 φ：%.6f（标准误=%.6f，t=%.3f，p=%.4f）" % (phi, se_phi, t_phi, p_phi))
lines.append("残差标准差 σ_ε：%.6f（即 %.4f%%）" % (sigma_e, sigma_e * 100))
for h, f, lo, hi, s in rows:
    lines.append("未来 %2d 个月点预测：%.4f%%" % (h, f))
    lines.append("未来 %2d 个月95%%预测区间：[%.4f%%, %.4f%%]（±1.96σ_h，σ_h=%.4f%%）" % (h, lo, hi, s))
lines.append("预测均值回复水平 c/(1-φ)：%.4f%%（12 个月预测向该水平收敛）" % (long_run_mean * 100))
half1 = 1.96 * sigma_h(1) * 100
half12 = 1.96 * sigma_h(12) * 100
lines.append("区间随步长张开解释：AR(1) 的 h 步预测误差方差为 σ_ε^2×(1+φ^2+…+φ^(2(h-1)))，误差项随步长累加使方差随 h 单调增大（|φ|<1 时级数和递增趋于 1/(1-φ^2)），故预测区间随步长 1→3→6→12 个月逐渐加宽（半宽由 %.4f%% 增至 %.4f%%）；本例 |φ|=0.093 很小，φ^2 及更高阶贡献微弱，区间仅略有张开，若 φ 越大张开越明显。" % (half1, half12))

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q071\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
