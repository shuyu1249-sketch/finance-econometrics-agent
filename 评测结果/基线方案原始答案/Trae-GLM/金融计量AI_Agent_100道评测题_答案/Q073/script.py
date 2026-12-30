# -*- coding: utf-8 -*-
"""Q073 确定性趋势的估计与去趋势（上证综指日对数价格）"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q073_确定性趋势的估计与去趋势\Q073_上证综指日收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

lnP = np.log(df["收盘价"].astype(float).values)
t = np.arange(1, len(lnP) + 1, dtype=float)
N = len(lnP)

# ---- OLS：lnP = a + b*t ----
X = sm.add_constant(t)
ols = sm.OLS(lnP, X).fit()
a, b = ols.params
se_b = ols.bse[1]
t_b = ols.tvalues[1]
p_b = ols.pvalues[1]

# 年均增长率（242 个交易日）
g_annual = np.exp(b * 242) - 1.0

# ---- 去趋势残差 e_t = lnP - (a + b t)，ADF（含常数，maxlag=12, AIC） ----
resid = ols.resid
adf_c = adfuller(resid, maxlag=12, regression="c", autolag="AIC", result_object=False)
adf_stat, adf_p, used_lag = adf_c[0], adf_c[1], adf_c[2]

# 参考：原始对数价格（含趋势，故用含常数与趋势项的 ADF）与一阶差分（对数收益率）
adf_raw_ct = adfuller(lnP, maxlag=12, regression="ct", autolag="AIC", result_object=False)
adf_raw_c = adfuller(lnP, maxlag=12, regression="c", autolag="AIC", result_object=False)
adf_diff = adfuller(np.diff(lnP), maxlag=12, regression="c", autolag="AIC", result_object=False)

sig_b = p_b < 0.05
stat_resid = adf_p < 0.05

lines = []
lines.append("模型：lnP_t = a + b·t + e_t，OLS，样本 2015-01-05 至 2026-11-30（N=%d 个交易日，收盘价 %s→%s）" % (
    N, df["收盘价"].iloc[0], df["收盘价"].iloc[-1]))
lines.append("截距 a：%.6f" % a)
lines.append("趋势斜率 b：%.8f（即日均对数增量 %.6f%%）" % (b, b * 100))
lines.append("趋势斜率 t 值：%.4f（标准误=%.8f，p=%.6f）" % (t_b, se_b, p_b))
lines.append("趋势显著性结论：b>0 且 t=%.2f，p<0.05，5%% 水平下确定性时间趋势显著，对数价格随时间显著上升" % t_b if sig_b
             else "趋势显著性结论：b 在 5% 水平下不显著（p=%.4f）" % p_b)
lines.append("年均增长率 exp(b×242)-1：%.6f（即 %.4f%%）" % (g_annual, g_annual * 100))
lines.append("去趋势方法：残差 e_t = lnP_t - (a + b·t)，即从对数价格中扣除 OLS 拟合的确定性趋势")
lines.append("去趋势残差 ADF 检验设定：含常数项，maxlag=12，按 AIC 自动选阶（选用 %d 阶）" % used_lag)
lines.append("去趋势残差 ADF 统计量：%.4f" % adf_stat)
lines.append("去趋势残差 ADF p 值：%.4f（5%% 临界值约 -2.86，1%% 临界值约 -3.43）" % adf_p)
if stat_resid:
    lines.append("去趋势平稳性结论：p=%.4f < 0.05，5%% 水平下拒绝存在单位根的原假设，去趋势残差为平稳序列" % adf_p)
else:
    lines.append("去趋势平稳性结论：p=%.4f ≥ 0.05，不能拒绝单位根原假设，去趋势残差仍非平稳" % adf_p)
lines.append("参照：原始对数价格 ADF（含常数与趋势项）统计量 %.4f、p=%.4f；一阶差分（对数收益率）ADF 统计量 %.4f、p=%.6f（平稳）" % (
    adf_raw_ct[0], adf_raw_ct[1], adf_diff[0], adf_diff[1]))
if stat_resid:
    lines.append("趋势与平稳性综合结论：上证综指对数价格存在显著为正的确定性趋势（b=%.8f，t=%.2f，对应年均增长约 %.2f%%）；剔除该趋势后残差在 5%% 水平下平稳（ADF p=%.4f，但仅略低于 0.05，1%% 水平不显著），综合证据偏向把对数价格视为围绕显著上升确定性趋势波动的趋势平稳过程，但平稳性证据不十分强（p 接近临界），也可解释为含漂移的单位根过程。" % (
        b, t_b, g_annual * 100, adf_p))
else:
    lines.append("趋势与平稳性综合结论：趋势显著但去趋势残差非平稳，对数价格更接近差分平稳（单位根）过程。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q073\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
