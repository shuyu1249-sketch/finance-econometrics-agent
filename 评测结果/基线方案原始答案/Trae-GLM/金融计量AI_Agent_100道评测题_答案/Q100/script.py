# -*- coding: utf-8 -*-
"""Q100 宏观变量与股市收益的向量自回归分析
三变量：M2同比、CPI当月同比（%）、上证综指月度收益率（简单收益率，%）。
ADF 平稳性检验（含常数项、不含趋势项，regression='c'）；
VAR 选阶 AIC/BIC（最大6阶）；伴随矩阵特征根模与稳定性；
Granger 因果检验（5%水平，联合与单向）。
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F_M = ROOT + r"\02_题目数据\Q100_宏观变量与股市收益的向量自回归分析\Q100_宏观月度数据.csv"
F_S = ROOT + r"\02_题目数据\Q100_宏观变量与股市收益的向量自回归分析\Q100_上证综指月度收盘价.csv"

def read_csv(f, **kw):
    try:
        return pd.read_csv(f, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk", **kw)

mac = read_csv(F_M)
stk = read_csv(F_S)
mac["月份"] = mac["月份"].astype(str)
stk["月份"] = stk["月份"].astype(str)
assert len(mac) == 143 and len(stk) == 143

m = pd.merge(mac, stk, on="月份")
m = m.sort_values("月份").reset_index(drop=True)
m["stock_ret"] = m["收盘价"].pct_change() * 100.0
m = m.dropna(subset=["stock_ret"]).reset_index(drop=True)
print("VAR样本：", len(m), "个月度观测（", m["月份"].iloc[0], "→", m["月份"].iloc[-1], "）")

data = m[["M2同比", "CPI当月同比", "stock_ret"]].astype(float)
data.columns = ["M2同比", "CPI同比", "上证综指月收益率"]

# --- ADF（含常数项，不含趋势；滞后阶由AIC自动选择） ---
adf_res = {}
for col in data.columns:
    stat, pval, usedlag, nobs, crit, _ = adfuller(data[col], regression="c", autolag="AIC", result_object=False)
    adf_res[col] = (stat, pval, usedlag, crit["5%"])

# --- VAR 选阶 ---
var = VAR(data)
sel = var.select_order(maxlags=6)
p_aic = sel.aic
p_bic = sel.bic
p_hqic = sel.hqic
print("AIC 阶数:", p_aic, "BIC 阶数:", p_bic, "HQIC:", p_hqic)

def fit_and_report(p):
    """给定阶数 p，返回拟合结果、伴随矩阵最大特征根模、Granger 检验列表"""
    res = var.fit(p)
    k = data.shape[1]
    # 伴随矩阵
    A = np.zeros((k * p, k * p))
    coefs = np.hstack([res.coefs[i] for i in range(p)])  # k x (k*p)
    A[:k, :] = coefs
    if p > 1:
        A[k:, :-k] = np.eye(k * (p - 1))
    eig = np.linalg.eigvals(A)
    max_mod = np.abs(eig).max()
    # Granger：联合检验（每个变量是否由其余两个联合 Granger 引起）+ 单向检验
    gc = []
    for caused in data.columns:
        causing = [c for c in data.columns if c != caused]
        t = res.test_causality(caused, causing, kind="f")
        gc.append((f"{'、'.join(causing)} → {caused}（联合）", t.test_statistic, t.pvalue))
    for causing in data.columns:
        for caused in data.columns:
            if causing == caused:
                continue
            t = res.test_causality(caused, causing, kind="f")
            gc.append((f"{causing} → {caused}", t.test_statistic, t.pvalue))
    return res, max_mod, gc, eig

res_aic, maxmod_aic, gc_aic, eig_aic = fit_and_report(p_aic)
if p_bic != p_aic:
    res_bic, maxmod_bic, gc_bic, eig_bic = fit_and_report(p_bic)
else:
    maxmod_bic, gc_bic = None, None

lines = []
lines.append(f"VAR 样本：{m['月份'].iloc[0]} 至 {m['月份'].iloc[-1]}，月度收益率经一阶差分损失首月后共 {len(data)} 个观测；变量：M2同比（%）、CPI当月同比（%）、上证综指月度简单收益率（%）")
lines.append("ADF 检验形式：含常数项、不含时间趋势（regression='c'），滞后阶数按 AIC 自动选取")
for col, (stat, pval, usedlag, crit5) in adf_res.items():
    lines.append(f"ADF {col}：统计量 = {stat:.4f}，p 值 = {pval:.4f}（AIC选取滞后{usedlag}阶，5%临界值 {crit5:.3f}，5%水平{'拒绝单位根（平稳）' if pval<0.05 else '不能拒绝单位根（非平稳）'}）")
lines.append(f"VAR 选阶（最大6阶）：AIC 选择滞后阶数 p = {p_aic}；BIC 选择滞后阶数 p = {p_bic}（HQIC：{p_hqic}）")
lines.append(f"AIC 选阶模型（p={p_aic}）：伴随矩阵最大特征根模 = {maxmod_aic:.4f}，{'< 1，VAR 满足稳定性条件（所有特征根位于单位圆内）' if maxmod_aic<1 else '≥ 1，不满足稳定性'}")
if p_bic != p_aic:
    lines.append(f"BIC 选阶模型（p={p_bic}）：伴随矩阵最大特征根模 = {maxmod_bic:.4f}，{'< 1，VAR 满足稳定性条件（所有特征根位于单位圆内）' if maxmod_bic<1 else '≥ 1，不满足稳定性'}")
else:
    lines.append(f"BIC 与 AIC 选阶相同（p={p_bic}）")

def gc_lines(gc, tag):
    sig = [(n, s, p) for n, s, p in gc if p < 0.05]
    for n, s, p in gc:
        lines.append(f"Granger({tag}) {n}：F = {s:.4f}，p = {p:.4g}（5%水平{'显著' if p<0.05 else '不显著'}）")
    return sig

sig_aic = gc_lines(gc_aic, f"AIC,p={p_aic}")
if p_bic != p_aic:
    sig_bic = gc_lines(gc_bic, f"BIC,p={p_bic}")
else:
    sig_bic = sig_aic

sig_names = [s[0] for s in sig_aic]
if sig_names:
    lines.append(f"显著的格兰杰因果关系（5%水平，AIC 阶数 p={p_aic} 模型）：{('；'.join(f'{n}（F={s:.2f}，p={p:.4g}）' for n,s,p in sig_aic))}")
else:
    lines.append(f"显著的格兰杰因果关系（5%水平，AIC 阶数 p={p_aic} 模型）：无（所有方向检验均不显著，不能拒绝“无格兰杰因果”）")

sig1 = "; ".join(f"{n}（F={s:.2f}，p={p:.4g}）" for n, s, p in sig_aic)
lines.append(f"综合结论：AIC与BIC共同选择 VAR(1)，伴随矩阵最大特征根模 {maxmod_aic:.4f} < 1，模型稳定。平稳性上，上证综指月收益率平稳（ADF p≈0.0000），而 M2同比（p={adf_res['M2同比'][1]:.4f}）与 CPI同比（p={adf_res['CPI同比'][1]:.4f}）在5%水平不能拒绝单位根，属非平稳序列，水平值VAR的因果推断需谨慎解读（严格框架下应差分或采用协整VAR/VECM）。Granger 检验（5%水平）显著方向为：{sig1}；其余方向（M2同比→CPI同比 p={gc_aic[3][2]:.3g}、M2同比→上证综指月收益率 p={gc_aic[4][2]:.3g}、上证综指月收益率→其余变量等）均不显著。含义：样本期内 M2 与 CPI 均不显著领先上证综指月度收益（宏观变量对股市月度收益无显著线性预测力），反而 CPI 同比的变动显著领先 M2 同比的调整，提示货币政策（M2）对通胀态势存在响应性；股市收益对宏观变量亦无显著反馈。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q100\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
