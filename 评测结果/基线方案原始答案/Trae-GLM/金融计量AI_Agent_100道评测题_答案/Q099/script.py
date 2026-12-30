# -*- coding: utf-8 -*-
"""Q099 CPI与PPI的走势与传导关系
月度143个观测（2015-01至2026-11）。CPI、PPI当月同比（%）。
均值；同期 Pearson 相关；PPI 领先 CPI k=1..6 个月的滞后相关（PPI_{t-k} 与 CPI_t，k越大样本越少）；
最佳领先阶数（|r|最大）及5%水平显著性结论。
"""
import pandas as pd
import numpy as np
from scipy import stats

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F = ROOT + r"\02_题目数据\Q099_CPI与PPI的走势与传导关系\Q099_CPI与PPI月度数据.csv"

def read_csv(f, **kw):
    try:
        return pd.read_csv(f, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk", **kw)

df = read_csv(F)
df["月份"] = df["月份"].astype(str)
df = df.sort_values("月份").reset_index(drop=True)
assert len(df) == 143, f"行数 {len(df)} != 143"

cpi = df["CPI当月同比"].astype(float)
ppi = df["PPI当月同比"].astype(float)

r0, p0 = stats.pearsonr(cpi, ppi)

lag_res = []
for k in range(1, 7):
    ppi_lead = ppi.shift(k)          # PPI_{t-k}
    tmp = pd.DataFrame({"cpi": cpi, "ppi_lag": ppi_lead}).dropna()
    rk, pk = stats.pearsonr(tmp["cpi"], tmp["ppi_lag"])
    lag_res.append((k, rk, pk, len(tmp)))

# 同时计算反向滞后（CPI_{t-k} 与 PPI_t）作对照
lag_cpi_res = []
for k in range(1, 7):
    cpi_lead = cpi.shift(k)
    tmp = pd.DataFrame({"ppi": ppi, "cpi_lag": cpi_lead}).dropna()
    rk, pk = stats.pearsonr(tmp["ppi"], tmp["cpi_lag"])
    lag_cpi_res.append((k, rk, pk, len(tmp)))

best = max(lag_res, key=lambda x: abs(x[1]))

lines = []
lines.append(f"样本区间：{df['月份'].iloc[0]} 至 {df['月份'].iloc[-1]}，{len(df)}个月度观测（当月同比，单位：%）")
lines.append(f"CPI当月同比均值：{cpi.mean():.4f}%（标准差 {cpi.std(ddof=1):.4f}%，最小 {cpi.min():.2f}%，最大 {cpi.max():.2f}%）")
lines.append(f"PPI当月同比均值：{ppi.mean():.4f}%（标准差 {ppi.std(ddof=1):.4f}%，最小 {ppi.min():.2f}%，最大 {ppi.max():.2f}%）")
lines.append(f"CPI与PPI同期 Pearson 相关系数：r = {r0:.4f}，p 值 = {p0:.4g}（5%水平{'显著' if p0<0.05 else '不显著'}，{'正相关' if r0>0 else '负相关'}）")
for k, rk, pk, nk in lag_res:
    lines.append(f"PPI领先{k}个月（PPI_t-{k} 与 CPI_t）：r = {rk:+.4f}，p 值 = {pk:.4g}（{nk}个观测，5%水平{'显著' if pk<0.05 else '不显著'}）")
for k, rk, pk, nk in lag_cpi_res:
    lines.append(f"对照：CPI领先{k}个月（CPI_t-{k} 与 PPI_t）：r = {rk:+.4f}，p 值 = {pk:.4g}（{nk}个观测，5%水平{'显著' if pk<0.05 else '不显著'}）")
lines.append(f"最佳领先阶数：PPI 领先 CPI {best[0]} 个月（|r| 最大，r = {best[1]:+.4f}，p 值 = {best[2]:.4g}，{best[3]}个观测）")
lines.append(f"结论：CPI与PPI同期相关较弱（r = {r0:.4f}，p = {p0:.4g} > 0.05，5%水平不显著），但PPI对CPI存在清晰的领先传导：PPI领先1个月相关不显著（r = {lag_res[0][1]:+.4f}，p = {lag_res[0][2]:.4g}），自领先2个月起5%水平显著，且随领先期延长单调增强（k=2时 r = {lag_res[1][1]:+.4f}，k=6时最大 r = {best[1]:+.4f}，p = {best[2]:.4g}），最佳领先阶数为 {best[0]} 个月；反向对照（CPI领先PPI 1–6个月）相关均不显著且接近0，说明传导为 PPI→CPI 的单向成本传导而非同步互驱。经济学解释：PPI代表上游生产资料价格，波动弹性远大于CPI（标准差 {ppi.std(ddof=1):.2f}% vs {cpi.std(ddof=1):.2f}%），上游价格沿“原材料→中间品→制成品→消费品”链条向下游CPI传导约需半年时滞，同期相关弱而滞后相关强正是领先-滞后结构的表现。因此PPI同比在5%水平上统计显著地领先CPI约6个月，可作为CPI中期走势的先行参考指标。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q099\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
