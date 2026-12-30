# -*- coding: utf-8 -*-
# Q046 多资产组合的方差分解与风险贡献
# 数据: 2015-01-05 至 2026-11-30 日频, 四只ETF收盘价
# 方法: 等权组合; 样本协方差; 波动率口径风险贡献; 分散化比率
# 口径: 日简单收益率; 四资产同期完整观测; 年化因子242;
#       RC_i = w_i*(Sigma*w)_i / sigma_p (归一化为百分比); 分散化比率 = sum(w_i*sigma_i)/sigma_p
import pandas as pd
import numpy as np
from itertools import combinations

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q046_多资产组合的方差分解与风险贡献\Q046_四只ETF日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q046\答案.txt"
ANN = 242

df = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
df["收盘价"] = pd.to_numeric(df["收盘价"])
wide = df.pivot_table(index="日期", columns="基金简称", values="收盘价", aggfunc="last").sort_index()
rets = wide.pct_change().dropna()  # 四资产同期完整观测的日简单收益率

names = list(rets.columns)
k = len(names)
w = np.full(k, 1.0 / k)
Sigma = rets.cov().values            # 样本协方差 (ddof=1)
corr = rets.corr()

sigma_p_daily = float(np.sqrt(w @ Sigma @ w))
sigma_p_ann = sigma_p_daily * np.sqrt(ANN)
asset_vol_ann = rets.std(ddof=1) * np.sqrt(ANN)

Sw = Sigma @ w
rc = w * Sw / sigma_p_daily          # 波动率口径风险贡献(绝对, 日频)
rc_pct = rc / rc.sum()               # 归一化百分比

div_ratio = float(np.sum(w * asset_vol_ann.values)) / sigma_p_ann
# 等权每日再平衡组合收益(对照)
port_ret = rets.mean(axis=1)
port_vol_rb = port_ret.std(ddof=1) * np.sqrt(ANN)

lines = []
lines.append("Q046 多资产组合的方差分解与风险贡献（四只ETF等权，2015-01-05至2026-11-30，日频）")
lines.append("口径：日简单收益率，四资产同期完整观测；权重各1/4；样本协方差矩阵(ddof=1)；年化因子242")
lines.append(f"资产：{', '.join(names)}")
lines.append(f"四资产同期完整日收益观测数：{len(rets)}")
lines.append(f"等权组合年化波动率（w\'Σw口径）：{sigma_p_ann*100:.4f}%")
lines.append(f"等权组合年化波动率（每日再平衡收益序列对照）：{port_vol_rb*100:.4f}%")
for i, n in enumerate(names):
    lines.append(f"{n}年化波动率：{asset_vol_ann[n]*100:.4f}%")
lines.append("各资产风险贡献（波动率口径 RC_i = w_i(Σw)_i/σ_p，归一化为占组合波动百分比）：")
for i, n in enumerate(names):
    lines.append(f"  {n}风险贡献：{rc_pct[i]*100:.4f}%（年化贡献{rc[i]*np.sqrt(ANN)*100:.4f}个百分点）")
lines.append(f"风险贡献合计校验：{rc_pct.sum()*100:.4f}%")
lines.append(f"分散化比率（加权平均单资产年化波动/组合年化波动）：{div_ratio:.4f}")
max_i = int(np.argmax(rc_pct))
lines.append(f"最大风险来源：{names[max_i]}，风险贡献占比{rc_pct[max_i]*100:.4f}%")
# 相关矩阵概要
pairs = list(combinations(range(k), 2))
pair_corrs = {f"{names[i]}-{names[j]}": corr.iloc[i, j] for i, j in pairs}
lines.append("资产对相关系数（供分散化解释）：")
for pk, pv in pair_corrs.items():
    lines.append(f"  {pk}：{pv:.4f}")
max_pair = max(pair_corrs, key=pair_corrs.get)
min_pair = min(pair_corrs, key=pair_corrs.get)
lines.append(f"结论：等权组合年化波动率{sigma_p_ann*100:.4f}%，低于加权平均单资产年化波动{np.sum(w*asset_vol_ann.values)*100:.4f}%，分散化比率{div_ratio:.4f}，分散化效应明显，主要得益于{min_pair}相关性较低（{pair_corrs[min_pair]:.4f}）；最大风险来源为{names[max_i]}（贡献{rc_pct[max_i]*100:.4f}%），股票类ETF贡献主要风险，债券与黄金ETF贡献较低")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
