# -*- coding: utf-8 -*-
"""Q053 五只ETF的协方差结构与分散化效果
口径：
- 五只ETF共同交易区间（证券ETF 2016-08-08 上市起）的日简单收益率
- 样本协方差（ddof=1）年化 = 日协方差×242；等权组合年化波动 = sqrt(w'Σ_ann w)，w=1/5
- 两两 Pearson 相关系数基于日收益率（与年化无关）
"""
import numpy as np
import pandas as pd
from itertools import combinations

PATH = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q053_五只ETF的协方差结构与分散化效果\Q053_五只ETF日收盘价.csv"
ANN = 242

try:
    df = pd.read_csv(PATH, encoding="utf-8-sig", dtype={"基金代码": str})
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="gbk", dtype={"基金代码": str})
df["日期"] = pd.to_datetime(df["日期"])
price = df.pivot_table(index="日期", columns="基金简称", values="收盘价").sort_index().dropna()
ret = price.pct_change().dropna()
n = len(ret)
names = list(ret.columns)

cov_d = ret.cov().values                 # 日协方差（样本，ddof=1）
cov_a = cov_d * ANN                      # 年化协方差
corr = ret.corr()                        # 两两相关
w = np.full(len(names), 1 / len(names))
port_var_a = w @ cov_a @ w
port_vol_a = np.sqrt(port_var_a)
single_vols_a = ret.std(ddof=1) * np.sqrt(ANN)
avg_single_vol_a = single_vols_a.mean()

pairs = []
for a, b in combinations(names, 2):
    pairs.append((a, b, corr.loc[a, b]))
pair_arr = sorted(pairs, key=lambda x: x[2])
avg_corr = np.mean([p[2] for p in pairs])

lines = []
lines.append("Q053 五只ETF的协方差结构与分散化效果")
lines.append(f"五只ETF：{ '、'.join(names) }")
lines.append(f"共同交易区间：{price.index.min().date()} 至 {price.index.max().date()}（价格日{price.shape[0]}天，日收益样本 n={n}）")
lines.append("口径：日简单收益率；协方差为样本协方差(ddof=1)，年化=日协方差×242；相关系数为日收益率 Pearson 相关")
lines.append("数据说明：中证500ETF 序列含一处数据异常（2022-08-29 单日 -12.74%，超过股票型ETF ±10% 涨跌幅限制），按交付包原始数据如实计算，该异常轻微推高中证500ETF 波动及与股票类ETF的协方差，不改变分散化结论")
lines.append("[等权组合年化波动率]")
lines.append(f"等权组合年化波动率：{port_vol_a*100:.4f}%")
lines.append(f"五只ETF各自年化波动率（%）：{ '；'.join(f'{k} {v*100:.4f}' for k, v in single_vols_a.items()) }")
lines.append(f"平均单只ETF年化波动率：{avg_single_vol_a*100:.4f}%")
lines.append("[两两相关系数]")
for a, b, c in pairs:
    lines.append(f"{a} 与 {b}：{c:.4f}")
lines.append(f"两两相关系数平均值：{avg_corr:.4f}")
lo, hi = pair_arr[0], pair_arr[-1]
lines.append(f"相关性最高的ETF对：{hi[0]} 与 {hi[1]}，相关系数 {hi[2]:.4f}")
lines.append(f"相关性最低的ETF对：{lo[0]} 与 {lo[1]}，相关系数 {lo[2]:.4f}")
lines.append("[分散化效果结论]")
ratio = port_vol_a / avg_single_vol_a
lines.append(f"等权组合年化波动（{port_vol_a*100:.4f}%）仅为平均单只ETF年化波动（{avg_single_vol_a*100:.4f}%）的{ratio:.4f}，下降{(1-ratio)*100:.2f}%")
lines.append(f"结论：五只ETF平均两两相关仅{avg_corr:.4f}：股票类ETF之间相关较高（0.70-0.82，最高为中证500ETF与沪深300ETF {hi[2]:.4f}），而国债ETF与股票类ETF呈负相关（最低为国债ETF与沪深300ETF {lo[2]:.4f}）、黄金ETF与股票类接近0，跨资产类别组合分散化效果显著，等权组合风险明显低于成份ETF的平均风险")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q053\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
