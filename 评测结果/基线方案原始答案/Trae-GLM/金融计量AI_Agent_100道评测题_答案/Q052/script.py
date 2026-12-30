# -*- coding: utf-8 -*-
"""Q052 两资产组合的可行集与有效前沿（招商银行 + 宁德时代）
口径：
- 两只股票共同交易日（自宁德时代上市日 2018-06-11 起）的日简单收益率
- 年化口径（算术）：年化收益 = 日均收益×242；年化协方差 = 日协方差×242；年化波动 = 日std×√242
- 权重网格：宁德时代权重 w 从 0 到 1 步长 0.01（招商银行权重 1-w）
- 最小方差权重解析解：w* = (σ2²−σ12)/(σ1²+σ2²−2σ12)，并与网格解对照
"""
import numpy as np
import pandas as pd

PATH = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q052_两资产组合的可行集与有效前沿\Q052_招商银行与宁德时代日收盘价.csv"
ANN = 242

try:
    df = pd.read_csv(PATH, encoding="utf-8-sig", dtype={"股票代码": str})
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="gbk", dtype={"股票代码": str})
df["日期"] = pd.to_datetime(df["日期"])
price = df.pivot_table(index="日期", columns="股票名称", values="收盘价").sort_index().dropna()
price = price[["招商银行", "宁德时代"]]
ret = price.pct_change().dropna()
n = len(ret)

mu_d = ret.mean().values                    # 日均收益 [招行, 宁德]
cov_d = ret.cov().values                    # 日协方差
mu_a = mu_d * ANN                           # 年化收益
cov_a = cov_d * ANN                         # 年化协方差
sd_a = np.sqrt(np.diag(cov_a))              # 年化波动
rho = ret.corr().iloc[0, 1]                 # 相关系数

# 网格搜索
ws = np.arange(0, 1.0001, 0.01)
grid = []
for w in ws:                                # w = 宁德时代权重
    wvec = np.array([1 - w, w])
    pr = wvec @ mu_a
    pv = np.sqrt(wvec @ cov_a @ wvec)
    grid.append((w, pr, pv))
grid = np.array(grid)
i_min = grid[:, 2].argmin()
w_grid = grid[i_min, 0]
mv_grid_ret, mv_grid_vol = grid[i_min, 1], grid[i_min, 2]

# 解析解（w = 宁德时代权重）
s1, s2 = cov_a[0, 0], cov_a[1, 1]
s12 = cov_a[0, 1]
w_star = (s1 - s12) / (s1 + s2 - 2 * s12)
wvec = np.array([1 - w_star, w_star])
mv_star_ret = wvec @ mu_a
mv_star_vol = np.sqrt(wvec @ cov_a @ wvec)

# 端点
ret_cmb, ret_catl = mu_a[0], mu_a[1]
vol_cmb, vol_catl = sd_a[0], sd_a[1]

# 效率比较：同等风险下前沿收益 vs 单资产
lines = []
lines.append("Q052 两资产组合的可行集与有效前沿（招商银行+宁德时代）")
lines.append(f"样本区间：{ret.index.min().date()} 至 {ret.index.max().date()}（共同交易日，日收益样本 n={n}）")
lines.append("口径：日简单收益率；年化收益=日均收益×242（算术），年化协方差=日协方差×242；权重 w 均指宁德时代（招商银行为 1-w）")
lines.append(f"招商银行：年化收益 {ret_cmb*100:.4f}%，年化波动 {vol_cmb*100:.4f}%")
lines.append(f"宁德时代：年化收益 {ret_catl*100:.4f}%，年化波动 {vol_catl*100:.4f}%")
lines.append(f"两资产日收益率相关系数：{rho:.4f}")
lines.append("[最小方差组合]")
lines.append(f"解析解最小方差权重（宁德时代）：{w_star:.4f}（招商银行 {1-w_star:.4f}）")
lines.append(f"网格解最小方差权重（宁德时代，0-1步长0.01）：{w_grid:.2f}")
lines.append(f"最小方差组合年化收益（解析解）：{mv_star_ret*100:.4f}%")
lines.append(f"最小方差组合年化波动（解析解）：{mv_star_vol*100:.4f}%")
lines.append(f"最小方差组合年化波动（网格解）：{mv_grid_vol*100:.4f}%")
lines.append("[权重为0与1的端点]")
lines.append(f"w=0（全招商银行）年化收益：{ret_cmb*100:.4f}%，年化波动：{vol_cmb*100:.4f}%")
lines.append(f"w=1（全宁德时代）年化收益：{ret_catl*100:.4f}%，年化波动：{vol_catl*100:.4f}%")
lines.append("[可行集与有效前沿结论]")
lines.append(f"可行集：宁德时代权重从0到1变动，组合年化收益介于{min(ret_cmb, ret_catl)*100:.2f}%（端点）与{max(ret_cmb, ret_catl)*100:.2f}%之间（网格最高年化收益 {grid[:,1].max()*100:.4f}%，出现在w={grid[:,1].argmax()*0.01:.2f}），组合年化波动最低降至{mv_grid_vol*100:.4f}%（w={w_grid:.2f}附近）")
lines.append(f"有效前沿：从最小方差组合（w={w_star:.4f}，年化波动{mv_star_vol*100:.4f}%）出发、随宁德时代权重继续增加至1的高收益分支；因宁德时代年化收益（{ret_catl*100:.2f}%）远高于招商银行（{ret_cmb*100:.2f}%）且两者相关系数仅{rho:.4f}，混合可显著降低波动")
lines.append(f"分散化效果：最小方差组合年化波动 {mv_star_vol*100:.4f}% 低于两只个股（{vol_cmb*100:.2f}%、{vol_catl*100:.2f}%），相关系数低带来明显分散化收益；给定同等波动水平，前沿组合收益高于单一持有招商银行")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q052\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
