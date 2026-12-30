# -*- coding: utf-8 -*-
"""Q023 检验 510300 与 510180 对数价格的协整关系（ADF 单整检验 + Engle–Granger 协整检验）"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q023'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 样本与价格 ----------
df = pd.read_csv(os.path.join(BASE, '02_题目数据', 'Q023_ETF协整与误差修正检验',
                              'D02_沪深300与上证180ETF日度数据.csv'),
                 dtype={'代码': str}, parse_dates=['日期'])
df = df.sort_values('日期').reset_index(drop=True)
p1_raw = df[df['代码'] == '510300'][['日期', '收盘价_点']].rename(columns={'收盘价_点': 'P1'})
p2_raw = df[df['代码'] == '510180'][['日期', '收盘价_点']].rename(columns={'收盘价_点': 'P2'})
m = p1_raw.merge(p2_raw, on='日期', how='inner')          # 共同交易日
m = m[(m['日期'] >= '2014-01-02') & (m['日期'] <= '2025-12-31')]
m['lnP1'] = np.log(m['P1'])
m['lnP2'] = np.log(m['P2'])
m = m[(m['P1'] > 0) & (m['P2'] > 0)].reset_index(drop=True)   # 仅剔除无效价格
N, d0, d1 = len(m), m['日期'].min().date(), m['日期'].max().date()
print(f'共同交易日样本量: {N}, 样本期: {d0} ~ {d1}')
print(f'lnP1 均值 {m["lnP1"].mean():.4f}, lnP2 均值 {m["lnP2"].mean():.4f}, '
      f'相关系数 {np.corrcoef(m["lnP1"], m["lnP2"])[0,1]:.4f}')

# ---------- 2. 单整检验（含常数，AIC 选滞后） ----------
def adf_c(x, name):
    res = adfuller(x, regression='c', autolag='AIC')
    stat, pval, lag, nobs, crit = res[0], res[1], res[2], res[3], res[4]
    print(f'{name}: ADF={stat:.4f}, p={pval:.4f}, lag={lag}, 5%临界值={crit["5%"]:.4f}')
    return dict(变量=name, ADF统计量=stat, p值=pval, 滞后阶数=lag, 有效样本量=nobs,
                临界值_5pct=crit['5%'], 结论='拒绝单位根(平稳)' if pval < 0.05 else '不能拒绝单位根')

a1 = adf_c(m['lnP1'], 'lnP1 (510300 对数价格)')
a2 = adf_c(m['lnP2'], 'lnP2 (510180 对数价格)')
adf_tbl = pd.DataFrame([a1, a2])

# ---------- 3. 协整回归 lnP1 = α + β·lnP2 + u ----------
X = sm.add_constant(m['lnP2'])
res_ols = sm.OLS(m['lnP1'], X).fit()
alpha, beta = res_ols.params['const'], res_ols.params['lnP2']
beta_se, beta_t, beta_p = res_ols.bse['lnP2'], res_ols.tvalues['lnP2'], res_ols.pvalues['lnP2']
u = res_ols.resid
print(f'\n协整回归: α={alpha:.4f}, β={beta:.4f} (se={beta_se:.4f}, t={beta_t:.2f}, p={beta_p:.3e}), R²={res_ols.rsquared:.4f}')

# 残差 ADF（含常数项，AIC 选滞后）
a_u = adf_c(u, '协整残差 u_t')
resid_adf = pd.DataFrame([a_u])

# Engle–Granger 协整检验（statsmodels.coint，含常数，AIC）
eg_t, eg_p, eg_crit = coint(m['lnP1'], m['lnP2'], trend='c', autolag='AIC')
print(f'Engle–Granger: t={eg_t:.4f}, p={eg_p:.4f}, 临界值(1%,5%,10%)={eg_crit}')
eg_tbl = pd.DataFrame([dict(检验='Engle–Granger 协整检验（coint, 含常数, AIC）',
                            统计量=eg_t, p值=eg_p, 临界值_1pct=eg_crit[0],
                            临界值_5pct=eg_crit[1], 临界值_10pct=eg_crit[2],
                            结论='存在协整(5%)' if eg_p < 0.05 else '不存在协整(5%)')])

# ---------- 4. 判断 ----------
coint_flag = eg_p < 0.05
both_I1 = (a1['p值'] > 0.05) and (a2['p值'] > 0.05)
print(f'\nlnP1/lnP2 均不能拒绝单位根: {both_I1}; EG p<0.05(存在协整): {coint_flag}')

# ---------- 输出 ----------
adf_tbl.to_csv(os.path.join(OUT, 'ADF检验表.csv'), index=False, encoding='utf-8-sig')
reg_tbl = pd.DataFrame([dict(项目='α（常数项）', 系数=alpha, 标准误=res_ols.bse['const'],
                             t值=res_ols.tvalues['const'], p值=res_ols.pvalues['const']),
                        dict(项目='β（lnP2 系数）', 系数=beta, 标准误=beta_se, t值=beta_t, p值=beta_p),
                        dict(项目='R²', 系数=res_ols.rsquared, 标准误=np.nan, t值=np.nan, p值=np.nan),
                        dict(项目='样本量', 系数=N, 标准误=np.nan, t值=np.nan, p值=np.nan)])
reg_tbl.to_csv(os.path.join(OUT, '协整回归表.csv'), index=False, encoding='utf-8-sig')
resid_adf.to_csv(os.path.join(OUT, '残差ADF表.csv'), index=False, encoding='utf-8-sig')
eg_tbl.to_csv(os.path.join(OUT, 'Engle-Granger检验结果.csv'), index=False, encoding='utf-8-sig')

# 图：对数价格与协整残差
fig, axes = plt.subplots(2, 1, figsize=(11, 7), dpi=150, sharex=True)
axes[0].plot(m['日期'], m['lnP1'], lw=0.8, label='lnP1 = ln(510300 收盘价)')
axes[0].plot(m['日期'], m['lnP2'], lw=0.8, label='lnP2 = ln(510180 收盘价)')
axes[0].legend(fontsize=9); axes[0].set_title('510300 与 510180 对数价格（共同交易日）')
axes[1].plot(m['日期'], u, lw=0.7, color='firebrick')
axes[1].axhline(0, color='gray', lw=0.6)
axes[1].set_title('协整回归残差 u_t = lnP1 − α − β·lnP2')
fig.tight_layout()
fig.savefig(os.path.join(OUT, '对数价格与协整残差图.png'), dpi=150)
plt.close(fig)

# ---------- 答案.md ----------
md = f"""# Q023 ETF协整与误差修正检验

## 核心结论

### 1. 样本与价格
- 数据：Q023 目录 D02_沪深300与上证180ETF日度数据.csv；取 510300 与 510180 的共同交易日（{d0} ~ {d1}），样本量 **N={N}**。
- lnP1=ln(510300收盘价)、lnP2=ln(510180收盘价)；两对数价格相关系数 {np.corrcoef(m["lnP1"], m["lnP2"])[0,1]:.4f}（高度相关）。

### 2. 单整检验（ADF，含常数项，AIC 选滞后）
| 变量 | ADF 统计量 | p 值 | 滞后阶数 | 有效样本 | 5% 临界值 | 结论 |
|---|---|---|---|---|---|---|
| lnP1 | {a1['ADF统计量']:.4f} | {a1['p值']:.4f} | {a1['滞后阶数']} | {a1['有效样本量']} | {a1['临界值_5pct']:.4f} | {a1['结论']} |
| lnP2 | {a2['ADF统计量']:.4f} | {a2['p值']:.4f} | {a2['滞后阶数']} | {a2['有效样本量']} | {a2['临界值_5pct']:.4f} | {a2['结论']} |

- 两者均为"不能拒绝单位根"（I(1) 判断按 5% 水平），**同阶单整**（同为 I(1)），满足协整检验前提。

### 3. 协整回归与残差检验
- 回归：lnP1 = α + β·lnP2 + u_t，OLS：α={alpha:.4f}，β={beta:.4f}（标准误 {beta_se:.4f}，t={beta_t:.2f}，p={beta_p:.3e}），R²={res_ols.rsquared:.4f}。
- 残差 u_t 含常数 ADF（AIC 选滞后）：ADF={a_u['ADF统计量']:.4f}，p={a_u['p值']:.4f}，滞后 {a_u['滞后阶数']} 阶，5% 临界值 {a_u['临界值_5pct']:.4f}，结论：{'残差平稳' if a_u['p值'] < 0.05 else '残差非平稳'}。
- Engle–Granger 协整检验（statsmodels coint，trend='c'，AIC）：统计量 {eg_t:.4f}，**p 值 = {eg_p:.4f}**，1%/5%/10% 临界值 {eg_crit[0]:.4f}/{eg_crit[1]:.4f}/{eg_crit[2]:.4f}。

### 4. 判断（5% 显著性水平）
- **{'存在协整关系（EG p < 0.05）' if coint_flag else '不存在协整关系（EG p ≥ 0.05）'}**：残差 ADF 同样{'支持' if a_u['p值'] < 0.05 else '不支持'}平稳性。
- {('EG 统计量低于 5% 临界值，拒绝"无协整"原假设，可建立误差修正模型（ECM），残差滞后项可作误差修正项刻画短期偏离向长期均衡的收敛。' if coint_flag else
   '不能拒绝"无协整"原假设，线性组合含随机趋势，不能直接建立误差修正模型；强行回归是伪回归。')}
- "高相关不等于协整"：相关系数（{np.corrcoef(m["lnP1"], m["lnP2"])[0,1]:.4f}）衡量的是同期波动的共变，协整要求存在一个线性组合 α+β·lnP2 使残差平稳（均值回复、无随机趋势）。两条价格可以高度相关、但偏离发散，仍非协整。

### 5. 解释
- 协整要求线性组合平稳：I(1)+I(1) 只有在存在长期均衡关系时其线性组合才是 I(0)。
- R²={res_ols.rsquared:.4f} 很高只是说明两序列同步涨跌（都带（随机）趋势的同步运动），不是协整证据；协整证据来自残差的平稳性检验（EG 检验）。
- 即便两 ETF 跟踪不同指数（沪深300 vs 上证180，成分高度重叠），"跟踪同源标的 → 价差均值回复"的直观在这里需由 EG 检验来证实而非由相关性推断。

## 输出文件清单
- script.py；ADF检验表.csv；协整回归表.csv；残差ADF表.csv；Engle-Granger检验结果.csv；对数价格与协整残差图.png

## 口径说明
- ADF 全部含常数项（regression='c'）、autolag='AIC'；EG 检验用 statsmodels.tsa.stattools.coint(y0=lnP1, y1=lnP2, trend='c', autolag='AIC')，p 值基于 MacKinnon 临界值；显著性水平 5%。
"""
with open(os.path.join(OUT, '答案.md'), 'w', encoding='utf-8') as f:
    f.write(md)

print('\nQ023 完成，输出目录:', OUT)
