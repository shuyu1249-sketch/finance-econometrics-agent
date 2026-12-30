# -*- coding: utf-8 -*-
# Q083 按Beta分组的收益检验
# 口径：全样本日收益 OLS（各股按自身连续有效收盘价计算收益，对应区间指数收益）估计 Beta；
#       30 只股票按 Beta 升序三等分（低10/中10/高10）；个股月度收益=当月日收益按 (1+r) 连乘-1；
#       组合月收益=组内10只股票月收益等权平均；CAPM横截面：3组(组内Beta均值, 组月均收益)做 OLS
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats as st

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q083_按Beta分组的收益检验'

stk = pd.read_csv(D + r'\Q083_30只股票日收盘价.csv', encoding='utf-8-sig', dtype=str)
stk['日期'] = pd.to_datetime(stk['日期'])
stk['收盘价'] = pd.to_numeric(stk['收盘价'])
idx = pd.read_csv(D + r'\Q083_沪深300日收盘价.csv', encoding='utf-8-sig', dtype=str)
idx['日期'] = pd.to_datetime(idx['日期'])
idx['收盘价'] = pd.to_numeric(idx['收盘价'])
idx = idx.set_index('日期')['收盘价'].dropna()
idx = idx[~idx.index.duplicated()]

# 每只股票：按自身连续有效收盘价计算日收益，并对应同区间指数收益
betas, r2s, monthly = {}, {}, {}
for code, g in stk.groupby('股票代码'):
    g = g.sort_values('日期').set_index('日期')['收盘价'].dropna()
    g = g[~g.index.duplicated()]
    r_s = g.pct_change().dropna()
    m_s = (idx.reindex(g.index) / idx.reindex(g.index).shift(1) - 1).dropna()
    common = r_s.index.intersection(m_s.index)
    r_s, m_s = r_s[common], m_s[common]
    X = sm.add_constant(m_s)
    mfit = sm.OLS(r_s, X).fit()
    betas[code] = mfit.params.iloc[1]
    r2s[code] = mfit.rsquared
    # 月度收益：日收益按月末月份分组复利
    mr = (1 + r_s).groupby(r_s.index.to_period('M')).prod() - 1
    monthly[code] = mr

beta_s = pd.Series(betas).sort_values()
codes_sorted = list(beta_s.index)
groups = {'低Beta组(B1)': codes_sorted[0:10], '中Beta组(B2)': codes_sorted[10:20], '高Beta组(B3)': codes_sorted[20:30]}

mon = pd.DataFrame(monthly)   # 月份×股票
print('月份数：', len(mon), mon.index[0], '→', mon.index[-1])

grp_mean_ret, grp_beta = {}, {}
for gname, codes in groups.items():
    gm = mon[codes].mean(axis=1)          # 组合等权月收益
    grp_mean_ret[gname] = gm.mean()
    grp_beta[gname] = beta_s[codes].mean()
    print(f'==== {gname} ====')
    print(f'组内Beta范围：{beta_s[codes].min():.4f} 至 {beta_s[codes].max():.4f}')
    print(f'组内Beta均值：{beta_s[codes].mean():.4f}')
    print(f'组内R2均值：{np.mean([r2s[c] for c in codes]):.4f}')
    print(f'组月均收益（等权，月频）：{gm.mean():.6f}')
    print(f'组月收益标准差：{gm.std(ddof=1):.6f}')
    print(f'组年化收益（几何 (1+月均)^12-1）：{(1+gm.mean())**12-1:.6f}')
    print(f'组内股票：{codes}')
    print()

hi_lo = grp_mean_ret['高Beta组(B3)'] - grp_mean_ret['低Beta组(B1)']
print(f'高低Beta组月均收益差（高-低）：{hi_lo:.6f}')
d_series = mon[groups["高Beta组(B3)"]].mean(axis=1) - mon[groups["低Beta组(B1)"]].mean(axis=1)
t_pair, p_pair = st.ttest_1samp(d_series, 0)
print(f'高低组月收益差配对 t 检验：t 值 {t_pair:.4f}，p 值 {p_pair:.6f}，正差月份占比 {(d_series>0).mean():.4f}')

# CAPM 横截面：3个组点 OLS
x = pd.Series(grp_beta)
y = pd.Series(grp_mean_ret)
Xc = sm.add_constant(x)
cs = sm.OLS(y, Xc).fit()
print('==== CAPM 横截面（3组点 OLS：组月均收益 ~ 组Beta均值）====')
print(f'横截面 Beta 系数（斜率 gamma）：{cs.params.iloc[1]:.6f}')
print(f'横截面 Beta 系数 t 值：{cs.tvalues.iloc[1]:.4f}')
print(f'横截面 Beta 系数 p 值：{cs.pvalues.iloc[1]:.6f}')
print(f'横截面截距：{cs.params.iloc[0]:.6f}')
print(f'横截面 R²：{cs.rsquared:.6f}')
print(f'3个组点：', [(round(xx,4), round(yy,6)) for xx, yy in zip(x, y)])
