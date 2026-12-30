# -*- coding: utf-8 -*-
"""Q026 沪深300指数与收益率ADF单位根检验
数据：01_共享数据/D02_ETF及指数日度收益.csv（代码000300=沪深300指数，非510300 ETF）
检验形式：lnP 用 regression='ct'（价格含趋势），ΔlnP 用 'c'（收益率含常数）；
maxlag=20，autolag='AIC'。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

import os
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

DATA = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D02_ETF及指数日度收益.csv'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q026'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 序列构造：按代码000300精确筛选沪深300指数 ----------
df = pd.read_csv(DATA, dtype={'代码': str}, encoding='utf-8-sig')
hs = df[df['代码'] == '000300'].copy()          # 沪深300指数（000300），非510300 ETF
hs['日期'] = pd.to_datetime(hs['日期'])
hs = hs.sort_values('日期').reset_index(drop=True)
assert (hs['资产类型'] == '指数').all()

lnP = np.log(hs['收盘价_点'].astype(float))       # lnP = ln(收盘点位)
dlnP = lnP.diff().dropna()                        # ΔlnP = 日对数收益率
# 与文件自带“日对数收益率”列交叉校验
file_r = hs['日对数收益率'].dropna()
maxdiff = float(np.max(np.abs(dlnP.values - file_r.values)))

N_level, N_ret = len(lnP), len(dlnP)
print(f'沪深300(000300) 样本期: {hs["日期"].min().date()} ~ {hs["日期"].max().date()}')
print(f'lnP 样本量 N = {N_level}; ΔlnP 样本量 = {N_ret}; 与文件日对数收益率列最大绝对差 = {maxdiff:.3e}')

# ---------- 2-3. ADF 检验（lnP: 'ct'; ΔlnP: 'c'; maxlag=20, autolag='AIC'） ----------
def run_adf(y, reg, name):
    stat, pval, usedlag, nobs, crit, icbest = adfuller(
        y, maxlag=20, regression=reg, autolag='AIC')
    row = {
        '序列': name,
        '检验形式(确定性项)': "含常数与趋势项(ct)" if reg == 'ct' else "仅含常数项(c)",
        '最大滞后阶': 20,
        '滞后选择准则': 'AIC',
        '最终滞后阶': usedlag,
        '有效样本量nobs': nobs,
        'ADF统计量': stat,
        'p值': pval,
        '临界值1%': crit['1%'],
        '临界值5%': crit['5%'],
        '临界值10%': crit['10%'],
        '与1%临界值比较': '大于1%临界值, 不拒绝' if stat > crit['1%'] else '小于1%临界值, 拒绝',
        '与5%临界值比较': '大于5%临界值, 不拒绝' if stat > crit['5%'] else '小于5%临界值, 拒绝',
        '与10%临界值比较': '大于10%临界值, 不拒绝' if stat > crit['10%'] else '小于10%临界值, 拒绝',
        '平稳性判断(5%水平)': '不能拒绝单位根原假设, 判定为非平稳(I(1)候选)' if stat > crit['5%']
                             else '拒绝单位根原假设, 判定为平稳',
    }
    return row, icbest

row_lnp, ic1 = run_adf(lnP.values, 'ct', 'lnP (对数价格水平)')
row_dlnp, ic2 = run_adf(dlnP.values, 'c', 'ΔlnP (日对数收益率)')

tab = pd.DataFrame([row_lnp, row_dlnp])
tab.to_csv(os.path.join(OUT, 'ADF检验结果表.csv'), index=False, encoding='utf-8-sig')
print('\n===== ADF 检验结果 =====')
print(tab.to_string())
print(f'(autolag=AIC 最优模型的AIC值: lnP={ic1:.4f}, ΔlnP={ic2:.4f})')

# ---------- 4. 时间序列图 ----------
fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
axes[0].plot(hs['日期'], lnP, color='tab:blue', lw=0.9)
axes[0].set_title('沪深300指数对数价格 lnP（2010-01~2025-12）')
axes[0].set_ylabel('lnP'); axes[0].grid(alpha=0.3)
axes[1].plot(hs['日期'].iloc[1:], dlnP, color='tab:red', lw=0.6)
axes[1].axhline(0, color='k', lw=0.6)
axes[1].set_title('沪深300日对数收益率 ΔlnP')
axes[1].set_ylabel('ΔlnP'); axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'lnP与ΔlnP时间序列图.png'), dpi=150)
plt.close(fig)
print('\n已输出: ADF检验结果表.csv, lnP与ΔlnP时间序列图.png')
