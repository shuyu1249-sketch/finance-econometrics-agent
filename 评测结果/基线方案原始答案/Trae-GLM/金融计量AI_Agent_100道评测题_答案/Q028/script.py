# -*- coding: utf-8 -*-
"""Q028 中国股票市场收益与国债收益率VAR及Granger检验
股票收益：沪深300月末收盘计算月度收益率(%)（D02_指数月度行情.csv, 代码000300）
国债收益率：D08_国债收益率曲线.csv 之 10年期到期收益率（题面未指定期限，取中国债市基准的10年期）
先按日期排序取每月最后一笔为月末值，差分得月度变化(百分点)。
VAR maxlags=12，AIC 主选、BIC 对照；双向 Granger 检验（F 统计量）。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

import os
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings('ignore')

ROOT = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q028'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 变量构造 ----------
m = pd.read_csv(os.path.join(ROOT, r'01_共享数据\D02_指数月度行情.csv'),
                dtype={'代码': str}, encoding='utf-8-sig')
hs = m[m['代码'] == '000300'].sort_values('月份').reset_index(drop=True)
P = hs['月末收盘'].astype(float)
r_pct = (P / P.shift(1) - 1) * 100          # 月度收益率(%)，由月末收盘计算
mon = hs['月份']

tb = pd.read_csv(os.path.join(ROOT,
                r'02_题目数据\Q028_中国股票市场收益与国债收益率VAR及Granger检验\D08_国债收益率曲线.csv'),
                encoding='utf-8-sig')
tb['日期'] = pd.to_datetime(tb['日期'])
tb = tb.sort_values('日期').reset_index(drop=True)          # 先按日期排序
tb['年月'] = tb['日期'].dt.strftime('%Y-%m')
y_eom = tb.groupby('年月')['国债收益率_10年'].last()        # 再取月末值
dy = y_eom.diff()                                           # 差分=月度变化(百分点)

data = pd.DataFrame({'月份': mon.values, 'r': r_pct.values}).set_index('月份')
data['dy'] = data.index.map(dy)
data = data.dropna().reset_index()
r = data['r'].values.astype(float)
dyv = data['dy'].values.astype(float)
months = data['月份'].values
print(f'合并对齐后样本期: {months[0]} ~ {months[-1]}, 月数 = {len(months)}')
print(f'沪深300月度收益均值={r.mean():.4f}% 标准差={r.std(ddof=1):.4f}%; '
      f'10年期国债收益率月变化均值={dyv.mean():.4f}个百分点 标准差={dyv.std(ddof=1):.4f}')

# ---------- 2. 平稳性检验 ----------
def adf_row(y, reg, name):
    stat, p, lag, nobs, crit, _ = adfuller(y, maxlag=12, regression=reg, autolag='AIC')
    return {'序列': name, '检验形式': reg, '滞后阶': lag, '有效样本量': nobs,
            'ADF统计量': round(stat, 4), 'p值': p, '5%临界值': round(crit['5%'], 4),
            '结论': '平稳(拒绝单位根)' if stat < crit['5%'] else '非平稳(不能拒绝单位根)'}

adf_tab = pd.DataFrame([
    adf_row(r, 'c', '股票月度收益率(%)'),
    adf_row(y_eom.dropna().values.astype(float), 'c', '国债收益率水平(10Y,%)'),
    adf_row(dyv, 'c', '国债收益率月度变化(百分点)')])
adf_tab.to_csv(os.path.join(OUT, '平稳性检验表.csv'), index=False, encoding='utf-8-sig')
print('\n===== 平稳性检验 ====='); print(adf_tab.to_string())
both_stat = adf_tab.iloc[0]['结论'].startswith('平稳') and adf_tab.iloc[2]['结论'].startswith('平稳')
print('两个进入VAR的序列均平稳 → 以(收益率、收益率变化)水平形式进入VAR' if both_stat else '存在非平稳序列，需进一步处理')

# ---------- 3. 定阶与估计 ----------
Y = np.column_stack([r, dyv])
model = VAR(Y)
sel = model.select_order(12)
sel_sum = sel.summary()
# 提取各滞后阶的 AIC/BIC
lag_rows = []
for k in range(0, 13):
    res_k = model.fit(k) if k > 0 else model.fit(0)
    lag_rows.append({'滞后阶': k, 'AIC': res_k.aic, 'BIC': res_k.bic, 'HQIC': res_k.hqic,
                     '有效样本量': res_k.nobs})
lag_tab = pd.DataFrame(lag_rows)
lag_tab.to_csv(os.path.join(OUT, '信息准则表.csv'), index=False, encoding='utf-8-sig')
print('\n===== 信息准则(逐阶) ====='); print(lag_tab.to_string(index=False))
aic_lag = int(lag_tab.loc[lag_tab['AIC'].idxmin(), '滞后阶'])
bic_lag = int(lag_tab.loc[lag_tab['BIC'].idxmin(), '滞后阶'])
print(f'AIC 选择滞后阶 = {aic_lag}; BIC 选择滞后阶 = {bic_lag}')

if aic_lag == 0:
    print('AIC 选择了 0 阶：VAR(0) 无动态项，无法做 Granger 检验；'
          '处理方式：退而选择使残差为白噪声的最小非零阶（BIC/残差诊断支持），并在答案中说明。')
    sel_lag = max(1, bic_lag) if bic_lag > 0 else 1
else:
    sel_lag = aic_lag
print(f'采用 VAR({sel_lag})')

res = model.fit(sel_lag)
# 系数表（statsmodels VAR params: 行=[const, L1.y1, L1.y2, L2.y1,...], 列=方程）
names = ['r(股票收益)', 'dy(国债收益率变化)']
coef_rows = []
for i, eq in enumerate(names):
    coef_rows.append({'方程': eq, '变量': '常数', '系数': res.params[0, i],
                      '标准误': res.stderr[0, i], 't值': res.tvalues[0, i],
                      'p值': res.pvalues[0, i]})
    for l in range(1, sel_lag + 1):
        for j, vj in enumerate(names):
            row = 1 + (l - 1) * 2 + j
            coef_rows.append({'方程': eq, '变量': f'{vj}_L{l}', '系数': res.params[row, i],
                              '标准误': res.stderr[row, i], 't值': res.tvalues[row, i],
                              'p值': res.pvalues[row, i]})
coef_tab = pd.DataFrame(coef_rows)
coef_tab.to_csv(os.path.join(OUT, 'VAR系数表.csv'), index=False, encoding='utf-8-sig')
print('\n===== VAR(%d) 系数表 =====' % sel_lag)
print(coef_tab.round(4).to_string(index=False))

# 稳定性：特征根模（伴随矩阵特征值）
A = res.coefs                     # (lag, k, k)
comp = np.zeros((sel_lag * 2, sel_lag * 2))
for l in range(sel_lag):
    comp[:2, l * 2:l * 2 + 2] = A[l]
    if l > 0:
        comp[l * 2:l * 2 + 2, (l - 1) * 2:(l - 1) * 2 + 2] = np.eye(2)
eig = np.linalg.eigvals(comp)
moduli = np.sort(np.abs(eig))[::-1]
stable = bool(np.all(moduli < 1))
print(f'\n特征根模: {[round(x, 4) for x in moduli]} → {"所有模<1, VAR稳定" if stable else "存在模>=1, 不稳定"}')

# 残差诊断
resid_r, resid_dy = res.resid[:, 0], res.resid[:, 1]
resid_corr = float(np.corrcoef(resid_r, resid_dy)[0, 1])
lb_r10 = acorr_ljungbox(resid_r, lags=[10, 20], model_df=2 * sel_lag, return_df=True)
lb_dy10 = acorr_ljungbox(resid_dy, lags=[10, 20], model_df=2 * sel_lag, return_df=True)
wh = res.test_whiteness(nlags=10, adjusted=True)
diag_rows = [
    {'检验项': '残差相关(r方程与dy方程)', '统计量': round(resid_corr, 4), '自由度': '',
     'p值': '', '结论': '同期残差相关度'},
]
for lag in [10, 20]:
    diag_rows.append({'检验项': f'Ljung-Box r方程残差(滞后{lag})',
                      '统计量': round(float(lb_r10.loc[lag, 'lb_stat']), 4), '自由度': lag - 2 * sel_lag,
                      'p值': float(lb_r10.loc[lag, 'lb_pvalue']),
                      '结论': '无自相关' if lb_r10.loc[lag, 'lb_pvalue'] > 0.05 else '存在自相关'})
    diag_rows.append({'检验项': f'Ljung-Box dy方程残差(滞后{lag})',
                      '统计量': round(float(lb_dy10.loc[lag, 'lb_stat']), 4), '自由度': lag - 2 * sel_lag,
                      'p值': float(lb_dy10.loc[lag, 'lb_pvalue']),
                      '结论': '无自相关' if lb_dy10.loc[lag, 'lb_pvalue'] > 0.05 else '存在自相关'})
diag_rows.append({'检验项': '多变量Portmanteau白噪声检验(滞后10,调整)',
                  '统计量': round(float(wh.test_statistic), 4), '自由度': int(wh.df),
                  'p值': float(wh.pvalue),
                  '结论': '残差为白噪声' if wh.pvalue > 0.05 else '拒绝白噪声'})
diag_tab = pd.DataFrame(diag_rows)
diag_tab.to_csv(os.path.join(OUT, '残差诊断表.csv'), index=False, encoding='utf-8-sig')
print('\n===== 残差诊断 ====='); print(diag_tab.to_string(index=False))

# ---------- 4. 双向 Granger 检验（F统计量） ----------
g1 = res.test_causality(caused=0, causing=1, kind='f')   # dy → r
g2 = res.test_causality(caused=1, causing=0, kind='f')   # r → dy
g_rows = []
for tag, g, desc in [
        ('国债收益率变化 → 股票收益', g1, 'dy Granger-cause r'),
        ('股票收益 → 国债收益率变化', g2, 'r Granger-cause dy')]:
    g_rows.append({'原假设': f'{tag}：相应滞后项系数联合为零(无Granger因果)',
                   '检验': 'Wald F 检验', 'F统计量': round(float(g.test_statistic), 4),
                   '自由度(num,denom)': str(tuple(g.df)), 'p值': float(g.pvalue),
                   '结论': ('拒绝原假设, 存在Granger因果' if g.pvalue < 0.05 else
                            '不能拒绝原假设, 无Granger因果证据')})
g_tab = pd.DataFrame(g_rows)
g_tab.to_csv(os.path.join(OUT, 'Granger检验表.csv'), index=False, encoding='utf-8-sig')
print('\n===== Granger 检验 ====='); print(g_tab.to_string(index=False))

# ---------- 5. 序列图与定阶图 ----------
fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
axes[0].plot(range(len(months)), r, color='tab:blue', lw=1)
axes[0].axhline(0, color='k', lw=0.5)
axes[0].set_title('沪深300月度收益率(%)（月末收盘计算）'); axes[0].set_ylabel('%'); axes[0].grid(alpha=0.3)
axes[1].plot(range(len(months)), dyv, color='tab:green', lw=1)
axes[1].axhline(0, color='k', lw=0.5)
axes[1].set_title('10年期国债收益率月度变化(百分点)'); axes[1].set_ylabel('百分点'); axes[1].grid(alpha=0.3)
step = 12
axes[1].set_xticks(range(0, len(months), step))
axes[1].set_xticklabels(months[::step], rotation=45, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, '序列图.png'), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(lag_tab['滞后阶'], lag_tab['AIC'], marker='o', label='AIC')
ax.plot(lag_tab['滞后阶'], lag_tab['BIC'], marker='s', label='BIC')
ax.axvline(sel_lag, color='red', ls='--', lw=1, label=f'采用滞后阶={sel_lag}')
ax.set_xlabel('VAR 滞后阶'); ax.set_ylabel('信息准则值')
ax.set_title('VAR 定阶：AIC/BIC 随滞后阶变化（maxlags=12）')
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, '定阶图.png'), dpi=150)
plt.close(fig)
print('\n已输出: 平稳性检验表/信息准则表/VAR系数表/Granger检验表/残差诊断表/序列图/定阶图')
