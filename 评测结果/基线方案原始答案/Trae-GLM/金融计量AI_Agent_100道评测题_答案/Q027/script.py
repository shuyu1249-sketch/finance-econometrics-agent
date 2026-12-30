# -*- coding: utf-8 -*-
"""Q027 沪深300指数ARIMA模型识别与样本外预测
训练集 2016-01~2023-12，测试集 2024-01~2025-12（测试集完全不参与定阶与估计）。
建模对象：lnP=ln(月末收盘)；d 由训练集 ADF 判定；p<=3,q<=3 网格搜索 AIC/BIC；
扩展窗口一步向前预测（水平值对水平值口径）。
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
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf

warnings.filterwarnings('ignore')

DATA = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D02_指数月度行情.csv'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q027'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 时间切分 ----------
m = pd.read_csv(DATA, dtype={'代码': str}, encoding='utf-8-sig')
hs = m[m['代码'] == '000300'].copy().sort_values('月份').reset_index(drop=True)
hs['月'] = pd.PeriodIndex(hs['月份'], freq='M')
train = hs[(hs['月'] >= pd.Period('2016-01')) & (hs['月'] <= pd.Period('2023-12'))].copy()
test = hs[(hs['月'] >= pd.Period('2024-01')) & (hs['月'] <= pd.Period('2025-12'))].copy()
lnP_all = np.log(hs['月末收盘'].astype(float))
lnP_tr = np.log(train['月末收盘'].astype(float)).values
lnP_te = np.log(test['月末收盘'].astype(float)).values
P_tr = train['月末收盘'].astype(float).values
P_te = test['月末收盘'].astype(float).values
dlnp_tr = np.diff(lnP_tr)          # 训练集 ΔlnP
print(f'训练集 {train["月份"].iloc[0]}~{train["月份"].iloc[-1]} n={len(train)}; '
      f'测试集 {test["月份"].iloc[0]}~{test["月份"].iloc[-1]} n={len(test)}; ΔlnP训练样本={len(dlnp_tr)}')

# ---------- 2. 平稳性与差分阶数 d（仅用训练集） ----------
def adf_row(y, reg, name):
    stat, p, lag, nobs, crit, _ = adfuller(y, maxlag=12, regression=reg, autolag='AIC')
    concl = ('不能拒绝单位根(5%水平)' if stat > crit['5%'] else '拒绝单位根(5%水平)')
    return {'序列': name, '检验形式': reg, '滞后阶': lag, '有效样本量': nobs,
            'ADF统计量': round(stat, 4), 'p值': p, '5%临界值': round(crit['5%'], 4), '结论': concl}, stat, p

r_lnp, s1, p1 = adf_row(lnP_tr, 'ct', '训练集lnP(价格含趋势)')
r_dlnp, s2, p2 = adf_row(dlnp_tr, 'c', '训练集ΔlnP(收益率含常数)')
adf_tab = pd.DataFrame([r_lnp, r_dlnp])
adf_tab.to_csv(os.path.join(OUT, '平稳性检验表.csv'), index=False, encoding='utf-8-sig')
print('\n===== 训练集 ADF =====')
print(adf_tab.to_string())
d = 1 if (p1 > 0.05 and p2 < 0.05) else 0   # lnP不拒绝单位根且ΔlnP拒绝 → d=1；否则水平平稳 → d=0
print(f'依据: lnP ADF p={p1:.4f}（{"不拒绝" if p1 > 0.05 else "拒绝"}单位根）且 '
      f'ΔlnP ADF p={p2:.2e}（{"拒绝" if p2 < 0.05 else "不拒绝"}单位根） → 差分阶数 d={d}')

# ---------- 3. 定阶：ACF/PACF + 网格搜索 ----------
fig, axes = plt.subplots(2, 1, figsize=(10, 7))
plot_acf(dlnp_tr, lags=24, ax=axes[0], title='训练集ΔlnP ACF')
plot_pacf(dlnp_tr, lags=24, ax=axes[1], method='ywm', title='训练集ΔlnP PACF')
fig.tight_layout()
fig.savefig(os.path.join(OUT, '训练集ΔlnP的ACF_PACF图.png'), dpi=150)
plt.close(fig)

rows = []
for p in range(4):
    for q in range(4):
        try:
            res = ARIMA(dlnp_tr, order=(p, 0, q), trend='c').fit()
            conv = bool(res.mle_retvals.get('converged', True)) if hasattr(res, 'mle_retvals') else True
            rows.append({'p': p, 'q': q, 'AIC': res.aic, 'BIC': res.bic, '收敛': conv})
        except Exception as e:
            rows.append({'p': p, 'q': q, 'AIC': np.nan, 'BIC': np.nan, '收敛': False})
grid = pd.DataFrame(rows)
best_aic = grid.loc[grid['AIC'].idxmin()]
best_bic = grid.loc[grid['BIC'].idxmin()]
p_sel, q_sel = int(best_aic['p']), int(best_aic['q'])
grid['ΔAIC(与最优)'] = grid['AIC'] - grid['AIC'].min()
grid['ΔBIC(与最优)'] = grid['BIC'] - grid['BIC'].min()
grid.to_csv(os.path.join(OUT, '定阶与信息准则比较表.csv'), index=False, encoding='utf-8-sig')
print('\n===== ARIMA(p,1,q) 网格 AIC/BIC =====')
print(grid.sort_values('AIC').to_string(index=False))
print(f'AIC 最优: (p={p_sel}, q={q_sel}); BIC 最优: (p={int(best_bic["p"])}, q={int(best_bic["q"])})')
print(f'AIC 范围 {grid["AIC"].min():.2f}~{grid["AIC"].max():.2f}; 最优与次优AIC差 = '
      f'{grid.sort_values("AIC")["AIC"].diff().iloc[1]:.3f}')

# ---------- 4. 残差诊断（选定模型，全训练集估计） ----------
res_fit = ARIMA(dlnp_tr, order=(p_sel, 0, q_sel), trend='c').fit()
resid = np.asarray(res_fit.resid)
lb = acorr_ljungbox(resid, lags=[10, 20], model_df=p_sel + q_sel, return_df=True)
diag_rows = []
for lag in [10, 20]:
    statv, pv = float(lb.loc[lag, 'lb_stat']), float(lb.loc[lag, 'lb_pvalue'])
    diag_rows.append({'检验项': f'Ljung-Box(滞后{lag})', '统计量': round(statv, 4), '自由度': lag - p_sel - q_sel,
                     'p值': pv, '结论': '不拒绝残差无自相关' if pv > 0.05 else '拒绝残差无自相关'})
acf_res = acf(resid, nlags=10, fft=False)
for k in range(1, 11):
    diag_rows.append({'检验项': f'残差ACF(滞后{k})', '统计量': round(float(acf_res[k]), 4),
                     '自由度': '', 'p值': '', '结论': '约在±1.96/sqrt(n)内' if abs(acf_res[k]) < 1.96 / np.sqrt(len(resid)) else '超出白噪声带'})
diag_tab = pd.DataFrame(diag_rows)
diag_tab.to_csv(os.path.join(OUT, '残差诊断表.csv'), index=False, encoding='utf-8-sig')
print('\n===== 残差诊断 =====')
print(diag_tab.head(2).to_string())

# ---------- 5. 扩展窗口一步向前预测（水平值对水平值） ----------
hist_lnp = list(lnP_tr)                      # 从训练集起点开始扩展
fc_lnp, fc_P = [], []
for t in range(len(lnP_te)):
    dlnp_hist = np.diff(np.array(hist_lnp))
    mfit = ARIMA(dlnp_hist, order=(p_sel, 0, q_sel), trend='c').fit()
    dlnp_hat = float(np.asarray(mfit.forecast(1)).ravel()[0])
    lnp_hat = hist_lnp[-1] + dlnp_hat       # lnP 水平预测
    fc_lnp.append(lnp_hat)
    fc_P.append(np.exp(lnp_hat))
    hist_lnp.append(float(lnP_te[t]))        # 真实值进入下一窗口（一步向前）

fc_lnp = np.array(fc_lnp); fc_P = np.array(fc_P)
err_P = P_te - fc_P
err_lnp = lnP_te - fc_lnp
eval_tab = pd.DataFrame({
    '月份': test['月份'].values,
    '实际月末收盘': P_te, '预测月末收盘': fc_P, '误差(点)': err_P,
    '实际lnP': lnP_te, '预测lnP': fc_lnp, '误差lnP': err_lnp,
    '百分比误差%': err_P / P_te * 100})
eval_tab.to_csv(os.path.join(OUT, '样本外误差表.csv'), index=False, encoding='utf-8-sig')

RMSE = float(np.sqrt(np.mean(err_P ** 2)))
MAE = float(np.mean(np.abs(err_P)))
MAPE = float(np.mean(np.abs(err_P) / P_te) * 100)
logRMSE = float(np.sqrt(np.mean(err_lnp ** 2)))
print('\n===== 样本外预测误差（水平值口径） =====')
print(f'RMSE={RMSE:.4f}点; MAE={MAE:.4f}点; MAPE={MAPE:.4f}%; 对数RMSE={logRMSE:.6f}')
print(f'期末(2025-12) 实际={P_te[-1]:.2f}点 / 预测={fc_P[-1]:.2f}点; '
      f'实际lnP={lnP_te[-1]:.6f} / 预测lnP={fc_lnp[-1]:.6f}')

# ---------- 6. 实际与预测走势图 ----------
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(train['月份'].values, P_tr, color='lightgray', label='训练集实际')
ax.plot(test['月份'].values, P_te, color='tab:blue', marker='o', ms=3, label='测试集实际')
ax.plot(test['月份'].values, fc_P, color='tab:red', marker='s', ms=3, ls='--', label='一步向前预测')
ax.set_title('沪深300月末收盘：实际与ARIMA(%d,%d,%d)扩展窗口一步预测' % (p_sel, 1, q_sel))
ax.set_ylabel('指数点位'); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, '实际与预测走势图.png'), dpi=150)
plt.close(fig)
print('已输出全部文件。')
