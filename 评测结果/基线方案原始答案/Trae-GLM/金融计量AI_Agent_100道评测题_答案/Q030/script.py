# -*- coding: utf-8 -*-
"""Q030 沪深300 ARCH LM与GARCH(1,1)波动率预测
数据：D02_ETF及指数日度收益.csv 代码000300（沪深300指数，非510300 ETF）
收益率：日对数收益率（%），由收盘点位计算（×100，与文件"日对数收益率"列一致）。
均值方程：常数均值；波动率：GARCH(1,1) 主模型 + GJR-GARCH(1,1) 对照；rescale=False（%量纲合适）。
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
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from arch import arch_model

warnings.filterwarnings('ignore')

DATA = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D02_ETF及指数日度收益.csv'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q030'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 收益率与均值方程 ----------
df = pd.read_csv(DATA, dtype={'代码': str}, encoding='utf-8-sig')
hs = df[df['代码'] == '000300'].copy()
hs['日期'] = pd.to_datetime(hs['日期'])
hs = hs.sort_values('日期').reset_index(drop=True)
P = hs['收盘价_点'].astype(float).values
r_log = np.diff(np.log(P)) * 100.0            # 日对数收益率（%），由收盘点位计算
dates = hs['日期'].values[1:]
N = len(r_log)
mu = float(np.mean(r_log))
sd = float(np.std(r_log, ddof=1))
print(f'样本期 {hs["日期"].min().date()}~{hs["日期"].max().date()}（收益率自2010-01-05起）; N={N}; '
      f'均值={mu:.6f}%/日; 标准差={sd:.6f}%')
e = r_log - mu                                 # 常数均值模型残差

# ---------- 2. ARCH LM 检验（q=5，对残差平方） ----------
def arch_lm(e2, q):
    y = e2[q:]
    X = np.column_stack([np.ones(len(y))] + [e2[q - i: len(e2) - i] for i in range(1, q + 1)])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ssr = np.sum((y - yhat) ** 2); sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ssr / sst
    lm = len(y) * r2
    p = stats.chi2.sf(lm, q)
    return r2, lm, p, len(y)

r2_pre, lm_pre, p_pre, nreg = arch_lm(e ** 2, 5)
print(f'GARCH前 ARCH LM(q=5): 辅助回归R²={r2_pre:.6f}, LM={lm_pre:.4f}, df=5, p={p_pre:.3e}'
      f'（回归样本量{nreg}）')

# ---------- 3. GARCH(1,1) 估计 ----------
am = arch_model(r_log, mean='Constant', vol='GARCH', p=1, o=0, q=1, dist='normal', rescale=False)
res = am.fit(disp='off')
conv = int(res.convergence_flag)
om, al, be = float(res.params['omega']), float(res.params['alpha[1]']), float(res.params['beta[1]'])
persist = al + be
half_life = np.log(0.5) / np.log(persist)
lr_var = om / (1 - persist)
lr_vol = np.sqrt(lr_var)
print('\n===== GARCH(1,1) =====')
print(f'omega={om:.6f}, alpha={al:.6f}, beta={be:.6f}; alpha+beta={persist:.6f}')
print(f't值: mu={res.tvalues["mu"]:.3f}, omega={res.tvalues["omega"]:.3f}, alpha={res.tvalues["alpha[1]"]:.3f}, beta={res.tvalues["beta[1]"]:.3f}')
print(f'对数似然={res.loglikelihood:.4f}, AIC={res.aic:.4f}, BIC={res.bic:.4f}, 收敛={conv==0}, 参数数={res.num_params}')
print(f'半衰期={half_life:.2f}个交易日; 长期方差={lr_var:.6f}(%^2), 长期波动率={lr_vol:.6f}%/日 '
      f'(年化≈{lr_vol*np.sqrt(252):.3f}%)')

# ---------- 4. 模型诊断 ----------
z = np.asarray(res.std_resid)                 # 标准化残差
z = z[~np.isnan(z)]
lb_z = acorr_ljungbox(z, lags=[10, 20], return_df=True)
lb_z2 = acorr_ljungbox(z ** 2, lags=[10, 20], model_df=2, return_df=True)  # z² 扣除 alpha+beta 2 个参数
r2_post, lm_post, p_post, nreg2 = arch_lm(z ** 2, 5)
sk_z, ku_z = float(stats.skew(z)), float(stats.kurtosis(z))
jb_p = float(stats.jarque_bera(z).pvalue)
print(f'LB(z) L10={lb_z.loc[10,"lb_stat"]:.4f}(p={lb_z.loc[10,"lb_pvalue"]:.4f}); '
      f'L20={lb_z.loc[20,"lb_stat"]:.4f}(p={lb_z.loc[20,"lb_pvalue"]:.4f})')
print(f'LB(z²) L10={lb_z2.loc[10,"lb_stat"]:.4f}(p={lb_z2.loc[10,"lb_pvalue"]:.4f}, df=8); '
      f'L20={lb_z2.loc[20,"lb_stat"]:.4f}(p={lb_z2.loc[20,"lb_pvalue"]:.4f}, df=18)')
print(f'GARCH后 ARCH LM(q=5): R²={r2_post:.6f}, LM={lm_post:.4f}, p={p_post:.4f}')
print(f'z: 偏度={sk_z:.4f}, 超额峰度={ku_z:.4f}, JB p={jb_p:.3e}; |z|>3比例={np.mean(np.abs(z)>3):.4%}')

# ---------- 5. 未来10个交易日波动率预测 ----------
fc = res.forecast(horizon=10, reindex=False)
var_fc = np.asarray(fc.variance.values[0])
vol_fc = np.sqrt(var_fc)
print('\n===== 未来10日条件方差/波动率预测（%口径） =====')
for h in range(10):
    print(f'h={h+1}: 方差={var_fc[h]:.6f}(%^2), 波动率={vol_fc[h]:.6f}%')
print(f'长期方差={lr_var:.6f}(%^2) → 预测从当前水平向长期方差收敛（均值回复）')

# ---------- 6. GJR-GARCH 对照 ----------
am_gjr = arch_model(r_log, mean='Constant', vol='GARCH', p=1, o=1, q=1, dist='normal', rescale=False)
res_gjr = am_gjr.fit(disp='off')
gam = float(res_gjr.params['gamma[1]'])
om2, al2, be2 = float(res_gjr.params['omega']), float(res_gjr.params['alpha[1]']), float(res_gjr.params['beta[1]'])
print('\n===== GJR-GARCH(1,1) =====')
print(f'omega={om2:.6f}(t={res_gjr.tvalues["omega"]:.2f}), alpha={al2:.6f}(t={res_gjr.tvalues["alpha[1]"]:.2f}), '
      f'gamma={gam:.6f}(t={res_gjr.tvalues["gamma[1]"]:.2f}, p={res_gjr.pvalues["gamma[1]"]:.4f}), '
      f'beta={be2:.6f}(t={res_gjr.tvalues["beta[1]"]:.2f})')
print(f'alpha+gamma+beta={al2+gam+be2:.6f}; logL={res_gjr.loglikelihood:.4f}; '
      f'AIC={res_gjr.aic:.4f}; BIC={res_gjr.bic:.4f}; 收敛={int(res_gjr.convergence_flag)==0}')

# ---------- 输出：参数估计表 ----------
def param_rows(r_obj, model_name, extra=None):
    rows = []
    for pname in r_obj.params.index:
        sig = '***' if r_obj.pvalues[pname] < 0.01 else ('**' if r_obj.pvalues[pname] < 0.05
              else ('*' if r_obj.pvalues[pname] < 0.1 else '不显著'))
        rows.append({'模型': model_name, '参数': pname, '估计值': float(r_obj.params[pname]),
                      '标准误': float(r_obj.std_err[pname]), 't值': float(r_obj.tvalues[pname]),
                      'p值': float(r_obj.pvalues[pname]), '显著性(5%)': sig})
    if extra:
        rows += extra
    return rows

rows = param_rows(res, 'GARCH(1,1)', [
    {'模型': 'GARCH(1,1)', '参数': 'alpha+beta', '估计值': persist, '标准误': '', 't值': '', 'p值': '',
     '显著性(5%)': f'波动持续性; 半衰期={half_life:.2f}日'},
    {'模型': 'GARCH(1,1)', '参数': '长期方差 omega/(1-a-b)', '估计值': lr_var, '标准误': '', 't值': '', 'p值': '',
     '显著性(5%)': f'长期波动率={lr_vol:.6f}%'},
    {'模型': 'GARCH(1,1)', '参数': '样本量N', '估计值': N, '标准误': '', 't值': '', 'p值': '', '显著性(5%)': ''},
    {'模型': 'GARCH(1,1)', '参数': '对数似然', '估计值': float(res.loglikelihood), '标准误': '', 't值': '', 'p值': '', '显著性(5%)': ''},
    {'模型': 'GARCH(1,1)', '参数': 'AIC', '估计值': float(res.aic), '标准误': '', 't值': '', 'p值': '',
     '显著性(5%)': f'BIC={res.bic:.4f}; 收敛={"是" if conv==0 else "否"}'},
])
rows += param_rows(res_gjr, 'GJR-GARCH(1,1)', [
    {'模型': 'GJR-GARCH(1,1)', '参数': 'alpha+gamma+beta', '估计值': al2 + gam + be2, '标准误': '', 't值': '', 'p值': '',
     '显著性(5%)': '波动持续性'},
    {'模型': 'GJR-GARCH(1,1)', '参数': '对数似然', '估计值': float(res_gjr.loglikelihood), '标准误': '', 't值': '', 'p值': '', '显著性(5%)': ''},
    {'模型': 'GJR-GARCH(1,1)', '参数': 'AIC', '估计值': float(res_gjr.aic), '标准误': '', 't值': '', 'p值': '',
     '显著性(5%)': f'BIC={res_gjr.bic:.4f}; 收敛={"是" if int(res_gjr.convergence_flag)==0 else "否"}'},
])
param_tab = pd.DataFrame(rows)
param_tab.to_csv(os.path.join(OUT, '参数估计表.csv'), index=False, encoding='utf-8-sig')

# ---------- 输出：诊断检验表 ----------
diag_tab = pd.DataFrame([
    {'检验项': 'ARCH LM(q=5) GARCH前(残差平方)', '统计量': round(lm_pre, 4), '自由度': 5,
     'p值': p_pre, '辅助回归R2': round(r2_pre, 6),
     '结论': '拒绝同方差原假设, 存在ARCH效应' if p_pre < 0.05 else '不能拒绝同方差'},
    {'检验项': 'Ljung-Box 标准化残差 z (滞后10)', '统计量': round(float(lb_z.loc[10, 'lb_stat']), 4), '自由度': 10,
     'p值': float(lb_z.loc[10, 'lb_pvalue']), '辅助回归R2': '',
     '结论': '无剩余线性自相关' if lb_z.loc[10, 'lb_pvalue'] > 0.05 else '存在剩余自相关'},
    {'检验项': 'Ljung-Box 标准化残差 z (滞后20)', '统计量': round(float(lb_z.loc[20, 'lb_stat']), 4), '自由度': 20,
     'p值': float(lb_z.loc[20, 'lb_pvalue']), '辅助回归R2': '',
     '结论': '无剩余线性自相关' if lb_z.loc[20, 'lb_pvalue'] > 0.05 else '存在剩余自相关'},
    {'检验项': 'Ljung-Box z² (滞后10, df=h-2)', '统计量': round(float(lb_z2.loc[10, 'lb_stat']), 4), '自由度': 8,
     'p值': float(lb_z2.loc[10, 'lb_pvalue']), '辅助回归R2': '',
     '结论': '无剩余ARCH(ARCH效应已被吸收)' if lb_z2.loc[10, 'lb_pvalue'] > 0.05 else '仍存在ARCH'},
    {'检验项': 'Ljung-Box z² (滞后20, df=h-2)', '统计量': round(float(lb_z2.loc[20, 'lb_stat']), 4), '自由度': 18,
     'p值': float(lb_z2.loc[20, 'lb_pvalue']), '辅助回归R2': '',
     '结论': '无剩余ARCH(ARCH效应已被吸收)' if lb_z2.loc[20, 'lb_pvalue'] > 0.05 else '仍存在ARCH'},
    {'检验项': 'ARCH LM(q=5) GARCH后(z²)', '统计量': round(lm_post, 4), '自由度': 5,
     'p值': p_post, '辅助回归R2': round(r2_post, 6),
     '结论': 'ARCH效应已被吸收' if p_post > 0.05 else '仍存在ARCH效应'},
    {'检验项': '标准化残差分布特征(正态性诊断)', '统计量': f'偏度={sk_z:.4f}, 超额峰度={ku_z:.4f}',
     '自由度': '', 'p值': jb_p, '辅助回归R2': f'|z|>3比例={np.mean(np.abs(z)>3):.4%}',
     '结论': '尖峰厚尾, 拒绝正态 → 改进方向: 学生t/偏t分布'},
])
diag_tab.to_csv(os.path.join(OUT, '诊断检验表.csv'), index=False, encoding='utf-8-sig')

# ---------- 输出：波动率预测表 ----------
fc_tab = pd.DataFrame({
    '预测期h(交易日)': range(1, 11),
    '条件方差(%^2)': var_fc,
    '条件波动率(%)': vol_fc,
    '距长期方差之比': var_fc / lr_var})
fc_tab.to_csv(os.path.join(OUT, '波动率预测表.csv'), index=False, encoding='utf-8-sig')

# ---------- 输出：条件波动率图 ----------
cv = np.asarray(res.conditional_volatility)
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(hs['日期'].values[1:], cv, color='tab:blue', lw=0.7)
ax.axhline(lr_vol, color='red', ls='--', lw=1, label=f'长期波动率={lr_vol:.3f}%')
ax.set_title('沪深300日对数收益率 GARCH(1,1) 条件波动率（%）')
ax.set_ylabel('条件波动率(%)'); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, '条件波动率图.png'), dpi=150)
plt.close(fig)
print('\n已输出: 参数估计表.csv, 诊断检验表.csv, 波动率预测表.csv, 条件波动率图.png')
