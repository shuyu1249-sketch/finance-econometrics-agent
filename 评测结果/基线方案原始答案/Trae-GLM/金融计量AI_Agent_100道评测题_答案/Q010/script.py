# -*- coding: utf-8 -*-
"""Q010 A股 CAPM 时间序列回归（600519 贵州茅台）
数据：
  01_共享数据/D03_上市公司月度面板.csv（600519 月收益率，usecols 只读所需列）
  01_共享数据/D04_中国市场因子.csv（Mkt_RF、RF，月度，小数）
模型：(R_i − R_f) = α + β·Mkt_RF + ε，OLS + Newey-West（滞后 4 期）标准误
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q010'

# ---------- 1. 样本与超额收益 ----------
stk = pd.read_csv(ROOT + r'\01_共享数据\D03_上市公司月度面板.csv',
                  usecols=['股票代码', '月份', '月收益率'], dtype={'股票代码': str},
                  encoding='utf-8-sig')
stk = stk[stk['股票代码'] == '600519'][['月份', '月收益率']]
fac = pd.read_csv(ROOT + r'\01_共享数据\D04_中国市场因子.csv', encoding='utf-8-sig')

stk['月份'] = stk['月份'].astype(str).str.slice(0, 7)
fac['月份'] = fac['月份'].astype(str).str.slice(0, 7)
d = stk.merge(fac[['月份', 'Mkt_RF', 'RF']], on='月份', how='inner')
d = d.dropna(subset=['月收益率', 'Mkt_RF', 'RF']).reset_index(drop=True)
d['超额收益'] = d['月收益率'] - d['RF']          # R_i − R_f，全部小数口径
print(f'600519 面板月份 {stk["月份"].min()} ~ {stk["月份"].max()}（{len(stk)} 行，'
      f'缺失收益 {stk["月收益率"].isna().sum()} 条，为 {stk[stk["月收益率"].isna()]["月份"].tolist()}）')
print(f'因子表月份 {fac["月份"].min()} ~ {fac["月份"].max()}（{len(fac)} 行）')
print(f'共同样本：{d["月份"].min()} ~ {d["月份"].max()}，n = {len(d)} 个月；'
      f'所有收益率均为小数口径（未乘 100）')

# ---------- 2. OLS + Newey-West(滞后4) ----------
X = sm.add_constant(d['Mkt_RF'].values)            # [const, Mkt_RF]
y = d['超额收益'].values
res_ols = sm.OLS(y, X).fit()
res = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 4})   # Newey-West 滞后 4 期
alpha, beta = res.params
se_a, se_b = res.bse
ci = res.conf_int(alpha=0.05)                      # 95% 置信区间
print('\n===== 回归结果（标准误：Newey-West HAC，滞后 4 期）=====')
print(f'α（截距）  = {alpha:+.6f}（月度），SE = {se_a:.6f}，t = {res.tvalues[0]:+.4f}，'
      f'p = {res.pvalues[0]:.6f}，95%CI = [{ci[0][0]:+.6f}, {ci[0][1]:+.6f}]')
print(f'β（Mkt_RF）= {beta:.6f}，SE = {se_b:.6f}，t = {res.tvalues[1]:+.4f}，'
      f'p = {res.pvalues[1]:.6f}，95%CI = [{ci[1][0]:+.6f}, {ci[1][1]:+.6f}]')
print(f'R² = {res_ols.rsquared:.6f}，调整 R² = {res_ols.rsquared_adj:.6f}，样本量 n = {int(res_ols.nobs)}')
print(f'（普通 OLS 标准误对照：α SE = {res_ols.bse[0]:.6f}，β SE = {res_ols.bse[1]:.6f}）')

# ---------- 3. Alpha 检验与经济量级 ----------
sig_a = res.pvalues[0] < 0.05
ann_arith = alpha * 12
ann_comp = (1 + alpha) ** 12 - 1
print(f'\nAlpha 检验（5% 水平）：p = {res.pvalues[0]:.6f} → '
      f'{"拒绝 H0（α 显著异于 0）" if sig_a else "不能拒绝 H0（α 与 0 无显著差异）"}')
print(f'α 经济量级：月度 {alpha*100:+.4f}%/月；'
      f'年化（算术，α×12）{ann_arith*100:+.4f}%/年；（复利 (1+α)^12−1）{ann_comp*100:+.4f}%/年')

# ---------- 4. 残差诊断（Ljung-Box） ----------
resid = pd.Series(res_ols.resid, index=pd.PeriodIndex(d['月份'], freq='M'))
lb = acorr_ljungbox(resid, lags=[4, 12], return_df=True)
print('\n残差 Ljung-Box 自相关诊断：')
for lag in [4, 12]:
    q, p = lb.loc[lag, 'lb_stat'], lb.loc[lag, 'lb_pvalue']
    print(f'  滞后 {lag} 期：Q = {q:.4f}，p = {p:.6f} → '
          f'{"存在自相关（拒绝白噪声）" if p < 0.05 else "无显著自相关（不能拒绝白噪声）"}')

# ---------- 5. 输出 ----------
regtab = pd.DataFrame([
    ('被解释变量', '600519 月超额收益 R_i − R_f（小数）'),
    ('解释变量', 'Mkt_RF（市场超额收益，小数）'),
    ('样本区间', f'{d["月份"].min()} ~ {d["月份"].max()}'),
    ('样本量 n', int(res_ols.nobs)),
    ('α（月度）', f'{alpha:.6f}'),
    ('α 的 NW 标准误', f'{se_a:.6f}'),
    ('α 的 t 值', f'{res.tvalues[0]:.4f}'),
    ('α 的 p 值', f'{res.pvalues[0]:.6f}'),
    ('α 95% 置信区间', f'[{ci[0][0]:.6f}, {ci[0][1]:.6f}]'),
    ('β（Mkt_RF）', f'{beta:.6f}'),
    ('β 的 NW 标准误', f'{se_b:.6f}'),
    ('β 的 t 值', f'{res.tvalues[1]:.4f}'),
    ('β 的 p 值', f'{res.pvalues[1]:.6f}'),
    ('β 95% 置信区间', f'[{ci[1][0]:.6f}, {ci[1][1]:.6f}]'),
    ('R²', f'{res_ols.rsquared:.6f}'),
    ('调整 R²', f'{res_ols.rsquared_adj:.6f}'),
    ('α 年化（算术 α×12）', f'{ann_arith:.6f}'),
    ('α 年化（复利）', f'{ann_comp:.6f}'),
    ('α 显著性（5%）', '显著异于 0' if sig_a else '不显著异于 0'),
    ('Ljung-Box Q(4)', f'{lb.loc[4, "lb_stat"]:.4f}（p={lb.loc[4, "lb_pvalue"]:.6f}）'),
    ('Ljung-Box Q(12)', f'{lb.loc[12, "lb_stat"]:.4f}（p={lb.loc[12, "lb_pvalue"]:.6f}）'),
    ('标准误类型', 'Newey-West HAC，滞后 4 期'),
], columns=['项目', '数值'])
regtab.to_csv(OUT + r'\Q010_回归结果表.csv', index=False, encoding='utf-8-sig')
d[['月份', '月收益率', 'RF', 'Mkt_RF', '超额收益']].assign(
    拟合值=res_ols.fittedvalues, 残差=res_ols.resid).to_csv(
    OUT + r'\Q010_样本与残差.csv', index=False, encoding='utf-8-sig')
print('\n已输出 回归结果表 / 样本与残差 CSV')

# ---------- 6. 残差图 ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ts = resid.index.to_timestamp()
ax1.plot(ts, resid.values, lw=1.0, color='tab:blue')
ax1.axhline(0, color='k', lw=0.8)
ax1.set_title('回归残差时间序列（600519 月超额收益 CAPM 回归）')
ax1.set_xlabel('月份')
ax1.set_ylabel('残差')
ax1.grid(alpha=0.3)
ax2.scatter(res_ols.fittedvalues, resid.values, s=14, alpha=0.7)
ax2.axhline(0, color='k', lw=0.8)
ax2.set_title('拟合值 — 残差图')
ax2.set_xlabel('拟合值')
ax2.set_ylabel('残差')
ax2.grid(alpha=0.3)
fig.suptitle(f'Q010 CAPM 回归残差诊断（n={int(res_ols.nobs)}，Newey-West 滞后 4 期标准误）', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT + r'\Q010_残差图.png', dpi=150)
plt.close(fig)
print('已输出 残差图 PNG')
print('\n===== Q010 计算完成 =====')
