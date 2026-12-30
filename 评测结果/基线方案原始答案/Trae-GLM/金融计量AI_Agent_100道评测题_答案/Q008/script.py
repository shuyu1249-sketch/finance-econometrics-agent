# -*- coding: utf-8 -*-
"""Q008 95% 历史模拟法 VaR（沪深300指数日收益率）
口径声明：
  - 标的：沪深300 指数（代码 000300）全部有效日收益率（D02_ETF及指数日度收益.csv）
  - 持有期：1 天；置信水平：95%；本金：100 万元
  - VaR = -q_{0.05}（收益率 5% 分位数，线性插值），"损失为正"表述
  - 回溯检验：实际收益 < -VaR 记为突破；正态法对照
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q008'
PRINCIPAL = 1_000_000.0          # 本金 100 万元
CONF = 0.95                       # 置信水平 95%

# ---------- 1. 样本 ----------
d = pd.read_csv(ROOT + r'\01_共享数据\D02_ETF及指数日度收益.csv',
                usecols=['日期', '代码', '日收益率'], dtype={'代码': str}, encoding='utf-8-sig')
idx = d[d['代码'] == '000300'].copy()
idx['日期'] = pd.to_datetime(idx['日期'])
idx = idx.sort_values('日期')
n_all = len(idx)
idx = idx[idx['日收益率'].notna()]                 # 剔除缺失（首日）
r = idx['日收益率'].to_numpy()
n = len(r)
print(f'000300 全部记录 {n_all} 条，剔除缺失后有效日收益 {n} 条'
      f'（{idx["日期"].min().date()} ~ {idx["日期"].max().date()}）')

# ---------- 2. 5% 分位数与 VaR（损失为正） ----------
q05 = np.quantile(r, 0.05, method='linear')        # 线性插值分位数
var_pct = -q05                                     # VaR（比例，正数）
var_amt = var_pct * PRINCIPAL                      # 金额
z = stats.norm.ppf(0.05)                           # -1.6449
print(f'\n5% 分位数 q05 = {q05:.6f}（{q05*100:.4f}%）')
print(f'95% VaR（1天）= -q05 = {var_pct:.6f}（{var_pct*100:.4f}%），'
      f'按 100 万元本金 = {var_amt:,.2f} 元')

# ---------- 3. 正态法对照 ----------
mu, sd = r.mean(), r.std(ddof=1)
var_norm_pct = -(mu + z * sd)                      # = 1.645*sd - mu
var_norm_amt = var_norm_pct * PRINCIPAL
print(f'样本均值 = {mu:.6f}，样本标准差(ddof=1) = {sd:.6f}')
print(f'正态法 VaR = -(mu + z0.05*sd) = {var_norm_pct:.6f}（{var_norm_pct*100:.4f}%），'
      f'金额 = {var_norm_amt:,.2f} 元')
print(f'历史模拟 - 正态法 差 = {var_pct - var_norm_pct:.6f}（比例）')

# ---------- 4. 回溯检验（全样本内） ----------
breach = int((r < -var_pct).sum())                 # 实际收益跌破 -VaR
rate = breach / n
bt = stats.binomtest(breach, n, 0.05, alternative='two-sided')
print(f'\n回溯检验：突破天数 = {breach}/{n}，突破率 = {rate:.6f}（{rate*100:.4f}%），'
      f'理论值 5%')
print(f'二项检验（H0: p=0.05，双侧）：p 值 = {bt.pvalue:.6f}')
# 抽样误差带（二项 95% 区间）
lo, hi = stats.binom.ppf([0.025, 0.975], n, 0.05) / n
print(f'5% 理论突破率的 95% 抽样波动带：[{lo:.4f}, {hi:.4f}]'
      f'（对应天数 {stats.binom.ppf(0.025, n, 0.05):.0f} ~ {stats.binom.ppf(0.975, n, 0.05):.0f}）')

# 偏度与超额峰度（厚尾证据）
sk, ku = stats.skew(r), stats.kurtosis(r)          # ku 为超额峰度
jb = stats.jarque_bera(r)
print(f'\n偏度 = {sk:.6f}，超额峰度 = {ku:.6f}，Jarque-Bera = {jb.statistic:.2f}（p={jb.pvalue:.3e}）')

# ---------- 5. 结果表 ----------
res = pd.DataFrame([
    ('样本', f'000300 沪深300 日收益率（{idx["日期"].min().date()} ~ {idx["日期"].max().date()}）'),
    ('有效样本数（天）', n),
    ('持有期 / 置信水平 / 本金', '1 天 / 95% / 1,000,000 元'),
    ('5% 分位数 q05（线性插值）', f'{q05:.6f}'),
    ('历史模拟 VaR（比例，损失为正）', f'{var_pct:.6f}'),
    ('历史模拟 VaR（金额，元）', f'{var_amt:,.2f}'),
    ('正态法 VaR（比例）', f'{var_norm_pct:.6f}'),
    ('正态法 VaR（金额，元）', f'{var_norm_amt:,.2f}'),
    ('历史模拟 − 正态法（比例）', f'{var_pct - var_norm_pct:.6f}'),
    ('回溯突破天数（r < −VaR）', breach),
    ('回溯突破率', f'{rate:.6f}'),
    ('理论突破率', 0.05),
    ('二项检验 p 值（双侧）', f'{bt.pvalue:.6f}'),
    ('5% 突破率 95% 抽样带', f'[{lo:.4f}, {hi:.4f}]'),
    ('样本均值 / 标准差', f'{mu:.6f} / {sd:.6f}'),
    ('偏度 / 超额峰度', f'{sk:.6f} / {ku:.6f}'),
], columns=['指标', '数值'])
res.to_csv(OUT + r'\Q008_VaR结果表.csv', index=False, encoding='utf-8-sig')
print('\n已输出 VaR 结果表 CSV')

# ---------- 6. 直方图（标注 5% 分位与 VaR 阈值） ----------
fig, ax = plt.subplots(figsize=(11, 6.5))
ax.hist(r, bins=80, density=True, alpha=0.65, color='tab:blue', label='日收益率分布')
xs = np.linspace(r.min(), r.max(), 500)
ax.plot(xs, stats.norm.pdf(xs, mu, sd), 'g--', lw=1.5, label=f'正态拟合（μ={mu:.4f}, σ={sd:.4f}）')
ax.axvline(q05, color='tab:orange', lw=2,
           label=f'5% 分位数 q05 = {q05:.4%}')
ax.axvline(-var_pct, color='red', lw=2, ls='-.',
           label=f'VaR 阈值 −VaR = −{var_pct:.4%}（损失为正口径 VaR={var_pct:.4%}，{var_amt:,.0f} 元）')
ax.axvline(-var_norm_pct, color='purple', lw=1.5, ls=':',
           label=f'正态法 VaR = {var_norm_pct:.4%}')
ax.set_xlabel('日收益率')
ax.set_ylabel('密度')
ax.set_title('Q008 沪深300 日收益率直方图与 95%/1 天 VaR（历史模拟 vs 正态法，本金 100 万元）')
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT + r'\Q008_收益率直方图_VaR.png', dpi=150)
plt.close(fig)
print('已输出 直方图 PNG')
print('\n===== Q008 计算完成 =====')
