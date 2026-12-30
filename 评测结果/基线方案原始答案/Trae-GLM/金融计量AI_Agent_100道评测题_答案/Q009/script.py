# -*- coding: utf-8 -*-
"""Q009 ETF 跟踪误差与跟踪偏离度
数据：02_题目数据/Q009_ETF跟踪误差与跟踪偏离度/D02_ETF及指数日度收益_跟踪误差.csv
配对：
  510050 华夏上证50ETF  ↔ 000016 上证50指数（代码 16）
  510300 华泰柏瑞沪深300ETF ↔ 000300 沪深300指数（代码 300）
  510500 南方中证500ETF  ↔ 000905 中证500指数（代码 905）
样本期：2014-01-02 ~ 2025-12-31；只保留双方同时有有效收益的交易日（首日缺失不填 0）
口径：active = r_ETF − r_index；TE = std(active, ddof=1)×√252；跟踪回归 OLS（α、β 按日频不年化）
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q009'
D0, D1 = '2014-01-02', '2025-12-31'

PAIRS = [
    ('510050', '000016', '510050↔上证50(000016)'),
    ('510300', '000300', '510300↔沪深300(000300)'),
    ('510500', '000905', '510500↔中证500(000905)'),
]

# ---------- 1. 读取与配对 ----------
df = pd.read_csv(ROOT + r'\02_题目数据\Q009_ETF跟踪误差与跟踪偏离度\D02_ETF及指数日度收益_跟踪误差.csv',
                 usecols=['日期', '代码', '日收益率'], dtype={'代码': str}, encoding='utf-8-sig')
df['日期'] = pd.to_datetime(df['日期'])
df = df[(df['日期'] >= D0) & (df['日期'] <= D1)]
print(f'样本期 {D0} ~ {D1}：文件内记录 {len(df)} 条')

rows, plots = [], {}
for etf, index, label in PAIRS:
    e = df[df['代码'] == etf][['日期', '日收益率']].rename(columns={'日收益率': 'r_ETF'})
    i = df[df['代码'] == index][['日期', '日收益率']].rename(columns={'日收益率': 'r_index'})
    m = e.merge(i, on='日期', how='inner')
    n_raw = len(m)
    m = m.dropna(subset=['r_ETF', 'r_index']).sort_values('日期').reset_index(drop=True)  # 双方有效；首日缺失剔除
    active = m['r_ETF'] - m['r_index']
    n = len(m)
    plots[label] = m.assign(active=active)

    # ---------- 2. 日跟踪偏离统计与 t 检验 ----------
    mean_bp = active.mean() / 1e-4                     # 1 bp = 0.0001
    sd = active.std(ddof=1)
    te = sd * np.sqrt(252)
    tstat = active.mean() / (sd / np.sqrt(n))
    pval = 2 * stats.t.sf(abs(tstat), n - 1)

    # ---------- 3. 跟踪回归（OLS，日频不年化） ----------
    X = sm.add_constant(m['r_index'].values)
    res = sm.OLS(m['r_ETF'].values, X).fit()
    alpha, beta = res.params
    se_beta = res.bse[1]
    r2 = res.rsquared
    resid_sd = np.sqrt(res.mse_resid)

    rows.append(dict(配对=label, 有效样本数=n, 剔除首日等缺失=n_raw - n,
                     平均日跟踪偏离_bp=mean_bp, 跟踪偏离标准差=sd, 年化跟踪误差TE=te,
                     t统计量=tstat, t检验p值=pval,
                     回归α=alpha, 回归β=beta, β标准误=se_beta, R2=r2,
                     残差标准差=resid_sd))
    print(f'\n[{label}] 有效共同交易日 {n}（inner 匹配 {n_raw}，剔除缺失 {n_raw - n}）')
    print(f'  平均日偏离 {mean_bp:+.4f} bp，标准差 {sd:.6f}，年化 TE {te:.6f}（{te*10000:.2f} bp）')
    print(f'  t 检验（H0: 均值=0，双侧）：t = {tstat:+.4f}，p = {pval:.4f}'
          f' → {"拒绝" if pval < 0.05 else "不能拒绝"} H0（5% 水平）')
    print(f'  跟踪回归：α = {alpha:+.6e}（{alpha*10000:+.4f} bp），β = {beta:.6f}（SE {se_beta:.6f}），'
          f'R² = {r2:.6f}，残差标准差 = {resid_sd:.6f}')

summ = pd.DataFrame(rows)

# ---------- 4. 横向比较 ----------
te_max = summ.loc[summ['年化跟踪误差TE'].idxmax()]
te_min = summ.loc[summ['年化跟踪误差TE'].idxmin()]
print(f'\n横向比较：年化 TE 最大 = {te_max["配对"]}（{te_max["年化跟踪误差TE"]:.6f}），'
      f'最小 = {te_min["配对"]}（{te_min["年化跟踪误差TE"]:.6f}）')
print(f'R² 排序：{summ.set_index("配对")["R2"].sort_values(ascending=False).round(6).to_dict()}')

# ---------- 5. 输出 ----------
summ.to_csv(OUT + r'\Q009_三组配对汇总表.csv', index=False, encoding='utf-8-sig')
# 日跟踪偏离明细（供复核）
det = pd.concat([p[['日期']].assign(配对=k, 日跟踪偏离=p['active'].values) for k, p in plots.items()])
det.to_csv(OUT + r'\Q009_日跟踪偏离明细.csv', index=False, encoding='utf-8-sig')
print('\n已输出 汇总表 / 日跟踪偏离明细 CSV')

# 日跟踪偏离走势图（三子图）
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for ax, (label, p) in zip(axes, plots.items()):
    ax.plot(p['日期'], p['active'], lw=0.6, color='tab:blue', alpha=0.75)
    ax.axhline(0, color='k', lw=0.7)
    ax.axhline(p['active'].mean(), color='tab:red', lw=1.2, ls='--',
               label=f'均值 {p["active"].mean()*10000:+.3f} bp')
    ax.set_ylabel('日跟踪偏离（小数）')
    ax.set_title(f'{label.replace("↔", "-")}：active = r_ETF − r_index', fontsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(alpha=0.3)
axes[-1].set_xlabel('日期')
fig.suptitle(f'Q009 三组 ETF 日跟踪偏离走势（{D0} ~ {D1}，仅双方同时有有效收益的交易日）', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT + r'\Q009_日跟踪偏离走势图.png', dpi=150)
plt.close(fig)
print('已输出 日跟踪偏离走势图 PNG')
print('\n===== Q009 计算完成 =====')
