# -*- coding: utf-8 -*-
"""Q007 总波动率与特质波动率估计
数据：
  01_共享数据/D01_A股日度行情.csv（个股日收益）
  01_共享数据/D02_ETF及指数日度收益.csv（沪深300指数 000300 日收益，作为市场收益）
口径要点：
  - 有效交易日 = 个股与指数当日均有有效收益（缺失不填 0）
  - 每月至少 15 个有效共同交易日，否则标记"样本不足"
  - 逐月 OLS：r_i = alpha + beta*r_m + eps（每月单独估计）
  - 总波动率 = 当月个股日收益样本标准差(ddof=1) × sqrt(252)（与回归一致的共同有效样本）
  - 特质波动率 = 残差标准差(自由度 n-2) × sqrt(252)
  - 年化因子 252 为题面规定（国际惯例每年约 252 个交易日）
说明：题面表述为"5 只个股"，D01 实际包含 8 只股票且数据质量标记全部为 0（干净），
      为完整可复现，对全部 8 只股票计算并在答案中说明。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q007'

# ---------- 1. 读取并匹配 ----------
stk = pd.read_csv(ROOT + r'\01_共享数据\D01_A股日度行情.csv',
                  usecols=['股票代码', '股票名称', '交易日期', '日收益率'],
                  dtype={'股票代码': str}, encoding='utf-8-sig')
idx = pd.read_csv(ROOT + r'\01_共享数据\D02_ETF及指数日度收益.csv',
                  usecols=['日期', '代码', '日收益率'], dtype={'代码': str}, encoding='utf-8-sig')
idx = idx[idx['代码'] == '000300'][['日期', '日收益率']].rename(
    columns={'日期': '交易日期', '日收益率': '市场收益'})
stk['交易日期'] = pd.to_datetime(stk['交易日期'])
idx['交易日期'] = pd.to_datetime(idx['交易日期'])

m = stk.merge(idx, on='交易日期', how='inner')
m = m[m['日收益率'].notna() & m['市场收益'].notna()].copy()   # 有效共同交易日
m['月份'] = m['交易日期'].dt.to_period('M')
name_map = stk[['股票代码', '股票名称']].drop_duplicates().set_index('股票代码')['股票名称'].to_dict()
codes = sorted(m['股票代码'].unique())
print(f'个股数：{len(codes)} 只（{codes}）；有效共同交易日 {m["交易日期"].nunique()} 天'
      f'（{m["交易日期"].min().date()} ~ {m["交易日期"].max().date()}）')

# ---------- 2. 逐月市场模型 OLS ----------
rows, resid_rows = [], []
for (cd, pm), g in m.groupby(['股票代码', '月份']):
    n = len(g)
    if n < 15:                                     # 每月至少 15 个有效共同交易日
        rows.append(dict(股票代码=cd, 月份=str(pm), 有效交易日数=n, 样本不足=1))
        continue
    X = sm.add_constant(g['市场收益'].values)
    res = sm.OLS(g['日收益率'].values, X).fit()
    a, b = res.params
    resid = res.resid
    for dt, ri, rm, e in zip(g['交易日期'], g['日收益率'], g['市场收益'], resid):
        resid_rows.append((cd, str(pm), pd.Timestamp(dt).date(), ri, rm, e))
    tot = g['日收益率'].std(ddof=1) * np.sqrt(252)          # 总波动率（年化）
    idio = np.sqrt(np.sum(resid ** 2) / (n - 2)) * np.sqrt(252)  # 特质波动率（自由度 n-2，年化）
    rows.append(dict(股票代码=cd, 月份=str(pm), 有效交易日数=n, 样本不足=0,
                     月度阿尔法α=a, 月度贝塔β=b, R2=res.rsquared,
                     年化总波动率=tot, 年化特质波动率=idio,
                     特质波动率占比=idio / tot if tot > 0 else np.nan,
                     残差月标准差=np.sqrt(np.sum(resid ** 2) / (n - 2))))
panel = pd.DataFrame(rows)
panel['股票名称'] = panel['股票代码'].map(name_map)
n_insuf = int(panel['样本不足'].sum())
print(f'股票-月份面板 {len(panel)} 行（{len(codes)} 只 × {panel["月份"].nunique()} 月），样本不足月份数：{n_insuf}')
if n_insuf:
    print(panel[panel['样本不足'] == 1][['股票代码', '月份', '有效交易日数']].to_string(index=False))

# ---------- 3. 分股票汇总 ----------
summ = panel[panel['样本不足'] == 0].groupby(['股票代码', '股票名称']).agg(
    可用月份数=('月份', 'count'),
    平均有效交易日数=('有效交易日数', 'mean'),
    平均年化总波动率=('年化总波动率', 'mean'),
    平均年化特质波动率=('年化特质波动率', 'mean'),
    平均特质波动率占比=('特质波动率占比', 'mean'),
    平均月度贝塔=('月度贝塔β', 'mean'),
    贝塔月度标准差=('月度贝塔β', 'std')).reset_index()
summ['平均系统性波动率'] = np.sqrt(np.maximum(
    summ['平均年化总波动率'] ** 2 - summ['平均年化特质波动率'] ** 2, 0))
print('\n分股票汇总：')
print(summ.to_string(index=False,
      formatters={c: (lambda v: f'{v:.4f}') for c in summ.columns if summ[c].dtype == float}))
mx = summ.loc[summ['平均年化总波动率'].idxmax()]
mn = summ.loc[summ['平均年化总波动率'].idxmin()]
print(f'\n横截面差异：总波动率最高 {mx["股票名称"]}（{mx["平均年化总波动率"]:.4f}），'
      f'最低 {mn["股票名称"]}（{mn["平均年化总波动率"]:.4f}）')

# 短窗口 beta 噪声证据：beta 的月度标准差 / beta 均值
b_ns = panel[panel['样本不足'] == 0].dropna(subset=['月度贝塔β'])
se_demo = b_ns.groupby('股票代码')['月度贝塔β'].std()
print('短窗口 β 估计噪声（逐月 β 的月度标准差，8 只股票）：')
print(se_demo.round(4).to_string())

# ---------- 4. 输出 ----------
panel_out = panel[['股票代码', '股票名称', '月份', '有效交易日数', '样本不足',
                   '月度阿尔法α', '月度贝塔β', 'R2', '年化总波动率', '年化特质波动率',
                   '特质波动率占比', '残差月标准差']]
panel_out.to_csv(OUT + r'\Q007_股票月份波动率面板.csv', index=False, encoding='utf-8-sig')
summ.to_csv(OUT + r'\Q007_分股票汇总.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(resid_rows, columns=['股票代码', '月份', '交易日期', '个股日收益', '市场日收益', '市场模型残差']
             ).to_csv(OUT + r'\Q007_逐日残差.csv', index=False, encoding='utf-8-sig')
print('\n已输出 波动率面板 / 分股票汇总 / 逐日残差 CSV')

# 分股票面板结构说明表（每月有效天数、样本不足标记统计）
struct = panel.groupby('股票代码').agg(
    面板行数=('月份', 'count'), 可用月份=('样本本数' if False else '样本不足', lambda s: int((s == 0).sum())),
    样本不足月份=('样本不足', 'sum'),
    最少有效交易日=('有效交易日数', 'min'), 最多有效交易日=('有效交易日数', 'max')).reset_index()
struct.to_csv(OUT + r'\Q007_面板结构说明.csv', index=False, encoding='utf-8-sig')

# ---------- 5. 波动率走势图（分股票子图） ----------
fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
for ax, cd in zip(axes.ravel(), codes):
    d = panel[(panel['股票代码'] == cd) & (panel['样本不足'] == 0)].copy()
    d['dt'] = pd.PeriodIndex(d['月份'], freq='M').to_timestamp()
    ax.plot(d['dt'], d['年化总波动率'], lw=1.3, label='年化总波动率')
    ax.plot(d['dt'], d['年化特质波动率'], lw=1.3, label='年化特质波动率')
    ax.set_title(f'{cd} {name_map[cd]}', fontsize=11)
    ax.grid(alpha=0.3)
    ax.tick_params(axis='x', rotation=45, labelsize=8)
axes[0, 0].legend(fontsize=9)
fig.suptitle('Q007 分股票月度波动率走势（市场模型逐月估计，√252 年化；样本不足月份已剔除）', fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT + r'\Q007_波动率走势图.png', dpi=150)
plt.close(fig)
print('已输出 波动率走势图 PNG')
print('\n===== Q007 计算完成 =====')
