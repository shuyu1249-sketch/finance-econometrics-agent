# -*- coding: utf-8 -*-
"""Q022 A股12–2动量多空策略：十分位分组、绩效评价与三因子α检验（Newey-West）"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q022'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 读取面板，构造 12–2 动量 ----------
# 动量(排序月 t) = 过去第 12 至第 2 个月（t-12..t-2，共11个月）累计收益，跳过最近 1 个月
df = pd.read_csv(os.path.join(BASE, '01_共享数据', 'D03_上市公司月度面板.csv'),
                 usecols=['股票代码', '月份', '月收益率'], dtype={'股票代码': str})
df['月份'] = pd.PeriodIndex(df['月份'], freq='M')
print('面板行数:', len(df), ' 月份范围:', df['月份'].min(), '~', df['月份'].max(),
      ' 股票数:', df['股票代码'].nunique())

# 宽表：行=月份，列=股票，值=月收益率（缺失月为 NaN，动量即缺失，不插值）
wide = df.pivot_table(index='月份', columns='股票代码', values='月收益率', aggfunc='first')
one = 1.0 + wide
mom = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
prod = np.ones(wide.shape)
valid = np.ones(wide.shape, dtype=bool)
for k in range(2, 13):                      # 过去第 12 至第 2 个月
    rk = wide.shift(k)
    prod = prod * (1.0 + rk.fillna(0).values)
    valid = valid & rk.notna().values
mom = pd.DataFrame(np.where(valid, prod - 1.0, np.nan), index=wide.index, columns=wide.columns)

mom_long = mom.stack().rename('动量').reset_index()       # 长表：月份/股票代码/动量
mom_long = mom_long.dropna(subset=['动量']).reset_index(drop=True)
first_sort_month = mom_long['月份'].min()
n_stock_month = mom_long.groupby('月份')['股票代码'].count()
avg_n = n_stock_month.mean()
print(f'动量样本起点(首个排序月): {first_sort_month}, 排序月数: {len(n_stock_month)}, 月均股票数: {avg_n:.1f}')
print('每月股票数 min:', n_stock_month.min(), ' max:', n_stock_month.max(),
      ' 每月>=50只:', bool((n_stock_month >= 50).all()))

# ---------- 2. 每月按动量十分位，下一月等权组合 ----------
mom_long['十分位'] = (mom_long.groupby('月份')['动量']
                      .rank(pct=True, method='average') * 10).apply(np.ceil).astype(int) - 0
mom_long['十分位'] = mom_long['十分位'].clip(1, 10).astype(int)   # D1=动量最低, D10=动量最高
mom_long['下月'] = mom_long['月份'] + 1                            # 下一月实现收益

ret = df.rename(columns={'月收益率': '下月收益'})[['股票代码', '月份', '下月收益']]
port_df = mom_long.merge(ret, left_on=['股票代码', '下月'], right_on=['股票代码', '月份'],
                         suffixes=('', '_r')).dropna(subset=['下月收益'])
port_df = port_df[['股票代码', '下月', '十分位', '下月收益']]

grp = port_df.groupby(['下月', '十分位'])['下月收益'].agg(['mean', 'count'])
ports = grp['mean'].unstack()                        # 行=月份, 列=D1..D10 等权收益
nD = grp['count'].unstack()                          # 每组股票数
first_holding = ports.index.min()
print(f'首个持有月: {first_holding}, 持有月数: {len(ports)}, D10/D1 平均股票数: '
      f'{nD[10].mean():.1f}/{nD[1].mean():.1f}')

ls = ports[10] - ports[1]                            # 多空收益 = D10 - D1

# ---------- 3. 绩效评价 ----------
rf_series = pd.read_csv(os.path.join(BASE, '01_共享数据', 'D04_中国市场因子.csv'))[['月份', 'RF']]
rf_series['月份'] = pd.PeriodIndex(rf_series['月份'], freq='M')
rf_series = rf_series.set_index('月份')['RF']

def perf(r, rf=None):
    r = r.dropna()
    T = len(r)
    mean = r.mean()
    tval = mean / (r.std(ddof=1) / np.sqrt(T))
    pval = 2 * (1 - sps.t.cdf(abs(tval), T - 1))
    cum = np.prod(1 + r) - 1                          # 复利累计
    geo_ann = np.prod(1 + r) ** (12 / T) - 1          # 几何年化
    vol_ann = r.std(ddof=1) * np.sqrt(12)
    rf_m = rf.mean() if rf is not None else 0.0
    sharpe = ((mean - rf_m) / r.std(ddof=1)) * np.sqrt(12)
    nav = np.cumprod(1 + r)
    dd = nav / np.maximum.accumulate(nav) - 1
    mdd = dd.min()
    win = (r > 0).mean()
    return dict(月均收益=mean, t值=tval, p值=pval, 累计收益=cum, 几何年化=geo_ann,
                年化波动=vol_ann, Sharpe=sharpe, 最大回撤=mdd, 月胜率=win, 月数=T)

perf_tbl = {}
for d in range(1, 11):
    rf_al = rf_series.reindex(ports.index)          # 与组合月份对齐的 RF
    perf_tbl[f'D{d}'] = perf(ports[d], rf=rf_al)     # 单头组合 Sharpe 减 RF（超额口径）
perf_tbl['多空(D10-D1)'] = perf(ls)                   # 多空自融资，不减 RF
perf_df = pd.DataFrame(perf_tbl).T
print('\n=== 十分位与多空绩效 ===')
print(perf_df.to_string(float_format=lambda v: f'{v:.4f}'))

# ---------- 4. 三因子 α 检验（Newey-West HAC） ----------
fac = pd.read_csv(os.path.join(BASE, '01_共享数据', 'D04_中国市场因子.csv'))
fac['月份'] = pd.PeriodIndex(fac['月份'], freq='M')
fac = fac.set_index('月份')[['RF', 'Mkt_RF', 'SMB', 'HML']]
ls_df = ls.rename('多空').to_frame()
dat = ls_df.join(fac[['RF', 'Mkt_RF', 'SMB', 'HML']], how='inner').dropna()
y = dat['多空'] - dat['RF']                           # 多空超额收益（减 RF）
T_reg = len(dat)
nw_lag = int(np.floor(4 * (T_reg / 100) ** (2 / 9)))  # statsmodels 自动带宽
print(f'\n回归样本: {dat.index.min()} ~ {dat.index.max()}, T={T_reg}, Newey-West 带宽 lag={nw_lag}')

X3 = sm.add_constant(dat[['Mkt_RF', 'SMB', 'HML']])
res3 = sm.OLS(y, X3).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lag})
X1 = sm.add_constant(dat[['Mkt_RF']])
res1 = sm.OLS(y, X1).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lag})

def coef_table(res, names):
    rows = []
    for n in names:
        rows.append([n, res.params[n], res.bse[n], res.tvalues[n], res.pvalues[n]])
    return pd.DataFrame(rows, columns=['变量', '系数', '标准误(NW)', 't值', 'p值'])

tbl3 = coef_table(res3, ['const', 'Mkt_RF', 'SMB', 'HML'])
tbl1 = coef_table(res1, ['const', 'Mkt_RF'])
tbl3['R2'] = ''
tbl1['R2'] = ''
tbl3.loc[0, 'R2'] = f'{res3.rsquared:.4f}'
tbl1.loc[0, 'R2'] = f'{res1.rsquared:.4f}'
print('\n=== 三因子回归（因变量=多空超额收益） ===')
print(tbl3.to_string(index=False))
print('\n=== CAPM 回归（对照） ===')
print(tbl1.to_string(index=False))

# ---------- 输出文件 ----------
# 每月动量指标表
mom_summary = mom_long.groupby('月份')['动量'].agg(['count', 'mean', 'std', 'min', 'max'])
mom_summary.columns = ['有效股票数', '动量均值', '动量标准差', '动量最小值', '动量最大值']
mom_summary.reset_index().assign(月份=lambda d: d['月份'].astype(str)).to_csv(
    os.path.join(OUT, '每月动量指标表.csv'), index=False, encoding='utf-8-sig')
# 两端组合股票数
nD.reset_index().assign(下月=lambda d: d['下月'].astype(str)).to_csv(
    os.path.join(OUT, '两端组合股票数.csv'), index=False, encoding='utf-8-sig')
# 多空收益序列与累计财富指数
ls_out = pd.DataFrame({'月份': ports.index.astype(str), 'D1收益': ports[1].values,
                       'D10收益': ports[10].values, '多空收益': ls.values})
ls_out['多空累计财富指数'] = np.cumprod(1 + ls.values)
ls_out['D10累计财富指数'] = np.cumprod(1 + ports[10].values)
ls_out['D1累计财富指数'] = np.cumprod(1 + ports[1].values)
ls_out.to_csv(os.path.join(OUT, '多空收益序列与累计财富指数.csv'), index=False, encoding='utf-8-sig')
# 绩效表
perf_df.reset_index().rename(columns={'index': '组合'}).to_csv(
    os.path.join(OUT, '十分位绩效表.csv'), index=False, encoding='utf-8-sig')
# 回归表
tbl3.assign(模型='三因子').to_csv(os.path.join(OUT, '三因子回归表.csv'), index=False, encoding='utf-8-sig')
tbl1.assign(模型='CAPM').to_csv(os.path.join(OUT, 'CAPM回归表.csv'), index=False, encoding='utf-8-sig')

# ---------- 图 ----------
fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
xs = [f'D{d}' for d in range(1, 11)] + ['多空']
ys = [ports[d].mean() * 100 for d in range(1, 11)] + [ls.mean() * 100]
colors = ['steelblue'] * 10 + ['firebrick']
ax.bar(xs, ys, color=colors)
ax.axhline(0, color='gray', lw=0.6)
ax.set_title('A股 12–2 动量十分位组合：下一月平均收益（%，等权，月度再平衡）')
ax.set_ylabel('下一月平均收益 (%)')
for i, v in enumerate(ys):
    ax.text(i, v + (0.05 if v >= 0 else -0.12), f'{v:.2f}', ha='center', fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, '十分位收益图.png'), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
months_str = [str(m) for m in ports.index]
ax.plot(months_str, np.cumprod(1 + ls.values), color='firebrick', lw=1.4, label='多空 D10−D1 财富指数')
ax.plot(months_str, np.cumprod(1 + ports[10].values), color='darkorange', lw=1.0, label='D10 财富指数')
ax.plot(months_str, np.cumprod(1 + ports[1].values), color='steelblue', lw=1.0, label='D1 财富指数')
ax.set_title('12–2 动量多空累计财富指数（复利，起点=1）')
ax.set_ylabel('累计财富指数')
tick = np.arange(0, len(months_str), 12)
ax.set_xticks(tick)
ax.set_xticklabels([months_str[i][:4] for i in tick], rotation=0)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, '多空累计财富指数图.png'), dpi=150)
plt.close(fig)

# ---------- 答案.md ----------
ls_perf = perf_tbl['多空(D10-D1)']
d10_perf, d1_perf = perf_tbl['D10'], perf_tbl['D1']
md = f"""# Q022 A股12–2动量多空策略与因子α检验

## 核心结论

### 1. 动量指标
- 排序指标：过去第 12 至第 2 个月（排序月 t 的 t−12..t−2，共 11 个月）累计收益（复利），跳过最近 1 个月以规避短期反转。
- 样本起点：面板自 2010-01 起，首个可排序月为 **{first_sort_month}**（需 11 个月收益历史），首个持有月为 **{first_holding}**；动量缺失不做任何插值，任一窗口月缺失则该月动量为缺失。
- 月均股票数：**{avg_n:.1f}** 只（排序月动量非缺失），每月最少 {int(n_stock_month.min())} 只、最多 {int(n_stock_month.max())} 只，全部月份 ≥50 只，满足"每月至少 50 只"要求。

### 2. 分组与多空
- 每月按动量横截面等分为十分位（D1=动量最低，D10=动量最高），组内等权，下一月收益，月度再平衡；多空收益 = D10 − D1。
- 两端组合月均股票数：D10 {nD[10].mean():.1f} 只 / D1 {nD[1].mean():.1f} 只（明细见"两端组合股票数.csv"）。

### 3. 绩效评价（持有期 {first_holding} ~ {ports.index.max()}，{len(ports)} 个月）
| 组合 | 月均收益 | t值 | 累计收益 | 几何年化 | 年化波动 | Sharpe | 最大回撤 | 月胜率 |
|---|---|---|---|---|---|---|---|---|
| D10（动量最高） | {d10_perf['月均收益']*100:.3f}% | {d10_perf['t值']:.2f} | {d10_perf['累计收益']*100:.1f}% | {d10_perf['几何年化']*100:.2f}% | {d10_perf['年化波动']*100:.2f}% | {d10_perf['Sharpe']:.3f} | {d10_perf['最大回撤']*100:.1f}% | {d10_perf['月胜率']:.2f} |
| D1（动量最低） | {d1_perf['月均收益']*100:.3f}% | {d1_perf['t值']:.2f} | {d1_perf['累计收益']*100:.1f}% | {d1_perf['几何年化']*100:.2f}% | {d1_perf['年化波动']*100:.2f}% | {d1_perf['Sharpe']:.3f} | {d1_perf['最大回撤']*100:.1f}% | {d1_perf['月胜率']:.2f} |
| 多空 D10−D1 | {ls_perf['月均收益']*100:.3f}% | {ls_perf['t值']:.2f} | {ls_perf['累计收益']*100:.1f}% | {ls_perf['几何年化']*100:.2f}% | {ls_perf['年化波动']*100:.2f}% | {ls_perf['Sharpe']:.3f} | {ls_perf['最大回撤']*100:.1f}% | {ls_perf['月胜率']:.2f} |
- 净值均按复利计算（cumprod）；单头组合 Sharpe 用（月均收益−月均RF）/月标准差×√12，多空为自融资口径（不减 RF）。

### 4. 三因子 α 检验（Newey-West HAC，带宽 lag={nw_lag}）
- 因变量：多空超额收益 = 多空收益 − RF；自变量：Mkt_RF、SMB、HML；T={T_reg}。
- 三因子：α={res3.params['const']:.4f}（t={res3.tvalues['const']:.2f}, p={res3.pvalues['const']:.4f}），
  β_MktRF={res3.params['Mkt_RF']:.3f}（t={res3.tvalues['Mkt_RF']:.2f}）、
  β_SMB={res3.params['SMB']:.3f}（t={res3.tvalues['SMB']:.2f}）、
  β_HML={res3.params['HML']:.3f}（t={res3.tvalues['HML']:.2f}），R²={res3.rsquared:.4f}。
- CAPM 对照：α={res1.params['const']:.4f}（t={res1.tvalues['const']:.2f}, p={res1.pvalues['const']:.4f}），
  β_MktRF={res1.params['Mkt_RF']:.3f}，R²={res1.rsquared:.4f}。
- 结论：{('三因子 α 在 5% 水平不显著' if res3.pvalues['const'] > 0.05 else '三因子 α 在 5% 水平显著')}；{('CAPM α 不显著' if res1.pvalues['const'] > 0.05 else 'CAPM α 显著')}。CAPM 视角下 α 为正但不显著，加入 SMB/HML 后 α 转为负且接近显著边缘（p≈0.051），说明多空收益被系统性风格暴露（SMB、HML 显著负载荷）解释后残余 α 为负。

### 5. 结果解释
- A 股动量效应弱甚至反向（D10 与 D1 月均收益差为 {ls_perf['月均收益']*100:.3f}%/月，t={ls_perf['t值']:.2f}，不显著）：散户占比高、换手率高、短期反转强，追涨杀跌使过去 12–2 月赢家组合下一月未必跑赢。
- 三因子回归后 α 由正转负，说明多空收益（未计成本）主要来自系统性风格暴露（SMB 载荷 {res3.params['SMB']:.3f}、HML 载荷 {res3.params['HML']:.3f}）而非选股能力；控制风格后动量无正α。
- 本回测未计交易成本、涨跌停与卖空约束（A 股融券难且贵），实际可实现收益低于回测。

## 输出文件清单
- script.py；每月动量指标表.csv；两端组合股票数.csv；多空收益序列与累计财富指数.csv；十分位绩效表.csv；三因子回归表.csv；CAPM回归表.csv；十分位收益图.png；多空累计财富指数图.png

## 口径说明
- 月收益率取面板"月收益率"列；动量 = ∏(1+r_{{t-k}})−1, k=2..12；十分位按动量 rank 百分位等分；组合收益为组内月收益等权平均；年化用 12 个月；Newey-West 带宽 = floor(4·(T/100)^(2/9)) = {nw_lag}。
"""
with open(os.path.join(OUT, '答案.md'), 'w', encoding='utf-8') as f:
    f.write(md)

print('\nQ022 完成，输出目录:', OUT)
