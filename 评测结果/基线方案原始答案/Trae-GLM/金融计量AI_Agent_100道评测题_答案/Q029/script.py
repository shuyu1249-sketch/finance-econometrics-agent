# -*- coding: utf-8 -*-
"""Q029 沪深300下行风险绩效评价
数据：D02_沪深300日度收益_2016_2025.csv（000300，2016-01-04~2025-12-31，日收益率）
年化因子：252 个交易日。MAR=0。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

import os
import numpy as np
import pandas as pd

DATA = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D02_沪深300日度收益_2016_2025.csv'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q029'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 样本与收益 ----------
df = pd.read_csv(DATA, dtype={'代码': str}, encoding='utf-8-sig')
hs = df[df['代码'] == '000300'].copy()
hs['日期'] = pd.to_datetime(hs['日期'])
hs = hs.sort_values('日期').reset_index(drop=True)
hs = hs[(hs['日期'] >= '2016-01-04') & (hs['日期'] <= '2025-12-31')]
r = hs['日收益率'].astype(float).values
dates = hs['日期'].values
N = len(r)
print(f'样本期 {hs["日期"].min().date()} ~ {hs["日期"].max().date()}, 样本量 N = {N}, 缺失 = {hs["日收益率"].isna().sum()}')

cum_ret = float(np.prod(1 + r) - 1)                      # 累计收益
geo_ann = float((1 + cum_ret) ** (252 / N) - 1)          # 几何年化收益
ann_vol = float(np.std(r, ddof=1) * np.sqrt(252))        # 年化波动（日std×√252）
mean_d = float(np.mean(r))
print(f'累计收益 = {cum_ret:.6f} ({cum_ret*100:.4f}%); 几何年化 = {geo_ann:.6f} ({geo_ann*100:.4f}%)')
print(f'日均值 = {mean_d:.6f}; 年化波动 = {ann_vol:.6f} ({ann_vol*100:.4f}%)')

# ---------- 2. 下行风险（MAR=0） ----------
MAR = 0.0
short = np.minimum(r - MAR, 0.0)
DD = float(np.sqrt(np.mean(short ** 2)))                 # 日度下行偏差
ann_dd = float(DD * np.sqrt(252))                        # 年化下行偏差
sortino = float(mean_d * 252 / ann_dd)
print(f'日度下行偏差 DD = {DD:.6f}; 年化下行偏差 = {ann_dd:.6f} ({ann_dd*100:.4f}%)')
print(f'Sortino = {sortino:.6f}')

# ---------- 3. 回撤与 Calmar ----------
W = np.cumprod(1 + r)                                    # 财富指数（期初=1）
peak = np.maximum.accumulate(W)
dd_series = 1 - W / peak                                 # 各日回撤
mdd_i = int(np.argmax(dd_series))                         # 最大回撤结束（谷底）
mdd = float(dd_series[mdd_i])
peak_i = int(np.argmax(W[:mdd_i + 1]))                    # 对应前期高点（峰顶）
# 峰顶日期 = 谷底之前最后一个创新高的日期（即 mdd_i 前最后一个 dd_series==0）
pre_peak = np.where(dd_series[:mdd_i + 1] == 0)[0][-1]
mdd_start = dates[pre_peak]
mdd_end = dates[mdd_i]
# 是否在样本末仍未修复
recovered = np.where(dd_series[mdd_i:] == 0)[0]
recover_date = dates[mdd_i + recovered[0]] if len(recovered) > 0 else None
print(f'最大回撤 MDD = {mdd:.6f} ({mdd*100:.4f}%), 开始(峰顶) {pd.Timestamp(mdd_start).date()} '
      f'→ 结束(谷底) {pd.Timestamp(mdd_end).date()}'
      + (f'，其后于 {pd.Timestamp(recover_date).date()} 修复' if recover_date is not None else '，样本期末仍未修复'))

# 最长水下持续交易日数：财富指数连续低于前期高点的交易日数
underwater = W < peak                                     # 当日处于水下
runs, cur = [], 0
for u in underwater:
    cur = cur + 1 if u else 0
    runs.append(cur)
runs = np.array(runs)
longest = int(runs.max())
long_end = int(np.argmax(runs))
long_start = long_end - longest + 1
# 该水下期对应的峰顶日期（前一个高点）
lp_peak = np.where(~underwater[:long_start])[0][-1] if long_start > 0 else None
lp_peak_date = dates[lp_peak] if lp_peak is not None else dates[0]
# 水下期结束方式：仍在水下(期末) 或 已回到前高
lu_end_rec = (not underwater[long_end]) if long_end < len(underwater) - 1 else None
print(f'最长水下持续交易日数 = {longest} 个交易日（{pd.Timestamp(lp_peak_date).date()} 峰顶后 '
      f'{pd.Timestamp(dates[long_start]).date()} 起处于水下，'
      + ('样本期末仍未回到前高' if underwater[-1] else f'{pd.Timestamp(dates[long_end+1]).date()} 修复'
         if long_end + 1 < N and not underwater[long_end + 1] else '其后修复') + '）')

calmar = float(geo_ann / abs(mdd))
print(f'Calmar = {calmar:.6f}')

# ---------- 4. 夏普与对比 ----------
sharpe = float(mean_d * 252 / ann_vol)                   # rf=0
print(f'夏普比率(rf=0) = {sharpe:.6f}; Sortino = {sortino:.6f}; 差异: Sortino/Sharpe = {sortino/sharpe:.4f}')

metrics = pd.DataFrame([
    {'指标': '样本量(交易日)', '数值': N, '口径/单位': '2016-01-04~2025-12-31日收益率'},
    {'指标': '累计收益', '数值': cum_ret, '口径/单位': 'prod(1+r)-1，小数'},
    {'指标': '几何年化收益', '数值': geo_ann, '口径/单位': '(1+累计)^(252/N)-1，小数'},
    {'指标': '年化波动率', '数值': ann_vol, '口径/单位': '日std(ddof=1)×√252，小数'},
    {'指标': '日平均收益', '数值': mean_d, '口径/单位': '小数'},
    {'指标': '日度下行偏差DD(MAR=0)', '数值': DD, '口径/单位': 'sqrt(mean(min(r,0)^2))'},
    {'指标': '年化下行偏差', '数值': ann_dd, '口径/单位': 'DD×√252，小数'},
    {'指标': 'Sortino比率', '数值': sortino, '口径/单位': '日均×252÷年化下行偏差，rf=0同口径'},
    {'指标': '最大回撤MDD', '数值': mdd, '口径/单位': '财富指数相对前期高点，小数'},
    {'指标': '最大回撤开始日(峰顶)', '数值': str(pd.Timestamp(mdd_start).date()), '口径/单位': '日期'},
    {'指标': '最大回撤结束日(谷底)', '数值': str(pd.Timestamp(mdd_end).date()), '口径/单位': '日期'},
    {'指标': '最长水下持续交易日数', '数值': longest, '口径/单位': '连续低于前期高点的交易日数'},
    {'指标': 'Calmar比率', '数值': calmar, '口径/单位': '几何年化÷|MDD|'},
    {'指标': '夏普比率(rf=0)', '数值': sharpe, '口径/单位': '日均×252÷年化波动'},
])
metrics.to_csv(os.path.join(OUT, '绩效指标表.csv'), index=False, encoding='utf-8-sig')
print('\n===== 绩效指标表 =====')
print(metrics.to_string(index=False))

# ---------- 财富指数与回撤图 ----------
fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
axes[0].plot(hs['日期'], W, color='tab:blue', lw=1.2)
axes[0].set_title('沪深300财富指数（期初=1，2016-01-04~2025-12-31）')
axes[0].set_ylabel('财富指数'); axes[0].grid(alpha=0.3)
axes[1].fill_between(hs['日期'], -dd_series * 100, 0, color='tab:red', alpha=0.6)
axes[1].set_title('回撤曲线（%，阴影为水下深度）')
axes[1].set_ylabel('回撤(%)'); axes[1].grid(alpha=0.3)
ann = (f'MDD={mdd*100:.2f}%\n{pd.Timestamp(mdd_start).date()}→{pd.Timestamp(mdd_end).date()}'
       f'\n最长水下{longest}日')
axes[1].annotate(ann, xy=(hs['日期'].iloc[mdd_i], -mdd * 100),
                 xytext=(hs['日期'].iloc[mdd_i], -mdd * 100 - 8),
                 fontsize=9, ha='center',
                 arrowprops=dict(arrowstyle='->', lw=0.8))
fig.tight_layout()
fig.savefig(os.path.join(OUT, '财富指数与回撤图.png'), dpi=150)
plt.close(fig)
print('已输出: 绩效指标表.csv, 财富指数与回撤图.png')
