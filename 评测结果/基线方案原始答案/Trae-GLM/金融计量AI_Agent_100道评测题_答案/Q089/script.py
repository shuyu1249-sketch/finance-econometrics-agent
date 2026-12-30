# -*- coding: utf-8 -*-
# Q089 国债期限利差的统计特征
# 口径：期限利差=10年期国债收益率-1年期国债收益率（百分点，%）；倒挂判定：利差<0；
#       主要倒挂时段：连续倒挂交易日构成的区间（按日期连续段划分，段间以非倒挂日分隔）
import pandas as pd
import numpy as np

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q089_国债期限利差的统计特征'

c = pd.read_csv(D + r'\Q089_国债收益率曲线.csv', encoding='utf-8-sig', dtype=str)
c['日期'] = pd.to_datetime(c['日期'])
c['收益率_1年'] = pd.to_numeric(c['收益率_1年'])
c['收益率_10年'] = pd.to_numeric(c['收益率_10年'])
c = c.sort_values('日期').reset_index(drop=True)

sp = c['收益率_10年'] - c['收益率_1年']
n = len(sp)

print(f'样本交易日数：{n}（{c["日期"].min().date()} 至 {c["日期"].max().date()}）')
print(f'期限利差均值：{sp.mean():.6f} 个百分点')
print(f'期限利差标准差：{sp.std(ddof=1):.6f} 个百分点')
print(f'期限利差最小值：{sp.min():.6f}（日期 {c.loc[sp.idxmin(), "日期"].date()}）')
print(f'期限利差最大值：{sp.max():.6f}（日期 {c.loc[sp.idxmax(), "日期"].date()}）')
print(f'利差中位数：{sp.median():.6f} 个百分点')
print()

inv = sp < 0
n_inv = int(inv.sum())
print(f'倒挂交易日数（利差<0）：{n_inv}')
print(f'倒挂交易日占比：{n_inv / n:.6f}（约{n_inv / n * 100:.2f}%）')
print()

# 连续倒挂时段
periods = []
start = None
for i in range(n):
    if inv.iloc[i]:
        if start is None:
            start = i
    else:
        if start is not None:
            periods.append((start, i - 1))
            start = None
if start is not None:
    periods.append((start, n - 1))

print(f'连续倒挂时段数：{len(periods)}')
print('主要倒挂时段（起止日期、交易日数、时段内最小利差）：')
for a, b in periods:
    d1, d2 = c.loc[a, '日期'].date(), c.loc[b, '日期'].date()
    days = b - a + 1
    mn = sp.iloc[a:b + 1].min()
    print(f'  {d1} 至 {d2}：{days}个交易日，时段内最小利差 {mn:.4f} 个百分点')
print()

# 按自然年统计倒挂情况
c['year'] = c['日期'].dt.year
c['spread'] = sp
yr = c.groupby('year').agg(inv_days=('spread', lambda s: int((s < 0).sum())), days=('spread', 'size'),
                           mean_spread=('spread', 'mean'))
print('各年度倒挂交易日数与年度平均利差（个百分点）：')
print(yr.round(4).to_string())
