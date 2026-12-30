# -*- coding: utf-8 -*-
# Q087 累计异常收益与事件窗显著性检验
# 口径：与Q086一致（市场模型，估计窗(-250,-11)），但事件窗为(-1,+1)共3个交易日；
#       CAR=事件窗内AR之和；平均CAR=各事件CAR等权平均；CAR标准误=跨事件CAR标准差/sqrt(N)；
#       t=平均CAR/标准误，df=N-1；检验H0：CAR=0，显著性水平5%
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats as st

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q087_累计异常收益与事件窗显著性检验'

div = pd.read_csv(D + r'\Q087_贵州茅台分红明细.csv', encoding='utf-8-sig', dtype=str)
div['除权除息日'] = pd.to_datetime(div['除权除息日'])

stk = pd.read_csv(D + r'\Q087_贵州茅台日收盘价.csv', encoding='utf-8-sig', dtype=str)
stk['日期'] = pd.to_datetime(stk['日期'])
stk['收盘价'] = pd.to_numeric(stk['收盘价'])
s = stk.set_index('日期')['收盘价'].dropna()
s = s[~s.index.duplicated()]

idx = pd.read_csv(D + r'\Q087_沪深300日收盘价.csv', encoding='utf-8-sig', dtype=str)
idx['日期'] = pd.to_datetime(idx['日期'])
idx['收盘价'] = pd.to_numeric(idx['收盘价'])
im = idx.set_index('日期')['收盘价'].dropna()
im = im[~im.index.duplicated()]

cal = im.index
posmap = {d: i for i, d in enumerate(cal)}
r_s = s.pct_change()
r_m = im.pct_change()

events = [d for d in div['除权除息日'] if d in posmap]
print(f'分红明细事件总数：{len(div)}；样本期内有日行情的事件日数量：{len(events)}')
print()

cars, ar0s = [], []
for ev in events:
    pos = posmap[ev]
    a, b = max(0, pos - 250), pos - 11
    est_idx = cal[a: b + 1]
    rse = r_s.reindex(est_idx).dropna()
    rme = r_m.reindex(est_idx).dropna()
    common = rse.index.intersection(rme.index)
    rse, rme = rse[common], rme[common]
    m = sm.OLS(rse, sm.add_constant(rme)).fit()
    alpha, beta = m.params.iloc[0], m.params.iloc[1]
    win = cal[pos - 1: pos + 1 + 1]             # 事件窗(-1,+1)，3个交易日
    rs_w, rm_w = r_s.reindex(win), r_m.reindex(win)
    ar = rs_w - (alpha + beta * rm_w)
    car = ar.dropna().sum()
    cars.append(car)
    ar0s.append(ar.iloc[1] if len(ar) > 1 else np.nan)   # 事件日AR(τ=0)

cars = np.array(cars)
N = len(cars)
mean_car = cars.mean()
sd_car = cars.std(ddof=1)
se = sd_car / np.sqrt(N)
t = mean_car / se
p = 2 * (1 - st.t.cdf(abs(t), df=N - 1))

print(f'事件日数量：{N}')
print(f'事件窗平均 CAR（(-1,+1)，3个交易日，各事件等权平均）：{mean_car:.6f}')
print(f'CAR 的标准差（跨事件）：{sd_car:.6f}')
print(f'CAR 的标准误（跨事件标准差/sqrt(N)）：{se:.6f}')
print(f'CAR 的 t 值：{t:.4f}（df={N - 1}）')
print(f'CAR 的 p 值：{p:.6f}')
print(f'5%水平显著性（H0：CAR=0）：{"拒绝H0，CAR显著非零" if p < 0.05 else "不能拒绝H0，CAR与0无显著差异"}')
print(f'CAR 为正的事件数：{(cars > 0).sum()}/{N}')
print(f'事件日当日平均AR(τ=0)（补充）：{np.mean(ar0s):.6f}')
