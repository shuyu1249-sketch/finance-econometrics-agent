# -*- coding: utf-8 -*-
# Q086 分红除权事件的事件窗与异常收益计算
# 口径：事件日=分红明细中的除权除息日（样本期内有日行情者）；市场模型在估计窗(-250,-11)内OLS估计；
#       事件窗(-5,+10)（交易日相对事件日的偏移）；AR=实际日收益-市场模型预测收益；CAR=事件窗内AR之和；
#       平均CAR=各事件CAR等权平均；跨事件t检验：t=mean(CAR)/(sd(CAR,ddof=1)/sqrt(N))，df=N-1
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats as st

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q086_分红除权事件的事件窗与异常收益计算'

div = pd.read_csv(D + r'\Q086_贵州茅台分红明细.csv', encoding='utf-8-sig', dtype=str)
div['除权除息日'] = pd.to_datetime(div['除权除息日'])

stk = pd.read_csv(D + r'\Q086_贵州茅台日收盘价.csv', encoding='utf-8-sig', dtype=str)
stk['日期'] = pd.to_datetime(stk['日期'])
stk['收盘价'] = pd.to_numeric(stk['收盘价'])
s = stk.set_index('日期')['收盘价'].dropna()
s = s[~s.index.duplicated()]

idx = pd.read_csv(D + r'\Q086_沪深300日收盘价.csv', encoding='utf-8-sig', dtype=str)
idx['日期'] = pd.to_datetime(idx['日期'])
idx['收盘价'] = pd.to_numeric(idx['收盘价'])
im = idx.set_index('日期')['收盘价'].dropna()
im = im[~im.index.duplicated()]

cal = im.index                                  # 交易日历
posmap = {d: i for i, d in enumerate(cal)}
r_s = s.pct_change()                            # 个股日收益（交易日连续）
r_m = im.pct_change()                            # 市场日收益

events = [d for d in div['除权除息日'] if d in posmap]
print(f'分红明细事件总数：{len(div)}；样本期内有日行情的除权除息日（事件日）数量：{len(events)}')
print()

cars, betas, r2s, details = [], [], [], []
for ev in events:
    pos = posmap[ev]
    a, b = max(0, pos - 250), pos - 11          # 估计窗(-250,-11)，样本起点截断时取可用起点
    est_idx = cal[a: b + 1]
    rse = r_s.reindex(est_idx).dropna()
    rme = r_m.reindex(est_idx).dropna()
    common = rse.index.intersection(rme.index)
    rse, rme = rse[common], rme[common]
    m = sm.OLS(rse, sm.add_constant(rme)).fit()
    alpha, beta = m.params.iloc[0], m.params.iloc[1]
    win = cal[pos - 5: pos + 10 + 1]             # 事件窗(-5,+10)，16个交易日
    rs_w, rm_w = r_s.reindex(win), r_m.reindex(win)
    ar = rs_w - (alpha + beta * rm_w)
    car = ar.dropna().sum()
    cars.append(car); betas.append(beta); r2s.append(m.rsquared)
    details.append((ev.date(), round(beta, 4), round(m.rsquared, 4), round(car, 6), len(common)))

print('各事件（事件日, Beta, 估计R2, CAR, 估计窗样本数）：')
for d in details:
    print(f'  {d[0]}：Beta={d[1]:.4f}，R2={d[2]:.4f}，CAR={d[3]:.6f}，估计窗n={d[4]}')
print()

cars = np.array(cars); betas = np.array(betas); r2s = np.array(r2s)
N = len(cars)
mean_car = cars.mean(); sd_car = cars.std(ddof=1)
se = sd_car / np.sqrt(N)
t = mean_car / se
p = 2 * (1 - st.t.cdf(abs(t), df=N - 1))

print(f'事件日数量：{N}')
print(f'平均 Beta：{betas.mean():.6f}')
print(f'平均 R²（估计窗）：{r2s.mean():.6f}')
print(f'事件窗平均 CAR（各事件CAR等权平均）：{mean_car:.6f}')
print(f'CAR 标准差：{sd_car:.6f}')
print(f'CAR 均值标准误：{se:.6f}')
print(f'CAR 的 t 值：{t:.4f}')
print(f'CAR 的 p 值：{p:.6f}')
print(f'5%水平显著性：{"显著" if p < 0.05 else "不显著"}')
print(f'CAR 为正的事件数：{(cars > 0).sum()}/{N}')
print(f'估计窗说明：首个事件（2015-07-17）估计窗起点受样本期（2015-01-05）限制截断，使用可用交易日（n={details[0][4]}），其余事件估计窗均为240个交易日')
