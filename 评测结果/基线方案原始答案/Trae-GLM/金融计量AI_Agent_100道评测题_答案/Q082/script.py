# -*- coding: utf-8 -*-
# Q082 规模因子的构造与检验
# 口径：月末流通市值=收盘价×流通股本_股；每月按当月末流通市值中位数分小/大两组（低于中位数=小市值组）；
#       月度收益=相邻两月末收盘价简单收益率（仅当两月均有价格时有效）；SMB=小市值组等权月收益-大市值组等权月收益；
#       年化收益采用几何口径 (1+月均)^12-1（另报算术口径 均值×12 供参考）；t 检验 df=N-1
import pandas as pd
import numpy as np
from scipy import stats as st

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q082_规模因子的构造与检验'

q = pd.read_csv(D + r'\Q082_30只股票月末行情.csv', encoding='utf-8-sig', dtype=str)
q['月份'] = pd.PeriodIndex(q['月份'], freq='M')
q['收盘价'] = pd.to_numeric(q['收盘价'])
q['流通股本_股'] = pd.to_numeric(q['流通股本_股'])

piv = q.pivot(index='月份', columns='股票代码', values='收盘价')
cap = q.pivot(index='月份', columns='股票代码', values='流通股本_股') * piv   # 流通市值

# 月度收益：仅当相邻两个月均有价格时计算
valid_prev = piv.shift(1).notna() & piv.notna()
ret = piv / piv.shift(1) - 1.0
ret = ret.where(valid_prev)

smb = {}
ginfo = {}
for m in piv.index:
    if m == piv.index[0]:
        continue
    r = ret.loc[m].dropna()
    c = cap.loc[m].dropna()
    common = r.index.intersection(c.index)
    r, c = r[common], c[common]
    if len(common) < 2:
        continue
    med = c.median()
    small = r[c <= med]     # 低于中位数者入小市值组（恰为中位数者亦入小市值组）
    large = r[c > med]
    smb[m] = small.mean() - large.mean()
    ginfo[m] = (len(small), len(large), med)

s = pd.Series(smb)
N = len(s)
mean = s.mean(); sd = s.std(ddof=1)
t = mean / (sd / np.sqrt(N)); p = 2 * (1 - st.t.cdf(abs(t), df=N - 1))
ann_geo = (1 + mean) ** 12 - 1
ann_ar = mean * 12

print(f'样本月份数（SMB 观测数）：{N}（2015-02 至 2026-11）')
print(f'SMB 月度均值：{mean:.6f}')
print(f'SMB 月度标准差：{sd:.6f}')
print(f'SMB 年化收益（几何口径 (1+月均)^12-1）：{ann_geo:.6f}')
print(f'SMB 年化收益（算术口径 月均×12，参考）：{ann_ar:.6f}')
print(f'SMB 均值 t 值：{t:.4f}')
print(f'SMB 均值 p 值：{p:.6f}')
print(f'5%水平显著性：{"显著" if p < 0.05 else "不显著"}')
print(f'SMB 月度序列 min/max：{s.min():.6f} / {s.max():.6f}')
print(f'小/大市值组平均股票数：{np.mean([v[0] for v in ginfo.values()]):.1f} / {np.mean([v[1] for v in ginfo.values()]):.1f}')
print(f'正SMB月份占比：{(s>0).mean():.4f}')
