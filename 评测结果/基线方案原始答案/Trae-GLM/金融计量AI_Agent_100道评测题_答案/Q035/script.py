# -*- coding: utf-8 -*-
"""Q035 收益率缩尾处理对描述统计的影响。

数据：02_题目数据/Q035_收益率缩尾处理对描述统计的影响/Q035_30只股票收盘价.csv
方法：月度简单收益率（每只股票内按月份排序，P_t/P_{t-1}−1）；
     全样本（30 只股票全部月度收益率合并）上下 1%/99% 分位缩尾
     （np.percentile 线性插值）；样本标准差 ddof=1。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q035_收益率缩尾处理对描述统计的影响\Q035_30只股票收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q035\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


def pct(x, sig=6):
    return format(float(x) * 100, '.%dg' % sig) + '%'


df = read_csv(DATA, dtype={'股票代码': str})
df = df.sort_values(['股票代码', '月份']).reset_index(drop=True)
df['ret'] = df.groupby('股票代码')['收盘价'].pct_change()
r = df['ret'].dropna()

n_obs = len(r)
lo, hi = np.percentile(r, [1.0, 99.0])          # 线性插值（默认）
r_w = r.clip(lo, hi)
n_low = int((r < lo).sum())
n_high = int((r > hi).sum())
n_chg = n_low + n_high

m0, s0 = r.mean(), r.std(ddof=1)
m1, s1 = r_w.mean(), r_w.std(ddof=1)
std_chg = (s1 - s0) / s0 * 100
mean_chg = (m1 - m0) / m0 * 100

L = []
a = L.append
a('题号与题目：Q035 收益率缩尾处理对描述统计的影响')
a('样本：30 只股票月度收盘价，%s 至 %s（%d 个月），价格观测 %d 个'
  % (df['月份'].min(), df['月份'].max(), df['月份'].nunique(), len(df)))
a('月度简单收益率观测数：%d（每只股票内按月排序计算 P_t/P_{t-1}−1）' % n_obs)
a('缩尾口径：全样本（%d 个收益率观测合并）上下 1%%/99%% 分位缩尾，分位数采用 np.percentile 线性插值' % n_obs)
a('1%% 分位（下界）：%s（%s）；99%% 分位（上界）：%s（%s）' % (g(lo), pct(lo), g(hi), pct(hi)))
a('缩尾前均值：%s（%s/月）' % (g(m0), pct(m0)))
a('缩尾前样本标准差（ddof=1）：%s（%s）' % (g(s0), pct(s0)))
a('缩尾后均值：%s（%s/月）' % (g(m1), pct(m1)))
a('缩尾后样本标准差（ddof=1）：%s（%s）' % (g(s1), pct(s1)))
a('被缩尾影响的观测数：%d（下尾 %d 个 + 上尾 %d 个，占全样本 %s）'
  % (n_chg, n_low, n_high, pct(n_chg / n_obs)))
a('均值变化：由 %s 至 %s，变化 %s（%s%%），幅度很小'
  % (g(m0), g(m1), g(m1 - m0), g(mean_chg)))
a('标准差变化百分比：%s%%（由 %s 降至 %s）' % (g(std_chg), g(s0), g(s1)))
a('结论：1%%/99%% 缩尾使均值由 %s 降至 %s（相对变化 %s%%），样本标准差由 %s 降至 %s（相对下降 %s%%），'
  '缩尾对离散度（标准差）的影响大于对集中趋势（均值）的影响，说明全样本中少量极端月度收益'
  '显著放大了波动率估计；缩尾可得更稳健的典型风险度量，但会低估尾部风险'
  % (g(m0), g(m1), g(mean_chg), g(s0), g(s1), g(-std_chg)))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
