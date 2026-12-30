# -*- coding: utf-8 -*-
"""Q039 单只股票的年化收益率与年化波动率。

数据：02_题目数据/Q039_单只股票的年化收益率与年化波动率/Q039_宁德时代日收盘价.csv
方法：日简单收益率 P_t/P_{t-1}−1（非对数收益率）；
     区间累计收益率 = 期末价/期初价−1；
     年化收益率 = (1+累计收益率)^(242/n)−1（n 为日收益率观测数，242 个交易日/年）；
     年化波动率 = 日简单收益率样本标准差(ddof=1)×√242。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q039_单只股票的年化收益率与年化波动率\Q039_宁德时代日收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q039\答案.txt'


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
df['日期'] = pd.to_datetime(df['日期'])
df = df.sort_values('日期').reset_index(drop=True)
p = df['收盘价'].astype(float)

n_price = len(p)
r = (p / p.shift(1) - 1).dropna()          # 日简单收益率
n = len(r)
cum = p.iloc[-1] / p.iloc[0] - 1
ann = (1 + cum) ** (242 / n) - 1
vol = r.std(ddof=1) * np.sqrt(242)

L = []
a = L.append
a('题号与题目：Q039 单只股票的年化收益率与年化波动率')
a('样本：宁德时代(300750.SZ)日收盘价（复权），上市首日 %s 至 %s' % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date()))
a('有效样本量：日简单收益率 %d 个（收盘价 %d 个）；样本区间 %s 至 %s'
  % (n, n_price, df['日期'].iloc[0].date(), df['日期'].iloc[-1].date()))
a('区间累计收益率（P_T/P_0−1）：%s（%s）' % (g(cum), pct(cum)))
a('年化收益率 =（1+累计收益率）^(242/%d)−1：%s（%s）' % (n, g(ann), pct(ann)))
a('年化波动率 = 日简单收益率样本标准差(ddof=1)×√242：%s（%s）' % (g(vol), pct(vol)))
a('补充：日简单收益率均值 %s（%s）、样本标准差 %s（%s）' % (g(r.mean()), pct(r.mean()), g(r.std(ddof=1)), pct(r.std(ddof=1))))
a('年化口径说明：采用简单收益率（非对数收益率）与 242 个交易日/年；年化收益率为几何法'
  '（(1+累计)^(242/n)−1），年化波动率由日标准差乘 √242；样本含上市首日（2018-06-11）起的全部交易日')

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
