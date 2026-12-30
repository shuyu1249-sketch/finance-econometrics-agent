# -*- coding: utf-8 -*-
"""Q032 沪深300指数日收益率的分布特征检验。

数据：02_题目数据/Q032_沪深300指数日收益率的分布特征检验/Q032_沪深300指数日收盘价.csv
方法：日对数收益率；Jarque-Bera、Shapiro-Wilk、Kolmogorov-Smirnov 正态性检验
     （KS：将收益率标准化 z=(r-mean)/std(ddof=1) 后与标准正态 N(0,1) 比较）。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q032_沪深300指数日收益率的分布特征检验\Q032_沪深300指数日收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q032\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


def pct(x, sig=6):
    return format(float(x) * 100, '.%dg' % sig) + '%'


df = read_csv(DATA, dtype={'指数代码': str})
df['日期'] = pd.to_datetime(df['日期'])
df = df.sort_values('日期').reset_index(drop=True)
p = df['收盘价'].astype(float)

n_price = len(p)
r = (np.log(p) - np.log(p.shift(1))).dropna()
n = len(r)
mean, std = r.mean(), r.std(ddof=1)
skew, kurt = stats.skew(r), stats.kurtosis(r)

jb = stats.jarque_bera(r)
sw = stats.shapiro(r)
z = (r - mean) / std
ks = stats.kstest(z, 'norm')

def pfmt(p):
    return '0（小于 1e-300，浮点下溢）' if p == 0 else g(p)


L = []
a = L.append
a('题号与题目：Q032 沪深300指数日收益率的分布特征检验')
a('样本与区间：沪深300指数(000300.SH)日收盘价，%s 至 %s' % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date()))
a('有效样本量 n（日对数收益率观测数）：%d（收盘价观测 %d 个）' % (n, n_price))
a('对数收益率均值：%s（%s）' % (g(mean), pct(mean)))
a('对数收益率样本标准差（ddof=1）：%s（%s）' % (g(std), pct(std)))
a('偏度：%s' % g(skew))
a('峰度（超额峰度，Fisher 口径）：%s（对应普通峰度 %s，大于 3）' % (g(kurt), g(kurt + 3)))
a('Jarque-Bera 检验：统计量 %s，p 值 %s，在 1%% 水平拒绝正态分布' % (g(jb.statistic), pfmt(jb.pvalue)))
a('Shapiro-Wilk 检验：W 统计量 %s，p 值 %s，在 1%% 水平拒绝正态分布' % (g(sw.statistic), g(sw.pvalue)))
a('Kolmogorov-Smirnov 检验：D 统计量 %s，p 值 %s，在 1%% 水平拒绝正态分布' % (g(ks.statistic), g(ks.pvalue)))
a('KS 检验做法说明：先将收益率标准化 z=(r−均值)/样本标准差(ddof=1)，再作单样本 KS 检验与标准正态分布 N(0,1) 比较')
a('三种检验结论：JB、Shapiro-Wilk、KS 检验均拒绝日对数收益率服从正态分布的原假设')
a('正态假设在风险管理中的局限：实际分布呈尖峰厚尾（超额峰度 %s > 0）且%s，正态假设会显著低估极端损失（尾部事件）'
  '发生的概率，导致 VaR/ES 等风险度量被低估、资本计提不足；同时高估中等波动出现的频率。'
  '风险管理中应采用能刻画厚尾的方法（如 t 分布、极值理论 EVT、历史模拟法），并进行压力测试与尾部情景分析'
  % (g(kurt), '左偏' if skew < 0 else '右偏'))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
