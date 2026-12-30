# -*- coding: utf-8 -*-
"""Q031 贵州茅台日收益率的描述性统计。

数据：02_题目数据/Q031_贵州茅台日收益率的描述性统计/Q031_贵州茅台日收盘价.csv
方法：日简单收益率 P_t/P_{t-1}-1 与日对数收益率 ln(P_t/P_{t-1})；
     样本标准差（ddof=1）；偏度、峰度（scipy.stats，峰度默认 Fisher 超额峰度）；
     Jarque-Bera 正态性检验。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q031_贵州茅台日收益率的描述性统计\Q031_贵州茅台日收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q031\答案.txt'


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
n = n_price - 1
simple = (p / p.shift(1) - 1).dropna()
logret = (np.log(p) - np.log(p.shift(1))).dropna()

ms, ss = simple.mean(), simple.std(ddof=1)
ml, sl = logret.mean(), logret.std(ddof=1)
sk_s, ku_s = stats.skew(simple), stats.kurtosis(simple)
sk_l, ku_l = stats.skew(logret), stats.kurtosis(logret)
jb_s = stats.jarque_bera(simple)
jb_l = stats.jarque_bera(logret)

side = '右偏' if sk_l > 0 else '左偏'

def pfmt(p):
    return '0（小于 1e-300，浮点下溢）' if p == 0 else g(p)


L = []
a = L.append
a('题号与题目：Q031 贵州茅台日收益率的描述性统计')
a('样本与区间：贵州茅台(600519.SH)日收盘价，%s 至 %s' % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date()))
a('有效样本量 n（日收益率观测数）：%d（收盘价观测 %d 个，收益率较价格少 1 个）' % (n, n_price))
a('简单收益率均值：%s（%s）' % (g(ms), pct(ms)))
a('简单收益率样本标准差（ddof=1）：%s（%s）' % (g(ss), pct(ss)))
a('对数收益率均值：%s（%s）' % (g(ml), pct(ml)))
a('对数收益率样本标准差（ddof=1）：%s（%s）' % (g(sl), pct(sl)))
a('两种收益率均值比较：简单收益率均值比对数收益率均值高 %s（%s − %s），约等于方差的一半（σ²/2≈%s），差异极小'
  % (g(ms - ml), g(ms), g(ml), g(ss ** 2 / 2)))
a('两种收益率标准差比较：对数收益率标准差比简单收益率低约 %s，两者几乎相同' % (g((ss - sl) / ss * 100) + '%'))
a('简单收益率偏度：%s' % g(sk_s))
a('简单收益率峰度（超额峰度，Fisher 口径）：%s（对应普通峰度 %s，大于 3）' % (g(ku_s), g(ku_s + 3)))
a('对数收益率偏度：%s' % g(sk_l))
a('对数收益率峰度（超额峰度，Fisher 口径）：%s（对应普通峰度 %s，大于 3）' % (g(ku_l), g(ku_l + 3)))
a('Jarque-Bera 检验（简单收益率）：统计量 %s，p 值 %s，在 1%% 水平拒绝正态分布' % (g(jb_s.statistic), pfmt(jb_s.pvalue)))
a('Jarque-Bera 检验（对数收益率）：统计量 %s，p 值 %s，在 1%% 水平拒绝正态分布' % (g(jb_l.statistic), pfmt(jb_l.pvalue)))
a('简单收益率补充描述：最小值 %s（%s）、P25 %s、中位数 %s、P75 %s、最大值 %s（%s）'
  % (g(simple.min()), pct(simple.min()), g(simple.quantile(0.25)), g(simple.median()),
     g(simple.quantile(0.75)), g(simple.max()), pct(simple.max())))
a('对数收益率补充描述：最小值 %s、P25 %s、中位数 %s、P75 %s、最大值 %s'
  % (g(logret.min()), g(logret.quantile(0.25)), g(logret.median()),
     g(logret.quantile(0.75)), g(logret.max())))
a('尖峰厚尾判断：是。两种收益率的超额峰度分别为 %s 与 %s，均明显大于 0（尖峰），'
  '且 JB 检验高度拒绝正态；偏度为 %s（%s），分布呈尖峰厚尾、极端收益频发的特征'
  % (g(ku_s), g(ku_l), g(sk_l), side))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
