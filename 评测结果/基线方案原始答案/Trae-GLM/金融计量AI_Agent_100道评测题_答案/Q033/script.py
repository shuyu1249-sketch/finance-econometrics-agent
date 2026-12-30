# -*- coding: utf-8 -*-
"""Q033 上证综指成交量的月度特征与年度汇总。

数据：02_题目数据/Q033_上证综指成交量的月度特征与年度汇总/Q033_上证综指日行情.csv
方法：按自然月聚合月度合计成交量与月度日均成交量；月度合计成交量（单位：股）对时间趋势
     的 OLS 回归（普通标准误）；月度合计成交量与月末收盘价的 Pearson 相关，
     并补充以月末收盘价为解释变量的 OLS。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q033_上证综指成交量的月度特征与年度汇总\Q033_上证综指日行情.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q033\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


df = read_csv(DATA, dtype={'指数代码': str})
df['日期'] = pd.to_datetime(df['日期'])
df = df.sort_values('日期').reset_index(drop=True)
df['ym'] = df['日期'].dt.strftime('%Y-%m')

n_days = len(df)
mt = df.groupby('ym')['成交量_股'].sum()            # 月度合计成交量（股）
mdays = df.groupby('ym')['日期'].nunique()          # 月内交易日数
mavg = mt / mdays                                   # 月度日均成交量（股/日）
mclose = df.groupby('ym')['收盘价'].last()          # 月末收盘价
n_months = len(mt)

# OLS：月度合计成交量 ~ 时间趋势（t=1..T），普通（非稳健）标准误
t = np.arange(1.0, n_months + 1)
y = mt.values.astype(float)
res = sm.OLS(y, sm.add_constant(t)).fit()
slope, tval, pval, r2 = res.params[1], res.tvalues[1], res.pvalues[1], res.rsquared
intercept = res.params[0]

# Pearson：月度合计成交量 vs 月末收盘价
pr = stats.pearsonr(y, mclose.values.astype(float))
# 补充 OLS：月度合计成交量 ~ 月末收盘价
res2 = sm.OLS(y, sm.add_constant(mclose.values.astype(float))).fit()

ymax, ymin = mt.idxmax(), mt.idxmin()

L = []
a = L.append
a('题号与题目：Q033 上证综指成交量的月度特征与年度汇总')
a('样本与区间：上证综合指数(000001.SH)日行情，%s 至 %s' % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date()))
a('样本交易日数：%d' % n_days)
a('自然月数：%d（%s 至 %s）' % (n_months, mt.index[0], mt.index[-1]))
a('月度合计成交量均值：%s 股（约 %s 亿股）' % (g(y.mean(), 7), g(y.mean() / 1e8)))
a('月度日均成交量均值：%s 股（约 %s 亿股/日）' % (g(mavg.mean(), 7), g(mavg.mean() / 1e8)))
a('月度合计成交量对时间趋势 OLS：斜率 = %s 股/月（约 %s 亿股/月），t 值 = %s（p 值 %s，R² = %s，普通标准误）'
  % (g(slope, 7), g(slope / 1e8), g(tval), g(pval), g(r2)))
a('时间趋势结论：月度合计成交量随时间%s（斜率%s），趋势在 1%% 水平%s'
  % ('上升' if slope > 0 else '下降',
     '为正' if slope > 0 else '为负',
     '统计显著' if pval < 0.01 else '不显著'))
a('月度合计成交量与月末收盘价的 Pearson 相关系数：%s（p 值 %s）' % (g(pr[0]), g(pr[1])))
a('补充 OLS（被解释变量=月度合计成交量，解释变量=月末收盘价）：斜率 = %s 股/点，t 值 = %s，p 值 %s，R² = %s'
  % (g(res2.params[1], 7), g(res2.tvalues[1]), g(res2.pvalues[1]), g(res2.rsquared)))
a('月度变化规律：%s 月成交量最高（%s 亿股），%s 月最低（%s 亿股）；'
  '成交活跃度与行情水平密切相关：月度合计成交量与月末收盘价%s相关（r = %s），'
  '即市场上涨、指数走高阶段成交量放大'
  % (ymax, g(mt.max() / 1e8), ymin, g(mt.min() / 1e8),
     '正' if pr[0] > 0 else '负', g(pr[0])))
a('两者关系结论：月度合计成交量与月末收盘价呈显著%s关系（Pearson r = %s，p %s 0.01），'
  '月末收盘价对成交量 OLS 回归斜率 t 值 = %s，量价联动明显'
  % ('正相关' if pr[0] > 0 else '负相关', g(pr[0]), '<' if pr[1] < 0.01 else '≥', g(res2.tvalues[1])))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
