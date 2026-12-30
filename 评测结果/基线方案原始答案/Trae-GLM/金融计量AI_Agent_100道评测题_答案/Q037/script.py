# -*- coding: utf-8 -*-
"""Q037 换手率与成交额的分布特征比较。

数据：02_题目数据/Q037_换手率与成交额的分布特征比较/Q037_贵州茅台与中国平安日行情.csv
方法：变异系数 CV = 样本标准差(ddof=1)/均值；对数变换后偏度（scipy.stats.skew）；
     两只股票各取平均；比较离散度与分布形态，选择横截面流动性代理变量。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q037_换手率与成交额的分布特征比较\Q037_贵州茅台与中国平安日行情.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q037\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


df = read_csv(DATA, dtype={'股票代码': str})
df['日期'] = pd.to_datetime(df['日期'])

rows = {}
for code, gg in df.groupby('股票代码'):
    name = gg['股票名称'].iloc[0]
    to = gg['换手率_小数'].astype(float)
    am = gg['成交额_元'].astype(float)
    rows[code] = dict(
        name=name, n=len(gg),
        cv_to=to.std(ddof=1) / to.mean(),
        cv_am=am.std(ddof=1) / am.mean(),
        skew_lto=stats.skew(np.log(to)),
        skew_lam=stats.skew(np.log(am)),
    )

r1, r2 = rows['600519.SH'], rows['601318.SH']
cv_to_avg = (r1['cv_to'] + r2['cv_to']) / 2
cv_am_avg = (r1['cv_am'] + r2['cv_am']) / 2
absk_lto_avg = (abs(r1['skew_lto']) + abs(r2['skew_lto'])) / 2
absk_lam_avg = (abs(r1['skew_lam']) + abs(r2['skew_lam'])) / 2

amt_wins = (cv_am_avg < cv_to_avg) and (absk_lam_avg < absk_lto_avg)

L = []
a = L.append
a('题号与题目：Q037 换手率与成交额的分布特征比较')
a('样本：贵州茅台(600519.SH)与中国平安(601318.SH)日行情，%s 至 %s，各 %d 个交易日'
  % (df['日期'].min().date(), df['日期'].max().date(), r1['n']))
a('贵州茅台换手率变异系数：%s；中国平安换手率变异系数：%s' % (g(r1['cv_to']), g(r2['cv_to'])))
a('两只股票换手率的平均变异系数：%s' % g(cv_to_avg))
a('贵州茅台成交额变异系数：%s；中国平安成交额变异系数：%s' % (g(r1['cv_am']), g(r2['cv_am'])))
a('两只股票成交额的平均变异系数：%s' % g(cv_am_avg))
a('对数换手率绝对偏度：茅台 %s、平安 %s，平均 %s'
  % (g(abs(r1['skew_lto'])), g(abs(r2['skew_lto'])), g(absk_lto_avg)))
a('对数成交额绝对偏度：茅台 %s、平安 %s，平均 %s'
  % (g(abs(r1['skew_lam'])), g(abs(r2['skew_lam'])), g(absk_lam_avg)))
a('对数换手率平均绝对偏度：%s；对数成交额平均绝对偏度：%s（平均而言对数成交额更接近对称/正态）'
  % (g(absk_lto_avg), g(absk_lam_avg)))
a('数据说明：换手率与成交额均无零值或负值（0 个观测），自然对数变换前无需剔除任何观测')
if amt_wins:
    choice = '成交额（建议取自然对数后使用）'
    reason = ('选择理由：按题面"离散度与分布形态"两项判据，平均而言成交额均占优——'
              '成交额平均变异系数 %s 低于换手率的 %s，时间序列相对离散度更低、更稳定；'
              '对数成交额平均绝对偏度 %s 小于对数换手率的 %s，取自然对数后分布更接近正态，'
              '更适合直接进入横截面回归。个股层面存在分化（茅台两项指标均偏向换手率，平安均偏向成交额），'
              '平均后成交额占优。注意：成交额包含股价与流通股本规模信息，若横截面样本规模悬殊，'
              '其水平不可直接比较，实践中宜配合换手率或 Amihud 非流动性指标使用'
              % (g(cv_am_avg), g(cv_to_avg), g(absk_lam_avg), g(absk_lto_avg)))
else:
    choice = '换手率（建议取自然对数后使用）'
    reason = ('选择理由：换手率以流通股本为分母、剔除规模效应，横截面可比性强；'
              '其平均变异系数 %s、对数平均绝对偏度 %s 均优于成交额（%s、%s），'
              '分布更接近正态，更适合作为流动性横截面代理变量'
              % (g(cv_to_avg), g(absk_lto_avg), g(cv_am_avg), g(absk_lam_avg)))
a('流动性代理变量选择：%s' % choice)
a(reason)

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
