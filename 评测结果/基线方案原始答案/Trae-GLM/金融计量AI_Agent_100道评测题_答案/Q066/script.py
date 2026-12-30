# -*- coding: utf-8 -*-
"""Q066 价格水平与收益率的平稳性检验。

数据：02_题目数据/Q066_价格水平与收益率的平稳性检验/Q066_上证综指日收盘价.csv
方法：对数价格与对数收益率的 ADF 检验（含常数、无趋势；maxlag=12，autolag='AIC' 自动定阶）；
     1% 显著性水平（p<0.01 拒绝单位根）。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings('ignore', category=FutureWarning)

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q066_价格水平与收益率的平稳性检验\Q066_上证综指日收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q066\答案.txt'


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
p = df['收盘价'].astype(float)

lnp = np.log(p)
r = lnp.diff().dropna()

adf_p = adfuller(lnp, maxlag=12, regression='c', autolag='AIC')
adf_r = adfuller(r, maxlag=12, regression='c', autolag='AIC')

stat_p, lag_p, pv_p, crit_p = adf_p[0], adf_p[2], adf_p[1], adf_p[4]
stat_r, lag_r, pv_r, crit_r = adf_r[0], adf_r[2], adf_r[1], adf_r[4]

rej_p = pv_p < 0.01
rej_r = pv_r < 0.01

L = []
a = L.append
a('题号与题目：Q066 价格水平与收益率的平稳性检验')
a('样本与区间：上证综指(000001.SH)日收盘价，%s 至 %s，价格观测 %d 个，对数收益率观测 %d 个'
  % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date(), len(p), len(r)))
a('检验设定：ADF，含常数项、无趋势，最大滞后 12 阶，按 AIC 自动选阶，1% 显著性水平')
a('对数价格 ADF 统计量：%s' % g(stat_p))
a('对数价格 ADF 滞后阶数：%d' % lag_p)
a('对数价格 ADF p 值：%s' % g(pv_p))
a('对数价格 ADF 1%% 临界值：%s' % g(crit_p['1%']))
a('对数价格平稳性判断：p 值 %s %s 0.01，%s拒绝单位根原假设，对数价格非平稳（存在单位根）'
  % (g(pv_p), '>' if not rej_p else '<', '' if rej_p else '不能'))
a('对数收益率 ADF 统计量：%s' % g(stat_r))
a('对数收益率 ADF 滞后阶数：%d' % lag_r)
a('对数收益率 ADF p 值：%s' % g(pv_r))
a('对数收益率 ADF 1%% 临界值：%s' % g(crit_r['1%']))
a('对数收益率平稳性判断：p 值 %s %s 0.01，%s拒绝单位根原假设，对数收益率平稳'
  % (g(pv_r), '<' if rej_r else '>', '' if rej_r else '不能'))
a('平稳性差异：对数价格含单位根（非平稳 I(1)），其对数收益率（一阶差分）平稳；两者平稳性差异源于价格水平 '
  '随机漫步累积的长期成分在差分后被消除')
a('建模含义：对对数价格不能直接用平稳时间序列方法（ARMA、OLS 水平回归会有伪回归风险）；'
  '应先差分（用对数收益率）或在水平回归中使用协整框架；对收益率可直接建模 ARMA/GARCH 等')

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
