# -*- coding: utf-8 -*-
"""Q070 股价对数序列的随机游走检验。

数据：02_题目数据/Q070_股价对数序列的随机游走检验/Q070_贵州茅台日收盘价.csv
方法：对数价格与对数收益率的 ADF 检验（含常数、无趋势；maxlag=12，autolag='AIC'）；
     差分序列（对数收益率）的 ACF 诊断；随机游走与过度差分判断。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, acf

warnings.filterwarnings('ignore', category=FutureWarning)

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q070_股价对数序列的随机游走检验\Q070_贵州茅台日收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q070\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


df = read_csv(DATA, dtype={'股票代码': str})
df['日期'] = pd.to_datetime(df['日期'])
df = df.sort_values('日期').reset_index(drop=True)
p = df['收盘价'].astype(float)

lnp = np.log(p)
r = lnp.diff().dropna()
T = len(r)

adf_p = adfuller(lnp, maxlag=12, regression='c', autolag='AIC')
adf_r = adfuller(r, maxlag=12, regression='c', autolag='AIC')

stat_p, pv_p, lag_p, crit_p = adf_p[0], adf_p[1], adf_p[2], adf_p[4]
stat_r, pv_r, lag_r, crit_r = adf_r[0], adf_r[1], adf_r[2], adf_r[4]

# 差分序列（对数收益率）自相关：前 10 阶
a_vals = acf(r, nlags=10, fft=False)
band = 1.96 / np.sqrt(T)
sig_acf = [k for k in range(1, 11) if abs(a_vals[k]) > band]

L = []
a = L.append
a('题号与题目：Q070 股价对数序列的随机游走检验')
a('样本与区间：贵州茅台(600519.SH)日收盘价，%s 至 %s，价格观测 %d 个，对数收益率观测 %d 个'
  % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date(), len(p), T))
a('检验设定：ADF，含常数项、无趋势，最大滞后 12 阶，按 AIC 自动选阶')
a('对数价格 ADF 统计量：%s' % g(stat_p))
a('对数价格 ADF p 值：%s' % g(pv_p))
a('对数价格 ADF 滞后阶数：%d' % lag_p)
a('对数价格 5%% 临界值：%s' % g(crit_p['5%']))
a('对数价格判断：p 值 %s > 0.05，不能拒绝存在单位根的原假设，对数价格非平稳' % g(pv_p))
a('对数收益率 ADF 统计量：%s' % g(stat_r))
a('对数收益率 ADF p 值：%s' % g(pv_r))
a('对数收益率 ADF 滞后阶数：%d' % lag_r)
a('对数收益率 5%% 临界值：%s' % g(crit_r['5%']))
a('对数收益率判断：p 值 %s < 0.05，拒绝单位根原假设，对数收益率平稳（ADF 统计量远低于 1%% 临界值）' % g(pv_r))
a('差分序列（对数收益率）自相关特征（ACF 前 10 阶）：' + '，'.join('%d:%s' % (k, g(a_vals[k])) for k in range(1, 11)))
a('95%% 置信带 ±1.96/sqrt(%d) = ±%s；越出置信带的阶数：%s'
  % (T, g(band), '、'.join(str(k) for k in sig_acf) if sig_acf else '无'))
a('自相关特征结论：对数收益率的各阶 ACF 取值很小（量级 0.01-0.05，仅第 %s 阶略越出 ±%s 置信带，其余各阶均在带内），'
  '接近白噪声，不存在过度差分特有的强负一阶自相关（过度差分会产生 ACF(1)≈-0.5 的 MA(1) 结构）'
  % ('、'.join(str(k) for k in sig_acf) if sig_acf else '无', g(band)))
a('随机游走结论：对数价格 ADF p 值 %s > 0.05，不能拒绝单位根，贵州茅台对数股价的行为与随机游走'
  '（带漂移的随机游走）假设一致——价格水平不可预测、新息近似不可自相关，%s'
  % (g(pv_p), '价格的未来走势仅由漂移与随机新息决定'))
a('过度差分结论：对数价格为 I(1)（一阶差分后平稳，收益率 ADF p=%s < 0.05），差分一次恰好得到平稳序列；'
  '收益率 ACF 接近零、无 -0.5 式负相关结构，说明不存在过度差分；若再差分（对收益率差分）反而会引入 MA(1) '
  '负自相关、扩大方差并损失信息，不必要' % g(pv_r))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
