# -*- coding: utf-8 -*-
"""Q067 利率序列的AR(1)估计与半衰期。

数据：02_题目数据/Q067_利率序列的AR(1)估计与半衰期/Q067_一年期国债收益率.csv（收益率_1年，单位 %）
方法：y_t = 收益率_1年，x = 一阶滞后；OLS 估计 y_t = c + phi*y_(t-1) + e；
     半衰期 = ln(0.5)/ln(|phi|)（交易日）；长期均值 = c/(1-phi)。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q067_利率序列的AR(1)估计与半衰期\Q067_一年期国债收益率.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q067\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


df = read_csv(DATA)
df['日期'] = pd.to_datetime(df['日期'])
df = df.sort_values('日期').reset_index(drop=True)
y = df['收益率_1年'].astype(float)

ylag = y.shift(1)
data = pd.DataFrame({'y': y, 'ylag': ylag}).dropna()
n = len(data)

m = sm.OLS(data['y'], sm.add_constant(data['ylag'])).fit()
c = m.params['const']
phi = m.params['ylag']
t_phi = m.tvalues['ylag']
p_phi = m.pvalues['ylag']
se_phi = m.bse['ylag']
t_c = m.tvalues['const']
r2 = m.rsquared

half_life = np.log(0.5) / np.log(abs(phi))
long_mean = c / (1 - phi)
y_mean = y.mean()

L = []
a = L.append
a('题号与题目：Q067 利率序列的AR(1)估计与半衰期')
a('样本与区间：一年期国债收益率（单位 %%），%s 至 %s，有效观测数 %d'
  % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date(), n))
a('模型设定：y_t = c + phi × y_(t-1) + e，OLS（常数项 + 一阶滞后）')
a('AR(1) 系数 phi：%s（标准误 %s，t 值 %s，p 值 %s）' % (g(phi), g(se_phi), g(t_phi), g(p_phi)))
a('AR(1) 常数项 c：%s（t 值 %s）' % (g(c), g(t_c)))
a('R2：%s' % g(r2))
a('半衰期：ln(0.5)/ln(|phi|) = %s 个交易日（约 %s 年，按 242 个交易日/年）'
  % (g(half_life), g(half_life / 242)))
a('长期均值：c/(1-phi) = %s %%（样本均值 %s %%；因 phi 接近 1，1-phi 很小，长期均值估计对常数项高度敏感，'
  '与样本均值存在一定差距，作参考值看待）' % (g(long_mean), g(y_mean)))
a('均值回复速度结论：phi = %s 显著且接近 1，|phi|<1 表明一年期国债收益率存在均值回复；'
  '但回复速度缓慢——偏离长期均值 %s%% 后约需 %s 个交易日（约 %s 年）才衰减一半，'
  '短期冲击对利率的影响持续较久，属于缓慢均值回复过程'
  % (g(phi), g(long_mean), g(half_life), g(half_life / 242)))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
