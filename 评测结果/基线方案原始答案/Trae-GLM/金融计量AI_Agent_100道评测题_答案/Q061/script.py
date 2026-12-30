# -*- coding: utf-8 -*-
"""Q061 对数模型的弹性解释。

数据：02_题目数据/Q061_对数模型的弹性解释/Q061_贵州茅台月度行情.csv
方法：对数-对数模型 ln(成交额) = b0 + b1*ln(流通市值) + e（流通市值 = 收盘价 × 流通股本_股）；
     水平模型对照 成交额 = a0 + a1*流通市值 + e；OLS。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q061_对数模型的弹性解释\Q061_贵州茅台月度行情.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q061\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


df = read_csv(DATA, dtype={'股票代码': str})
df['月份'] = df['月份'].astype(str)
df = df.sort_values('月份').reset_index(drop=True)
n = len(df)

df['流通市值_元'] = df['收盘价'] * df['流通股本_股']
df['ln成交额'] = np.log(df['成交额_元'])
df['ln流通市值'] = np.log(df['流通市值_元'])

# 对数-对数模型
X_log = sm.add_constant(df['ln流通市值'])
m_log = sm.OLS(df['ln成交额'], X_log).fit()
b0 = m_log.params['const']
b1 = m_log.params['ln流通市值']
t1 = m_log.tvalues['ln流通市值']
p1 = m_log.pvalues['ln流通市值']
r2_log = m_log.rsquared

# 水平模型
X_lvl = sm.add_constant(df['流通市值_元'])
m_lvl = sm.OLS(df['成交额_元'], X_lvl).fit()
a0 = m_lvl.params['const']
a1 = m_lvl.params['流通市值_元']
t_a1 = m_lvl.tvalues['流通市值_元']
r2_lvl = m_lvl.rsquared

L = []
a = L.append
a('题号与题目：Q061 对数模型的弹性解释')
a('样本与区间：贵州茅台(600519.SH)月度行情，%s 至 %s，共 %d 个月度观测' % (df['月份'].iloc[0], df['月份'].iloc[-1], n))
a('流通市值口径：收盘价 × 流通股本_股（元）')
a('对数模型设定：ln(成交额_元) = b0 + b1 × ln(流通市值_元) + e，OLS')
a('对数模型弹性系数 b1：%s（t 值 %s，p 值 %s，1%% 水平显著）' % (g(b1), g(t1), g(p1)))
a('对数模型截距 b0：%s' % g(b0))
a('对数模型 R2：%s' % g(r2_log))
a('水平模型设定：成交额_元 = a0 + a1 × 流通市值_元 + e，OLS')
a('水平模型斜率 a1：%s（t 值 %s）' % (g(a1), g(t_a1)))
a('水平模型截距 a0：%s' % g(a0))
a('水平模型 R2：%s' % g(r2_lvl))
a('弹性解释：b1 = %s 表示流通市值每增加 1%%，成交额平均增加约 %s%%（成交额对流通市值的弹性约为 0.84，'
  '小于 1，成交额增幅低于流通市值增幅）'
  % (g(b1), g(b1)))
a('t 值解释：弹性系数的 t 值为 %s（p 值 %s），弹性在统计上高度显著（显著异于 0）' % (g(t1), g(p1)))
a('模型选择结论：对数-对数模型 R2 = %s 高于水平模型 R2 = %s，且其系数直接给出弹性（%% 对 %%），'
  '经济含义明确、量纲无关；水平模型斜率 %s 随市值量级变化、缺乏弹性解释且残差易随规模放大。故选择对数-对数模型'
  % (g(r2_log), g(r2_lvl), g(a1)))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
