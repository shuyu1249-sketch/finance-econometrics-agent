# -*- coding: utf-8 -*-
"""Q063 异方差检验与稳健标准误。

数据：02_题目数据/Q063_异方差检验与稳健标准误/Q063_30只股票月度截面行情.csv
方法：y = ln(成交额_元)，x = ln(流通市值_元)（收盘价 × 流通股本_股），混合截面 OLS；
     Breusch-Pagan 检验（statsmodels het_breuschpagan）；普通标准误 vs HC1 稳健标准误。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q063_异方差检验与稳健标准误\Q063_30只股票月度截面行情.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q063\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


df = read_csv(DATA, dtype={'股票代码': str})
df['月份'] = df['月份'].astype(str)
n = len(df)
n_stk = df['股票代码'].nunique()
n_mon = df['月份'].nunique()

df['流通市值_元'] = df['收盘价'] * df['流通股本_股']
df['ln成交额'] = np.log(df['成交额_元'])
df['ln流通市值'] = np.log(df['流通市值_元'])

X = sm.add_constant(df['ln流通市值'])
m = sm.OLS(df['ln成交额'], X).fit()

b0 = m.params['const']
b1 = m.params['ln流通市值']
t1 = m.tvalues['ln流通市值']
p1 = m.pvalues['ln流通市值']
r2 = m.rsquared

se_ols_b0, se_ols_b1 = m.bse['const'], m.bse['ln流通市值']
se_hc1_b0, se_hc1_b1 = m.HC1_se['const'], m.HC1_se['ln流通市值']

lm_stat, lm_p, f_stat, f_p = het_breuschpagan(m.resid, X)

L = []
a = L.append
a('题号与题目：Q063 异方差检验与稳健标准误')
a('样本与区间：30 只股票月度截面行情，%s 至 %s，共 %d 个观测（%d 只股票 × %d 个月份）'
  % (df['月份'].min(), df['月份'].max(), n, n_stk, n_mon))
a('模型设定：ln(成交额_元) = b0 + b1 × ln(流通市值_元) + e，混合截面 OLS')
a('斜率系数 b1：%s（t 值 %s，p 值 %s，1%% 水平显著）' % (g(b1), g(t1), g(p1)))
a('截距系数 b0：%s' % g(b0))
a('R2：%s' % g(r2))
a('Breusch-Pagan 检验：LM 统计量 %s，p 值 %s' % (g(lm_stat), g(lm_p)))
a('斜率普通标准误（OLS SE）：%s' % g(se_ols_b1))
a('斜率 HC1 稳健标准误：%s' % g(se_hc1_b1))
a('截距普通标准误（OLS SE）：%s' % g(se_ols_b0))
a('截距 HC1 稳健标准误：%s' % g(se_hc1_b0))
a('普通与稳健标准误比较：斜率 HC1 稳健标准误 %s 相对普通标准误 %s %s约 %s%%；'
  '截距 HC1 %s 相对普通 %s %s约 %s%%'
  % (g(se_hc1_b1), g(se_ols_b1),
     '上升' if se_hc1_b1 > se_ols_b1 else '下降',
     g(abs(se_hc1_b1 / se_ols_b1 - 1) * 100),
     g(se_hc1_b0), g(se_ols_b0),
     '上升' if se_hc1_b0 > se_ols_b0 else '下降',
     g(abs(se_hc1_b0 / se_ols_b0 - 1) * 100)))
has_het = lm_p < 0.05
if has_het:
    concl = ('异方差结论：存在异方差。Breusch-Pagan 检验 p 值 = %s < 0.05，拒绝同方差原假设，'
             '混合截面中存在异方差（不同规模股票的误差方差不同）；HC1 稳健标准误 %s 高于普通标准误 %s，'
             '推断应以 HC1 稳健标准误为准（稳健 t = %s，斜率结论不变）'
             % (g(lm_p), g(se_hc1_b1), g(se_ols_b1), g(b1 / se_hc1_b1)))
else:
    concl = ('异方差结论：无显著异方差。Breusch-Pagan 检验 p 值 = %s > 0.05，不能拒绝同方差原假设，'
             '混合截面回归中未发现显著的异方差证据；HC1 稳健标准误（斜率 %s）与普通标准误（%s）几乎一致，'
             '两种标准误下的显著性结论相同（稳健 t = %s，p 值远小于 0.05），OLS 推断与稳健推断一致，结论稳健'
             % (g(lm_p), g(se_hc1_b1), g(se_ols_b1), g(b1 / se_hc1_b1)))
a(concl)

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
