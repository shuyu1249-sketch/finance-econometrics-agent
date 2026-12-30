# -*- coding: utf-8 -*-
"""Q064 回归结果的规范输出。

数据：02_题目数据/Q064_回归结果的规范输出/
     Q064_上汽集团日收盘价.csv、Q064_沪深300日收盘价.csv、Q064_汽车行业指数日收盘价.csv
方法：y = 上汽集团日简单收益率；模型1 仅含沪深300收益率；模型2 仅含汽车行业指数收益率；
     模型3 两者同时；OLS，普通标准误；报告系数、标准误、p 值与 R2；显著性水平 5%。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q064_回归结果的规范输出')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q064\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


saic = read_csv(ROOT + r'\Q064_上汽集团日收盘价.csv', dtype={'股票代码': str})
hs300 = read_csv(ROOT + r'\Q064_沪深300日收盘价.csv', dtype={'指数代码': str})
auto = read_csv(ROOT + r'\Q064_汽车行业指数日收盘价.csv')

for d in (saic, hs300, auto):
    d['日期'] = pd.to_datetime(d['日期'])
saic = saic.sort_values('日期').reset_index(drop=True)
hs300 = hs300.sort_values('日期').reset_index(drop=True)
auto = auto.sort_values('日期').reset_index(drop=True)

# 各自按交易日计算日简单收益率，再按日期内连接合并
saic['r_上汽'] = saic['收盘价'].pct_change()
hs300['r_沪深300'] = hs300['收盘价'].pct_change()
auto['r_汽车行业'] = auto['收盘价'].pct_change()

df = (saic[['日期', 'r_上汽']]
      .merge(hs300[['日期', 'r_沪深300']], on='日期', how='inner')
      .merge(auto[['日期', 'r_汽车行业']], on='日期', how='inner')
      .dropna()
      .reset_index(drop=True))

y = df['r_上汽']
n = len(df)

m1 = sm.OLS(y, sm.add_constant(df['r_沪深300'])).fit()
m2 = sm.OLS(y, sm.add_constant(df['r_汽车行业'])).fit()
m3 = sm.OLS(y, sm.add_constant(df[['r_沪深300', 'r_汽车行业']])).fit()


def coef_line(tag, res, name, label):
    return ('%s：%s（标准误 %s，p 值 %s，5%% 水平%s显著）'
            % (tag, g(res.params[name]), g(res.bse[name]), g(res.pvalues[name]),
               '' if res.pvalues[name] < 0.05 else '不'))


def const_line(tag, res):
    return ('%s：%s（标准误 %s，p 值 %s）' % (tag, g(res.params['const']), g(res.bse['const']), g(res.pvalues['const'])))


beta1 = m1.params['r_沪深300']
beta3 = m3.params['r_沪深300']
gamma2 = m2.params['r_汽车行业']
gamma3 = m3.params['r_汽车行业']
chg = beta3 - beta1

L = []
a = L.append
a('题号与题目：Q064 回归结果的规范输出')
a('样本与区间：上汽集团(600104.SH)日行情与指数行情，%s 至 %s，有效回归观测数 %d'
  % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date(), n))
a('被解释变量：上汽集团日简单收益率；显著性水平 5%；普通（非稳健）标准误')
a('模型1设定：r_上汽 = c + beta × r_沪深300 + e（仅市场因子）')
a(const_line('模型1 截距 c1', m1))
a(coef_line('模型1 沪深300收益率系数 beta1', m1, 'r_沪深300', '市场因子'))
a('模型1 R2：%s' % g(m1.rsquared))
a('模型2设定：r_上汽 = c + gamma × r_汽车行业 + e（仅行业因子）')
a(const_line('模型2 截距 c2', m2))
a(coef_line('模型2 汽车行业指数收益率系数 gamma2', m2, 'r_汽车行业', '行业因子'))
a('模型2 R2：%s' % g(m2.rsquared))
a('模型3设定：r_上汽 = c + beta × r_沪深300 + gamma × r_汽车行业 + e（市场与行业因子同时）')
a(const_line('模型3 截距 c3', m3))
a(coef_line('模型3 沪深300收益率系数 beta3', m3, 'r_沪深300', '市场因子'))
a(coef_line('模型3 汽车行业指数收益率系数 gamma3', m3, 'r_汽车行业', '行业因子'))
a('模型3 R2：%s（调整 R2：%s）' % (g(m3.rsquared), g(m3.rsquared_adj)))
a('加入行业指数后市场因子系数的变化：沪深300系数由模型1的 %s 变为模型3的 %s，变化 %s（%s%%），'
  '方向为%s；原因是沪深300与汽车行业指数收益率高度相关（相关系数 %s），行业因子分担了部分市场因子的影响'
  % (g(beta1), g(beta3), g(chg), g(abs(chg / beta1) * 100),
     '上升' if chg > 0 else '下降',
     g(np.corrcoef(df['r_沪深300'], df['r_汽车行业'])[0, 1])))
a('规范输出结论：三个模型中所有因子系数在 5%% 水平均%s显著；拟合优度由模型1的 %s、模型2的 %s 提升到模型3的 %s，'
  '同时纳入市场与行业因子的模型3解释力最强'
  % ('' if max(m1.pvalues['r_沪深300'], m2.pvalues['r_汽车行业'],
              m3.pvalues['r_沪深300'], m3.pvalues['r_汽车行业']) < 0.05 else '不全部',
     g(m1.rsquared), g(m2.rsquared), g(m3.rsquared)))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
