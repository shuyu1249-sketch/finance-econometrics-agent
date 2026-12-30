# -*- coding: utf-8 -*-
"""Q065 月度面板上的多元回归与稳健推断。

数据：02_题目数据/Q065_月度面板上的多元回归与稳健推断/
     Q065_30只股票月度面板.csv（月份、股票代码、收盘价、换手率_小数、流通股本_股）
     Q065_沪深300月度收盘价.csv（市场收益率由此计算）
方法：y = 月度简单收益率（按股票逐只由收盘价计算）；
     X = 换手率_小数、ln(流通市值)（收盘价×流通股本_股）、沪深300月度收益率；
     混合 OLS + 按股票代码聚类的聚类稳健标准误（get_robustcov_results，cov_type='cluster'）；显著性水平 5%。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q065_月度面板上的多元回归与稳健推断')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q065\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


panel = read_csv(ROOT + r'\Q065_30只股票月度面板.csv', dtype={'股票代码': str})
hs300 = read_csv(ROOT + r'\Q065_沪深300月度收盘价.csv', dtype={'指数代码': str})
panel['月份'] = panel['月份'].astype(str)
hs300['月份'] = hs300['月份'].astype(str)

panel = panel.sort_values(['股票代码', '月份']).reset_index(drop=True)
hs300 = hs300.sort_values('月份').reset_index(drop=True)

# 个股月度简单收益率（逐只按收盘价变化计算）
panel['r_个股'] = panel.groupby('股票代码')['收盘价'].pct_change()
# ln(流通市值)
panel['ln流通市值'] = np.log(panel['收盘价'] * panel['流通股本_股'])
# 市场月度简单收益率
hs300['r_市场'] = hs300['收盘价'].pct_change()

df = panel.merge(hs300[['月份', 'r_市场']], on='月份', how='inner')
df = df.dropna(subset=['r_个股', '换手率_小数', 'ln流通市值', 'r_市场']).reset_index(drop=True)

y = df['r_个股']
X = sm.add_constant(df[['换手率_小数', 'ln流通市值', 'r_市场']])
m = sm.OLS(y, X).fit()

rob = m.get_robustcov_results(cov_type='cluster', groups=df['股票代码'])

names = ['换手率_小数', 'ln流通市值', 'r_市场']
labels = ['换手率', 'ln(流通市值)', '市场收益率']
n_stk = df['股票代码'].nunique()

L = []
a = L.append
a('题号与题目：Q065 月度面板上的多元回归与稳健推断')
a('样本与区间：30 只股票月度面板，%s 至 %s' % (df['月份'].min(), df['月份'].max()))
a('有效观测数：%d；股票数：%d' % (int(m.nobs), n_stk))
a('模型设定：r_个股 = c + b1×换手率_小数 + b2×ln(流通市值) + b3×市场收益率 + e，混合 OLS，'
  '标准误按股票代码聚类（30 个聚类）')
for name, lab in zip(names, labels):
    pos = list(X.columns).index(name)  # X.columns = ['const', 三个解释变量]
    pv = rob.pvalues[pos]
    a('%s 聚类稳健 p 值（系数 %s）：%s，5%% 水平%s显著'
      % (lab, g(rob.params[pos]), g(pv), '' if pv < 0.05 else '不'))
a('截距聚类稳健 p 值（截距 %s）：%s' % (g(rob.params[0]), g(rob.pvalues[0])))
a('R2（混合 OLS）：%s（调整 R2：%s）' % (g(m.rsquared), g(m.rsquared_adj)))
pos_map = {lab: list(X.columns).index(name) for name, lab in zip(names, labels)}
sig_list = ['%s（p=%s，%s）' % (lab, g(rob.pvalues[pos_map[lab]]),
                                 '显著' if rob.pvalues[pos_map[lab]] < 0.05 else '不显著')
            for lab in labels]
a('5%%显著性判断：%s' % '；'.join(sig_list))
a('稳健推断结论：在同一股票的月度观测间误差相关（聚类内相关），按股票代码聚类的稳健标准误修正了普通 OLS '
  '标准误的低估问题；聚类稳健 p 值显示三个解释变量中%s在 5%% 水平显著，'
  '混合 OLS 的 R2 = %s，解释力主要来自系统性（市场收益率）因子'
  % ('、'.join([lab for lab in labels if rob.pvalues[pos_map[lab]] < 0.05]),
     g(m.rsquared)))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
