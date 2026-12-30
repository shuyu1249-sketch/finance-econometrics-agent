# -*- coding: utf-8 -*-
"""Q062 多重共线性与VIF诊断。

数据：02_题目数据/Q062_多重共线性与VIF诊断/
     Q062_上汽集团日行情.csv（收盘价、换手率_小数）
     Q062_沪深300日收盘价.csv、Q062_汽车行业指数日收盘价.csv
方法：y=上汽集团日简单收益率；X1=沪深300日收益率、X2=汽车行业指数日收益率、X3=换手率_小数一阶差分；
     VIF_j = 1/(1-R2_j)（每个 X 对其余两个回归）；条件数 = np.linalg.cond(设计矩阵含常数项)。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q062_多重共线性与VIF诊断')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q062\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


saic = read_csv(ROOT + r'\Q062_上汽集团日行情.csv', dtype={'股票代码': str})
hs300 = read_csv(ROOT + r'\Q062_沪深300日收盘价.csv', dtype={'指数代码': str})
auto = read_csv(ROOT + r'\Q062_汽车行业指数日收盘价.csv')

for d in (saic, hs300, auto):
    d['日期'] = pd.to_datetime(d['日期'])
saic = saic.sort_values('日期').reset_index(drop=True)
hs300 = hs300.sort_values('日期').reset_index(drop=True)
auto = auto.sort_values('日期').reset_index(drop=True)

# 各自先按交易日计算日简单收益率与换手率一阶差分，再按日期内连接合并
saic['r_上汽'] = saic['收盘价'].pct_change()
saic['d换手率'] = saic['换手率_小数'].diff()
hs300['r_沪深300'] = hs300['收盘价'].pct_change()
auto['r_汽车行业'] = auto['收盘价'].pct_change()

df = (saic[['日期', 'r_上汽', 'd换手率']]
      .merge(hs300[['日期', 'r_沪深300']], on='日期', how='inner')
      .merge(auto[['日期', 'r_汽车行业']], on='日期', how='inner')
      .dropna()
      .reset_index(drop=True))

y = df['r_上汽']
X = df[['r_沪深300', 'r_汽车行业', 'd换手率']]


def vif_of(xj, others):
    res = sm.OLS(xj, sm.add_constant(others)).fit()
    return 1.0 / (1.0 - res.rsquared)


vif_m = vif_of(X['r_沪深300'], X[['r_汽车行业', 'd换手率']])
vif_i = vif_of(X['r_汽车行业'], X[['r_沪深300', 'd换手率']])
vif_t = vif_of(X['d换手率'], X[['r_沪深300', 'r_汽车行业']])
vifs = [vif_m, vif_i, vif_t]
vif_max = max(vifs)
vif_mean = np.mean(vifs)

# 条件数：设计矩阵（含常数项）
Xc = np.column_stack([np.ones(len(df)), X['r_沪深300'].values, X['r_汽车行业'].values, X['d换手率'].values])
cond = np.linalg.cond(Xc)

# 参考回归（口径说明用）
m = sm.OLS(y, sm.add_constant(X)).fit()
corr_mi = np.corrcoef(X['r_沪深300'], X['r_汽车行业'])[0, 1]

severe = vif_max > 10

L = []
a = L.append
a('题号与题目：Q062 多重共线性与VIF诊断')
a('样本与区间：上汽集团(600104.SH)日行情与指数行情，%s 至 %s，有效回归观测数 %d'
  % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date(), len(df)))
a('被解释变量：上汽集团日简单收益率；解释变量：沪深300日收益率、汽车行业指数日收益率、换手率_小数一阶差分')
a('VIF（沪深300收益率）：%s' % g(vif_m))
a('VIF（汽车行业指数收益率）：%s' % g(vif_i))
a('VIF（换手率一阶差分）：%s' % g(vif_t))
a('最大 VIF：%s（对应变量：%s）'
  % (g(vif_max), ['沪深300收益率', '汽车行业指数收益率', '换手率一阶差分'][vifs.index(vif_max)]))
a('平均 VIF：%s' % g(vif_mean))
a('条件数（设计矩阵含常数项，np.linalg.cond，2-范数）：%s' % g(cond))
a('沪深300收益率与汽车行业指数收益率相关系数：%s' % g(corr_mi))
a('多重共线性结论：%s。三个解释变量 VIF 分别为 %s、%s、%s，最大 VIF = %s %s 10、平均 VIF = %s %s 10，'
  '解释变量之间不存在严重（VIF>10）的多重共线性；共线性主要来自沪深300与汽车行业指数收益率的高度相关（r = %s），'
  '但程度温和。条件数 %s 偏大主要由常数项（量级 1）与收益率/换手率差分（量级 1e-2）的量纲差异贡献，'
  '不宜单独作为严重共线性证据。总体上回归系数估计仍然可靠'
  % ('多重共线性不严重' if not severe else '存在严重多重共线性',
     g(vif_m), g(vif_i), g(vif_t), g(vif_max), '>' if severe else '<', g(vif_mean),
     '>' if severe else '<', g(corr_mi), g(cond)))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
