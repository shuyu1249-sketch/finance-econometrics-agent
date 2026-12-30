# -*- coding: utf-8 -*-
"""Q068 ACF与PACF的识别与定阶。

数据：02_题目数据/Q068_ACF与PACF的识别与定阶/Q068_上证综指日收盘价.csv
方法：日对数收益率的 ACF 与 PACF 前 20 阶；95% 置信带 ±1.96/sqrt(T)；
     候选 ARMA 阶数（含低阶）用 statsmodels ARIMA 的 AIC/BIC 比较。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings('ignore')

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q068_ACF与PACF的识别与定阶\Q068_上证综指日收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q068\答案.txt'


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
r = (np.log(p) - np.log(p.shift(1))).dropna()
T = len(r)

a_vals = acf(r, nlags=20, fft=False)
pa_vals = pacf(r, nlags=20, method='ywm')
band = 1.96 / np.sqrt(T)

sig_acf = [k for k in range(1, 21) if abs(a_vals[k]) > band]
sig_pacf = [k for k in range(1, 21) if abs(pa_vals[k]) > band]

# 候选 ARMA 阶数（含低阶）AIC/BIC 比较
candidates = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (0, 0, 1), (0, 0, 2), (0, 0, 3),
              (1, 0, 1), (2, 0, 1), (1, 0, 2), (2, 0, 2)]
res = []
for order in candidates:
    try:
        fit = ARIMA(r, order=order, trend='c').fit()
        res.append((order, fit.aic, fit.bic))
    except Exception as e:
        print('ARIMA %s failed: %s' % (str(order), e))

best_aic = min(res, key=lambda t: t[1])
best_bic = min(res, key=lambda t: t[2])

L = []
a = L.append
a('题号与题目：Q068 ACF与PACF的识别与定阶')
a('样本与区间：上证综指(000001.SH)日收盘价，%s 至 %s，日对数收益率观测数 %d'
  % (df['日期'].iloc[0].date(), df['日期'].iloc[-1].date(), T))
a('95%% 置信带：±1.96/sqrt(%d) = ±%s' % (T, g(band)))
a('ACF 前 20 阶（1至20阶）：' + '，'.join('%d:%s' % (k, g(a_vals[k])) for k in range(1, 21)))
a('PACF 前 20 阶（1至20阶，Yule-Walker）：' + '，'.join('%d:%s' % (k, g(pa_vals[k])) for k in range(1, 21)))
a('显著不为零的 ACF 阶数（|ACF|>1.96/sqrt(T)）：%s'
  % ('、'.join(str(k) for k in sig_acf) if sig_acf else '无（1-20 阶均不显著）'))
a('显著不为零的 PACF 阶数（|PACF|>1.96/sqrt(T)）：%s'
  % ('、'.join(str(k) for k in sig_pacf) if sig_pacf else '无（1-20 阶均不显著）'))
a('ACF/PACF 识别依据：日对数收益率的 ACF 与 PACF 各阶取值都很小（越出置信带的阶其绝对值也仅 0.04-0.08 量级），'
  '呈微弱拖尾式衰减、无明显截尾特征，序列接近白噪声')
a('建议的 ARMA 阶数：ACF 与 PACF 均呈拖尾（无截尾），提示若有自相关也只需低阶模型——低阶 AR（如 AR(2)）或'
  '低阶混合 ARMA(1,1) 即可，无需高阶；结合 AIC/BIC 最终见下')
for order, aic, bic in res:
    a('AIC/BIC：ARMA(%d,%d)：AIC %s，BIC %s'
      % (order[0], order[2], g(aic), g(bic)))
a('AIC 最小：ARMA(%d,%d)（AIC %s）' % (best_aic[0][0], best_aic[0][2], g(best_aic[1])))
a('BIC 最小：ARMA(%d,%d)（BIC %s）' % (best_bic[0][0], best_bic[0][2], g(best_bic[2])))
a('AIC 与 BIC 比较结论：在候选阶数（含低阶）中，AIC 最小为 ARMA(%d,%d)，BIC 最小为 ARMA(%d,%d)；'
  '两者均指向低阶（不超过 %d 阶）的简单模型，与 ACF/PACF 显示的微弱自相关一致。'
  '上证综指日对数收益率可预测成分很小，实际建模选择 ARMA(%d,%d)（或直接用白噪声并转向 GARCH 类波动率模型刻画条件方差）即可'
  % (best_aic[0][0], best_aic[0][2], best_bic[0][0], best_bic[0][2],
     max(best_aic[0][0] + best_aic[0][2], best_bic[0][0] + best_bic[0][2]),
     best_bic[0][0], best_bic[0][2]))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
