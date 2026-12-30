# -*- coding: utf-8 -*-
"""Q038 ETF与标的指数的跟踪差异统计。

数据：02_题目数据/Q038_ETF与标的指数的跟踪差异统计/Q038_沪深300ETF日收盘价.csv
     02_题目数据/Q038_ETF与标的指数的跟踪差异统计/Q038_沪深300指数日收盘价.csv
方法：日简单收益率之差（ETF−指数）；年化跟踪误差 = 日跟踪差异样本标准差(ddof=1)×√242；
     区间累计收益率 = 期末收盘价/期初收盘价−1；Pearson 相关。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
from scipy import stats

D1 = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
      r'\02_题目数据\Q038_ETF与标的指数的跟踪差异统计\Q038_沪深300ETF日收盘价.csv')
D2 = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
      r'\02_题目数据\Q038_ETF与标的指数的跟踪差异统计\Q038_沪深300指数日收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q038\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


def pct(x, sig=6):
    return format(float(x) * 100, '.%dg' % sig) + '%'


etf = read_csv(D1, dtype={'基金代码': str})[['日期', '收盘价']].rename(columns={'收盘价': 'etf'})
idx = read_csv(D2, dtype={'指数代码': str})[['日期', '收盘价']].rename(columns={'收盘价': 'idx'})
m = etf.merge(idx, on='日期', how='inner')
m['日期'] = pd.to_datetime(m['日期'])
m = m.sort_values('日期').reset_index(drop=True)

r_e = m['etf'].pct_change()
r_i = m['idx'].pct_change()
diff = (r_e - r_i).dropna()
n = len(diff)
mean_d, std_d = diff.mean(), diff.std(ddof=1)
te = std_d * np.sqrt(242)
cum_e = m['etf'].iloc[-1] / m['etf'].iloc[0] - 1
cum_i = m['idx'].iloc[-1] / m['idx'].iloc[0] - 1
pr = stats.pearsonr(r_e.dropna(), r_i.dropna())
d_min, d_max = diff.min(), diff.max()
n_big = int((diff.abs() > 0.005).sum())
dd = pd.DataFrame({'日期': m['日期'].iloc[1:].astype(str).values, 'd': diff.values})
top5 = dd.reindex(dd['d'].abs().sort_values(ascending=False).index).head(5)
top5_str = '；'.join('%s %s' % (r_['日期'][:10], pct(r_['d'])) for _, r_ in top5.iterrows())

L = []
a = L.append
a('题号与题目：Q038 ETF与标的指数的跟踪差异统计')
a('样本：华泰柏瑞沪深300ETF(510300.SH)与沪深300指数(000300.SH)日收盘价，%s 至 %s，共同交易日 %d 个'
  % (m['日期'].iloc[0].date(), m['日期'].iloc[-1].date(), len(m)))
a('有效样本量（日收益率之差观测数）：%d' % n)
a('日跟踪差异均值（ETF 简单收益率−指数简单收益率）：%s（%s，年化约 %s）'
  % (g(mean_d), pct(mean_d), pct(mean_d * 242)))
a('日跟踪差异样本标准差（ddof=1）：%s（%s）' % (g(std_d), pct(std_d)))
a('年化跟踪误差（日差异标准差×√242）：%s（%s）' % (g(te), pct(te)))
a('ETF 区间累计收益率：%s（%s）' % (g(cum_e), pct(cum_e)))
a('指数区间累计收益率：%s（%s）' % (g(cum_i), pct(cum_i)))
a('累计收益率差额（ETF−指数）：%s 个百分点' % g((cum_e - cum_i) * 100))
a('ETF 与指数日收益率 Pearson 相关系数：%s' % g(pr[0]))
a('日跟踪差异最小值：%s（%s）；最大值：%s（%s）' % (g(d_min), pct(d_min), g(d_max), pct(d_max)))
a('|日跟踪差异|>0.5%% 的交易日数：%d 天；最极端 5 个差异日：%s' % (n_big, top5_str))
a('跟踪效果结论：年化跟踪误差 %s，高于一般宽基指数 ETF 1%%–2%% 以内的常见水平，跟踪精度一般；'
  '大幅偏离集中在市场剧烈波动阶段（最极端 5 个差异日均为 2015 年 7—8 月股市异常波动与 2016 年 1 月熔断期间，'
  'ETF 二级市场价格相对指数出现大幅折溢价与流动性冲击）。但日跟踪差异均值近似为 0（年化仅 %s，无系统性偏离），'
  '样本期 ETF 累计收益 %s 与指数 %s 仅差 %s 个百分点，日收益率相关系数 %s。'
  '总体判断：长期收益层面基本跟随指数，但短期（尤其极端行情期）跟踪偏离较大，跟踪效果中等'
  % (pct(te), pct(mean_d * 242), pct(cum_e), pct(cum_i), g(abs(cum_e - cum_i) * 100), g(pr[0])))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
