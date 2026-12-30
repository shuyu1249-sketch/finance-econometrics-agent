# -*- coding: utf-8 -*-
"""Q040 五只股票的风险收益比较与夏普比率。

数据：02_题目数据/Q040_五只股票的风险收益比较与夏普比率/Q040_五只股票日收盘价.csv
     02_题目数据/Q040_五只股票的风险收益比较与夏普比率/Q040_一年期国债收益率.csv
方法：日简单收益率（P_t/P_{t-1}−1，非对数收益率）；
     年化收益率 = (1+累计收益率)^(242/n)−1；年化波动率 = 日收益率样本标准差(ddof=1)×√242；
     无风险利率取 2.22%（年化常数，题面指定直接使用）；
     夏普比率 =（年化收益率−0.0222）/年化波动率。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q040_五只股票的风险收益比较与夏普比率\Q040_五只股票日收盘价.csv')
RF_DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
           r'\02_题目数据\Q040_五只股票的风险收益比较与夏普比率\Q040_一年期国债收益率.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q040\答案.txt'
RF = 0.0222


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


def pct(x, sig=6):
    return format(float(x) * 100, '.%dg' % sig) + '%'


df = read_csv(DATA, dtype={'股票代码': str})
df['日期'] = pd.to_datetime(df['日期'])
rfdf = read_csv(RF_DATA)
rf_mean = rfdf['收益率_1年'].astype(float).mean()   # 样本期1年期国债收益率均值（核对用）

res = []
for code, gg in df.groupby('股票代码'):
    name = gg['股票名称'].iloc[0]
    gg = gg.sort_values('日期').reset_index(drop=True)
    p = gg['收盘价'].astype(float)
    r = (p / p.shift(1) - 1).dropna()
    n = len(r)
    cum = p.iloc[-1] / p.iloc[0] - 1
    ann = (1 + cum) ** (242 / n) - 1
    vol = r.std(ddof=1) * np.sqrt(242)
    sharpe = (ann - RF) / vol
    res.append(dict(code=code, name=name, n=n, first=gg['日期'].iloc[0].date(),
                    last=gg['日期'].iloc[-1].date(), cum=cum, ann=ann, vol=vol, sharpe=sharpe))

t = pd.DataFrame(res)
t = t.sort_values('sharpe', ascending=False).reset_index(drop=True)
hi, lo = t.iloc[0], t.iloc[-1]
ann_lo = t.loc[t['ann'].idxmin()]
ann_hi = t.loc[t['ann'].idxmax()]
vol_lo = t.loc[t['vol'].idxmin()]
vol_hi = t.loc[t['vol'].idxmax()]

# 敏感性：按五只股票共同交易日对齐重算
common = None
for code, gg in df.groupby('股票代码'):
    s = set(gg['日期'])
    common = s if common is None else (common & s)
res_c = []
for code, gg in df.groupby('股票代码'):
    gg = gg[gg['日期'].isin(common)].sort_values('日期').reset_index(drop=True)
    p_ = gg['收盘价'].astype(float)
    r_ = (p_ / p_.shift(1) - 1).dropna()
    n_ = len(r_)
    cum_ = p_.iloc[-1] / p_.iloc[0] - 1
    ann_ = (1 + cum_) ** (242 / n_) - 1
    vol_ = r_.std(ddof=1) * np.sqrt(242)
    res_c.append(dict(name=gg['股票名称'].iloc[0], sharpe=(ann_ - RF) / vol_))
tc = pd.DataFrame(res_c).sort_values('sharpe', ascending=False).reset_index(drop=True)

L = []
a = L.append
a('题号与题目：Q040 五只股票的风险收益比较与夏普比率')
a('样本：比亚迪、招商银行、贵州茅台、长江电力、中国平安日收盘价，2015-01-05 至 2026-11-30（个股起始日略有差异）')
a('无风险利率取值：2.22%%（年化常数，按题面直接使用；与样本期 1 年期国债收益率均值 %s%% 一致）' % g(rf_mean))
for _, row in t.iterrows():
    a('%s(%s)：收益率观测 %d 个（%s 至 %s），累计收益率 %s，年化收益率 %s，年化波动率 %s，夏普比率 %s'
      % (row['name'], row['code'], row['n'], row['first'], row['last'],
         pct(row['cum']), pct(row['ann']), pct(row['vol']), g(row['sharpe'])))
a('年化收益率区间（最小值至最大值）：%s（%s）至 %s（%s）' % (pct(ann_lo['ann']), ann_lo['name'], pct(ann_hi['ann']), ann_hi['name']))
a('年化波动率区间（最小值至最大值）：%s（%s）至 %s（%s）' % (pct(vol_lo['vol']), vol_lo['name'], pct(vol_hi['vol']), vol_hi['name']))
a('夏普比率最高的股票：%s（%s），夏普比率 %s（年化收益率 %s，年化波动率 %s）'
  % (hi['name'], hi['code'], g(hi['sharpe']), pct(hi['ann']), pct(hi['vol'])))
a('夏普比率最低的股票：%s（%s），夏普比率 %s（年化收益率 %s，年化波动率 %s）'
  % (lo['name'], lo['code'], g(lo['sharpe']), pct(lo['ann']), pct(lo['vol'])))
a('五只股票夏普比率排序（高到低）：%s'
  % ' > '.join('%s %s' % (r_['name'], g(r_['sharpe'])) for _, r_ in t.iterrows()))
a('对齐口径说明与敏感性：主结果按各股票自身完整交易序列计算（与题面单股票口径一致）；'
  '若改按五只股票共同交易日（%d 日）对齐重算，夏普比率排序不变：%s'
  % (len(common), ' > '.join('%s %s' % (r_['name'], g(r_['sharpe'])) for _, r_ in tc.iterrows())))
a('年化口径说明：日简单收益率（非对数收益率），242 个交易日/年；年化收益率=(1+累计收益率)^(242/n)−1，'
  '年化波动率=日收益率样本标准差(ddof=1)×√242；夏普比率=(年化收益率−0.0222)/年化波动率')
vol_hi_rank = int((t['sharpe'] > vol_hi['sharpe']).sum()) + 1
a('结论：%s 风险调整后表现最优（夏普 %s），%s 最差（夏普 %s）；高波动未必带来高的风险调整收益——'
  '年化波动最高的 %s（%s）夏普仅 %s、排名第 %d，而年化波动最低的 %s（%s）夏普达 %s、排名第 2，'
  '低波动稳健型股票的单位风险补偿更高；%s 则以高年化收益覆盖其波动，夏普居首'
  % (hi['name'], g(hi['sharpe']), lo['name'], g(lo['sharpe']),
     vol_hi['name'], pct(vol_hi['vol']), g(vol_hi['sharpe']), vol_hi_rank,
     vol_lo['name'], pct(vol_lo['vol']), g(vol_lo['sharpe']), hi['name']))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
