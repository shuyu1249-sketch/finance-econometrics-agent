# -*- coding: utf-8 -*-
# Q081 投资组合的Jensen Alpha检验
# 两只ETF分别对沪深300做CAPM时序OLS（超额收益形式），检验Jensen Alpha
# 口径：日简单收益（各自连续有效收盘价计算）；rf_daily = 一年期国债收益率(年化%)/100/242；
#       超额收益 = 日收益 - rf_daily；OLS 样本为三者日期交集（股票交易日历，国债日历完全覆盖）
import pandas as pd
import numpy as np
import statsmodels.api as sm

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q081_投资组合的Jensen Alpha检验'

etf = pd.read_csv(D + r'\Q081_两只ETF日收盘价.csv', encoding='utf-8-sig', dtype=str)
etf['日期'] = pd.to_datetime(etf['日期'])
etf['收盘价'] = pd.to_numeric(etf['收盘价'])
px = etf.pivot(index='日期', columns='基金简称', values='收盘价')

idx = pd.read_csv(D + r'\Q081_沪深300日收盘价.csv', encoding='utf-8-sig', dtype=str)
idx['日期'] = pd.to_datetime(idx['日期'])
idx['收盘价'] = pd.to_numeric(idx['收盘价'])
idx = idx.set_index('日期')['收盘价']

rf = pd.read_csv(D + r'\Q081_一年期国债收益率.csv', encoding='utf-8-sig', dtype=str)
rf['日期'] = pd.to_datetime(rf['日期'])
rf['收益率_1年'] = pd.to_numeric(rf['收益率_1年'])
rf = rf.set_index('日期')['收益率_1年']

cal = idx.index                      # 股票交易日历（国债日历为其超集，完全覆盖）
rf_c = rf.reindex(cal)               # 每个交易日均有 rf
rf_daily = rf_c / 100.0 / 242.0

rm = idx.pct_change()                # 市场日收益（按连续交易日）
rm_xs = rm - rf_daily                # 市场超额收益

names = list(px.columns)
res = {}
for nm in names:
    s = px[nm].dropna()
    ret = s.pct_change().reindex(cal)      # ETF日收益（按自身连续有效收盘价）
    d = pd.DataFrame({'r_xs': ret - rf_daily, 'rm_xs': rm_xs}).dropna()
    X = sm.add_constant(d['rm_xs'])
    m = sm.OLS(d['r_xs'], X).fit()
    res[nm] = dict(alpha=m.params['const'], alpha_p=m.pvalues['const'],
                   alpha_t=m.tvalues['const'], beta=m.params['rm_xs'],
                   beta_t=m.tvalues['rm_xs'], beta_p=m.pvalues['rm_xs'],
                   r2=m.rsquared, nobs=int(m.nobs),
                   ann_alpha=m.params['const'] * 242,
                   mean_xs_ann=d['r_xs'].mean() * 242)

for nm, r in res.items():
    print(f'==== {nm} ====')
    print(f'样本交易日数：{r["nobs"]}')
    print(f'Jensen Alpha(日频)：{r["alpha"]:.6f}')
    print(f'Alpha 年化(×242)：{r["ann_alpha"]:.6f}')
    print(f'Alpha t 值：{r["alpha_t"]:.4f}')
    print(f'Alpha p 值：{r["alpha_p"]:.6f}')
    print(f'Alpha 5%水平显著性：{"显著" if r["alpha_p"] < 0.05 else "不显著"}')
    print(f'Beta：{r["beta"]:.6f}')
    print(f'Beta t 值：{r["beta_t"]:.4f}')
    print(f'Beta p 值：{r["beta_p"]:.6f}')
    print(f'R²：{r["r2"]:.6f}')
    print(f'平均日超额收益年化(×242)：{r["mean_xs_ann"]:.6f}')
    print()

a1, a2 = res[names[0]], res[names[1]]
print('==== 比较结论 ====')
print(f'{names[0]}：Alpha={a1["alpha"]:.6f}(p={a1["alpha_p"]:.4f})，Beta={a1["beta"]:.4f}，R2={a1["r2"]:.4f}')
print(f'{names[1]}：Alpha={a2["alpha"]:.6f}(p={a2["alpha_p"]:.4f})，Beta={a2["beta"]:.4f}，R2={a2["r2"]:.4f}')
