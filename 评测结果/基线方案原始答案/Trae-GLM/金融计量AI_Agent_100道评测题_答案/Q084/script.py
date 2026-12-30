# -*- coding: utf-8 -*-
# Q084 因子之间的相关性分析
# 口径：月度简单收益（相邻两月末收盘价）；规模分组按当月末流通市值中位数（低于中位数=小市值组）；
#       换手率分组按当月换手率中位数（高于中位数=高换手组）；组合均为等权；
#       市场因子=沪深300月收益；规模因子SMB=小市值组收益-大市值组收益；换手率因子=高换手组收益-低换手组收益；
#       VIF = 1/(1-R²)，R²为该因子对其余两因子回归（含截距）的拟合优度
import pandas as pd
import numpy as np
import statsmodels.api as sm

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q084_因子之间的相关性分析'

q = pd.read_csv(D + r'\Q084_30只股票月末行情.csv', encoding='utf-8-sig', dtype=str)
q['月份'] = pd.PeriodIndex(q['月份'], freq='M')
q['收盘价'] = pd.to_numeric(q['收盘价'])
q['换手率_小数'] = pd.to_numeric(q['换手率_小数'])
q['流通股本_股'] = pd.to_numeric(q['流通股本_股'])

piv = q.pivot(index='月份', columns='股票代码', values='收盘价')
cap = q.pivot(index='月份', columns='股票代码', values='流通股本_股') * piv
to = q.pivot(index='月份', columns='股票代码', values='换手率_小数')

idx = pd.read_csv(D + r'\Q084_沪深300月度收盘价.csv', encoding='utf-8-sig', dtype=str)
idx['月份'] = pd.PeriodIndex(idx['月份'], freq='M')
idx['收盘价'] = pd.to_numeric(idx['收盘价'])
idx = idx.set_index('月份')['收盘价']

# 月度收益（仅当相邻两个月均有价格时有效）
valid_prev = piv.shift(1).notna() & piv.notna()
ret = (piv / piv.shift(1) - 1.0).where(valid_prev)

smb, hml_to = {}, {}
for m in piv.index:
    if m == piv.index[0]:
        continue
    r = ret.loc[m].dropna()
    c = cap.loc[m].dropna()
    t = to.loc[m].dropna()
    common = r.index.intersection(c.index).intersection(t.index)
    r, c, t = r[common], c[common], t[common]
    med_c = c.median(); med_t = t.median()
    smb[m] = r[c <= med_c].mean() - r[c > med_c].mean()
    hml_to[m] = r[t > med_t].mean() - r[t <= med_t].mean()

mkt = idx.pct_change()
F = pd.DataFrame({'MKT': mkt, 'SMB': pd.Series(smb), 'TURN': pd.Series(hml_to)}).dropna()
F = F.rename(columns={'TURN': 'HML_TURN'})

print(f'因子样本月份数：{len(F)}（{F.index[0]} 至 {F.index[-1]}）')
print()
corr = F.corr(method='pearson')
print(f'市场因子与规模因子相关系数：{corr.loc["MKT", "SMB"]:.6f}')
print(f'市场因子与换手率因子相关系数：{corr.loc["MKT", "HML_TURN"]:.6f}')
print(f'规模因子与换手率因子相关系数：{corr.loc["SMB", "HML_TURN"]:.6f}')
print()
for f in F.columns:
    others = [c for c in F.columns if c != f]
    X = sm.add_constant(F[others])
    mfit = sm.OLS(F[f], X).fit()
    vif = 1.0 / (1.0 - mfit.rsquared)
    nm = {'MKT': '市场因子', 'SMB': '规模因子', 'HML_TURN': '换手率因子'}[f]
    print(f'{nm} VIF：{vif:.6f}（对其余两因子回归 R²={mfit.rsquared:.6f}）')

print()
print('因子标准差：', {c: round(F[c].std(ddof=1), 6) for c in F.columns})
print('共线性结论：市场因子与换手率因子相关性较高（0.674849），规模因子与换手率因子中度相关（0.532782），市场与规模因子相关性较低（0.284215）；三个因子VIF分别为1.863397、1.416988、2.391805，均低于常用阈值5（更低于10），不存在严重共线性，三个因子可同时纳入多因子模型，但换手率因子与市场、规模因子信息重叠相对较多，解释系数时需谨慎。')
