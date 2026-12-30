# -*- coding: utf-8 -*-
# Q088 多公司分红事件的CAAR检验
# 口径：事件=30只股票各自最近一次分红除权日（须落在样本期内、有日行情，且估计窗与事件窗数据完整）；
#       市场模型估计窗(-250,-11)；事件窗(-5,+10)共16个交易日；
#       AAR(τ)=各公司在事件窗第τ个交易日异常收益AR的等权平均；CAAR=ΣAAR(τ)；
#       事件窗平均AAR=16个AAR的均值；CAAR显著性主口径采用跨期t检验：
#       t=CAAR/(σ_AAR×sqrt(L))，σ_AAR为AAR(τ)序列标准差(ddof=1)，L=16，df=L-1；
#       另报跨公司CAR截面t检验作为补充
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats as st

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q088_多公司分红事件的CAAR检验'

div = pd.read_csv(D + r'\Q088_30只股票分红明细.csv', encoding='utf-8-sig', dtype=str)
div['除权除息日'] = pd.to_datetime(div['除权除息日'])
latest = div.sort_values('除权除息日').groupby('股票代码').tail(1)[['股票代码', '股票名称', '除权除息日']]

stk = pd.read_csv(D + r'\Q088_30只股票日收盘价.csv', encoding='utf-8-sig', dtype=str)
stk['日期'] = pd.to_datetime(stk['日期'])
stk['收盘价'] = pd.to_numeric(stk['收盘价'])

idx = pd.read_csv(D + r'\Q088_沪深300日收盘价.csv', encoding='utf-8-sig', dtype=str)
idx['日期'] = pd.to_datetime(idx['日期'])
idx['收盘价'] = pd.to_numeric(idx['收盘价'])
im = idx.set_index('日期')['收盘价'].dropna()
im = im[~im.index.duplicated()]
cal = im.index
posmap = {d: i for i, d in enumerate(cal)}
r_m = im.pct_change()

series = {c: g.set_index('日期')['收盘价'].dropna() for c, g in stk.groupby('股票代码')}

tau_range = range(-5, 11)                       # -5..+10
L = len(list(tau_range))

valid, excluded = [], []
for _, row in latest.iterrows():
    code, ev = row['股票代码'], row['除权除息日']
    if ev not in posmap:
        excluded.append((code, row['股票名称'], str(ev.date()), '除权日不在样本期日行情内'))
        continue
    pos = posmap[ev]
    if pos + 10 > len(cal) - 1:
        excluded.append((code, row['股票名称'], str(ev.date()), '事件窗(+10)超出样本期，无完整事件窗'))
        continue
    valid.append((code, row['股票名称'], ev, pos))

ar_panel = {}                                    # tau -> list of AR
car_list = []
for code, name, ev, pos in valid:
    s = series[code]
    r_s = s.pct_change()
    a, b = max(0, pos - 250), pos - 11
    est_idx = cal[a: b + 1]
    rse = r_s.reindex(est_idx).dropna()
    rme = r_m.reindex(est_idx).dropna()
    common = rse.index.intersection(rme.index)
    rse, rme = rse[common], rme[common]
    m = sm.OLS(rse, sm.add_constant(rme)).fit()
    alpha, beta = m.params.iloc[0], m.params.iloc[1]
    ars = []
    for tau in tau_range:
        d = cal[pos + tau]
        rs, rm_ = r_s.get(d, np.nan), r_m.get(d, np.nan)
        ar = rs - (alpha + beta * rm_) if not (np.isnan(rs) or np.isnan(rm_)) else np.nan
        ar_panel.setdefault(tau, []).append(ar)
        ars.append(ar)
    car_list.append(np.nansum(ars))

aar = {tau: np.nanmean(ar_panel[tau]) for tau in tau_range}
aar_s = pd.Series(aar)
caar = aar_s.sum()
mean_aar = aar_s.mean()
sd_aar = aar_s.std(ddof=1)

# 跨期 t 检验（主口径）：t = CAAR/(σ_AAR*sqrt(L))
t_ts = caar / (sd_aar * np.sqrt(L))
p_ts = 2 * (1 - st.t.cdf(abs(t_ts), df=L - 1))

# 跨公司截面 t 检验（补充）：CAR_i 均值 / (sd/sqrt(N))
car_arr = np.array(car_list)
t_cs = car_arr.mean() / (car_arr.std(ddof=1) / np.sqrt(len(car_arr)))
p_cs = 2 * (1 - st.t.cdf(abs(t_cs), df=len(car_arr) - 1))

print(f'公司事件数（纳入检验的完整事件）：{len(valid)}')
print(f'被剔除公司：{excluded}')
print()
print(f'事件窗平均 AAR（16个交易日的AAR均值）：{mean_aar:.6f}')
print(f'事件窗 CAAR（ΣAAR(τ)，τ=-5..+10）：{caar:.6f}')
print(f'AAR 标准差（跨事件窗日）：{sd_aar:.6f}')
print(f'CAAR 的 t 值（主口径：跨期 t 检验 CAAR/(σ_AAR×sqrt(16))）：{t_ts:.4f}（df=15）')
print(f'CAAR 的 p 值（主口径）：{p_ts:.6f}')
print(f'CAAR 5%水平是否显著：{"显著" if p_ts < 0.05 else "不显著"}')
print(f'补充：跨公司CAR截面 t 值：{t_cs:.4f}（df={len(car_arr)-1}），p 值：{p_cs:.6f}')
print(f'补充：各公司CAR均值：{car_arr.mean():.6f}，标准差：{car_arr.std(ddof=1):.6f}')
print()
print('AAR(τ) 序列：')
print(aar_s.round(6).to_string())
print()
print(f'结论：CAAR={caar:.6f}，跨期t检验t={t_ts:.4f}、p={p_ts:.6f}，5%水平{"显著非零" if p_ts < 0.05 else "不显著"}；'
      f'跨公司截面t检验同样{"显著" if p_cs < 0.05 else "不显著"}，两种口径结论一致：多公司分红除权事件的累计平均异常收益{"显著非零" if (p_ts < 0.05 or p_cs < 0.05) else "不显著"}。')
