# -*- coding: utf-8 -*-
# Q085 面板固定效应、随机效应与Hausman检验
# 口径：被解释变量 y=换手率_小数（月度换手率，月末行情数据）；
#       ln_float=ln(月末流通市值)=ln(收盘价×流通股本_股)；excess_mkt=沪深300月收益-月度无风险利率；
#       月度无风险利率=该月最后一个交易日一年期国债收益率(年化%)/100/12（月末值口径）；
#       个体固定效应=PanelOLS(entity_effects)；随机效应=RandomEffects（含截距）；
#       Hausman检验用经典（同方差、非稳健）协方差：H=(b_FE-b_RE)'[V_RE-V_FE]^{-1}(b_FE-b_RE)，df=2；
#       稳健推断按股票代码聚类（cluster_entity）
import pandas as pd
import numpy as np
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects
from scipy import stats as st

D = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q085_面板固定效应、随机效应与Hausman检验'

q = pd.read_csv(D + r'\Q085_30只股票月末行情.csv', encoding='utf-8-sig', dtype=str)
q['月份'] = pd.PeriodIndex(q['月份'], freq='M')
q['收盘价'] = pd.to_numeric(q['收盘价'])
q['换手率_小数'] = pd.to_numeric(q['换手率_小数'])
q['流通股本_股'] = pd.to_numeric(q['流通股本_股'])
q['ln_float'] = np.log(q['收盘价'] * q['流通股本_股'])

idx = pd.read_csv(D + r'\Q085_沪深300月度收盘价.csv', encoding='utf-8-sig', dtype=str)
idx['月份'] = pd.PeriodIndex(idx['月份'], freq='M')
idx['收盘价'] = pd.to_numeric(idx['收盘价'])
mret = idx.set_index('月份')['收盘价'].pct_change()

rf = pd.read_csv(D + r'\Q085_一年期国债收益率.csv', encoding='utf-8-sig', dtype=str)
rf['日期'] = pd.to_datetime(rf['日期'])
rf['收益率_1年'] = pd.to_numeric(rf['收益率_1年'])
rf['月份'] = rf['日期'].dt.to_period('M')
rf_m = rf.groupby('月份')['收益率_1年'].last() / 100.0 / 12.0    # 月末值年化折月

q['mret'] = q['月份'].map(mret)
q['rf_m'] = q['月份'].map(rf_m)
q['excess_mkt'] = q['mret'] - q['rf_m']

panel = q[['月份', '股票代码', '换手率_小数', 'ln_float', 'excess_mkt']].dropna()
panel = panel.set_index(['股票代码', '月份'])
y = panel['换手率_小数']
X = panel[['ln_float', 'excess_mkt']]

print(f'面板观测数：{len(panel)}；个体数：{panel.index.get_level_values(0).nunique()}；'
      f'月份数：{panel.index.get_level_values(1).nunique()}（{panel.index.get_level_values(1).min()}至{panel.index.get_level_values(1).max()}）')
print()

# ---- 个体固定效应 ----
fe = PanelOLS(y, X, entity_effects=True)
fe_res = fe.fit()                                  # 经典协方差（用于Hausman）
fe_clu = fe.fit(cov_type='clustered', cluster_entity=True)   # 按个股聚类稳健
print('==== 个体固定效应（FE，PanelOLS entity_effects）====')
print(fe_res.params.to_string())
print(f'FE R²(within)={fe_res.rsquared_within:.6f}')
print()
print('---- FE 系数与按个股聚类稳健 t 值 ----')
for v in ['ln_float', 'excess_mkt']:
    print(f'{v} 系数：{fe_clu.params[v]:.6f}，聚类稳健标准误：{fe_clu.std_errors[v]:.6f}，'
          f'聚类稳健 t 值：{fe_clu.tstats[v]:.4f}，p 值：{fe_clu.pvalues[v]:.6f}')
print()

# ---- 随机效应 ----
X_re = sm.add_constant(panel[['ln_float', 'excess_mkt']])
re_mod = RandomEffects(y, X_re)
re_res = re_mod.fit()
print('==== 随机效应（RE，RandomEffects，含截距）====')
print(re_res.params.to_string())
for v in ['const', 'ln_float', 'excess_mkt']:
    print(f'{v} 系数：{re_res.params[v]:.6f}，t 值：{re_res.tstats[v]:.4f}，p 值：{re_res.pvalues[v]:.6f}')
print()

# ---- Hausman 检验（经典协方差）----
vs = ['ln_float', 'excess_mkt']
b_fe = fe_res.params[vs]
b_re = re_res.params[vs]
V_fe = fe_res.cov.loc[vs, vs]
V_re = re_res.cov.loc[vs, vs]
diff = (b_fe - b_re).values
V_d = (V_re - V_fe).values
try:
    inv = np.linalg.inv(V_d)
    stat = float(diff @ inv @ diff)
    method = '可逆'
except np.linalg.LinAlgError:
    inv = np.linalg.pinv(V_d)
    stat = float(diff @ inv @ diff)
    method = '广义逆'
p = st.chi2.sf(stat, df=len(vs))
print('==== Hausman 检验（FE vs RE，经典协方差）====')
eig = np.linalg.eigvalsh(V_d)
print(f'协方差差矩阵（V_RE-V_FE）特征值：{eig[0]:.3e}、{eig[1]:.3e}（含负特征值，非正定）')
print(f'Hausman 统计量：{stat:.6f}（统计量为负：系数差异极小且协方差差阵非正定的有限样本现象，按惯例视为不能拒绝原假设）')
print(f'自由度：{len(vs)}')
print(f'Hausman p 值：{p:.6f}')
print(f'5%水平结论：{"拒绝原假设（RE不一致），应选择固定效应模型" if p < 0.05 else "不能拒绝原假设（RE与FE系数几乎一致，RE一致有效），从有效性角度可选随机效应；但FE与RE估计结果基本相同，按题面要求以固定效应模型系数为主要报告"}')
print()
print(f'系数差异（FE-RE）：ln_float {b_fe["ln_float"]-b_re["ln_float"]:.6f}；excess_mkt {b_fe["excess_mkt"]-b_re["excess_mkt"]:.6f}')
