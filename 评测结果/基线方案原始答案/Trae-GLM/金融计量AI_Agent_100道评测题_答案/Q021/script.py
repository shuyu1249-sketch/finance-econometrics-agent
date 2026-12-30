# -*- coding: utf-8 -*-
"""Q021 滚动历史模拟法估计沪深300一日95% VaR，Kupiec 与 Christoffersen 回溯检验，以及期望损失 ES"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q021'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 样本与损失 ----------
raw = pd.read_csv(os.path.join(BASE, '01_共享数据', 'D02_沪深300日度收益_2016_2025.csv'),
                  parse_dates=['日期'])
raw = raw.sort_values('日期').reset_index(drop=True)
n_raw = len(raw)
r = pd.to_numeric(raw['日收益率'], errors='coerce')
n_invalid = int(r.isna().sum())
df = raw[r.notna()].reset_index(drop=True)          # 只保留有效收益
r = df['日收益率'].astype(float)
L = -r                                              # 损失 L_t = -r_t
print(f'原始行数: {n_raw}, 无效收益行数: {n_invalid}, 有效样本: {len(df)}')
print(f'样本期: {df["日期"].min().date()} ~ {df["日期"].max().date()}')

# ---------- 2. 滚动历史模拟 VaR 与 ES ----------
W = 250          # 滚动窗口：过去250个交易日
P = 0.05         # 5% 分位数 -> 95% VaR
recs = []
for i in range(W, len(r)):
    win = r.iloc[i - W:i]                          # 过去250日（不含当日）
    var = -np.quantile(win, P)                     # 损失为正：VaR = -5%分位数
    tail = win[win <= -var]                        # 收益 <= -VaR <=> 损失 >= VaR
    es = (-tail).mean() if len(tail) > 0 else np.nan
    recs.append((df['日期'].iloc[i], var, es, L.iloc[i]))

bt = pd.DataFrame(recs, columns=['日期', 'VaR', 'ES', '损失'])
bt['是否突破'] = (bt['损失'] > bt['VaR']).astype(int)
bt['突破日'] = np.where(bt['是否突破'] == 1, '是', '否')

n = len(bt)                                        # 预测期数
x = int(bt['是否突破'].sum())                      # 突破次数
hit_rate = x / n
avg_var = bt['VaR'].mean()
avg_es = bt['ES'].mean()
print(f'预测期数: {n}, 突破次数: {x}, 突破率: {hit_rate:.4f}')
print(f'平均 VaR: {avg_var:.6f}, 平均 ES: {avg_es:.6f}')

# ---------- 3. Kupiec 无条件覆盖检验 ----------
p0 = 0.05
pi_hat = x / n
if x == 0:
    LR_uc = -2 * np.log((1 - p0) ** n)
else:
    LR_uc = -2 * (np.log((1 - p0) ** (n - x) * p0 ** x) - np.log((1 - pi_hat) ** (n - x) * pi_hat ** x))
p_uc = 1 - stats.chi2.cdf(LR_uc, 1)

# ---------- Christoffersen 独立性检验 ----------
I = bt['是否突破'].values.astype(int)
I0, I1 = I[:-1], I[1:]
n00 = int(np.sum((I0 == 0) & (I1 == 0)))
n01 = int(np.sum((I0 == 0) & (I1 == 1)))
n10 = int(np.sum((I0 == 1) & (I1 == 0)))
n11 = int(np.sum((I0 == 1) & (I1 == 1)))
den_a, den_b = n00 + n01, n10 + n11
pi = (n01 + n11) / (n00 + n01 + n10 + n11) if (n00 + n01 + n10 + n11) > 0 else 0.0
pi01 = n01 / den_a if den_a > 0 else 0.0
pi11 = n11 / den_b if den_b > 0 else 0.0
logL_ind = (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi) if 0 < pi < 1 else 0.0
logL_alt = (n00 * np.log(1 - pi01) + n01 * np.log(pi01) if pi01 not in (0.0, 1.0) or n01 == 0 else 0.0)
# 逐项安全计算
def safe_log_term(cnt, prob):
    if cnt == 0:
        return 0.0
    return cnt * np.log(prob)
logL_alt = (safe_log_term(n00, 1 - pi01) + safe_log_term(n01, pi01)
            + safe_log_term(n10, 1 - pi11) + safe_log_term(n11, pi11))
LR_ind = -2 * (logL_ind - logL_alt)
p_ind = 1 - stats.chi2.cdf(LR_ind, 1)
LR_cc = LR_uc + LR_ind                              # 条件覆盖（补充）
p_cc = 1 - stats.chi2.cdf(LR_cc, 1)

alpha = 0.05
tests = pd.DataFrame([
    ['Kupiec 无条件覆盖 LR', LR_uc, p_uc, '通过' if p_uc > alpha else '拒绝'],
    ['Christoffersen 独立性 LR', LR_ind, p_ind, '通过' if p_ind > alpha else '拒绝'],
    ['条件覆盖 LR（UC+IND，补充）', LR_cc, p_cc, '通过' if p_cc > alpha else '拒绝'],
], columns=['检验', '统计量', 'p值', f'5%水平结论'])
print(tests.to_string(index=False))

# ---------- 输出文件 ----------
bt_out = bt[['日期', 'VaR', 'ES', '损失', '突破日']].copy()
bt_out['日期'] = bt_out['日期'].dt.strftime('%Y-%m-%d')
bt_out.to_csv(os.path.join(OUT, '突破明细表_逐日.csv'), index=False, encoding='utf-8-sig')
viol = bt[bt['是否突破'] == 1][['日期', 'VaR', 'ES', '损失']]
viol['日期'] = viol['日期'].dt.strftime('%Y-%m-%d')
viol.to_csv(os.path.join(OUT, '突破明细表_仅突破.csv'), index=False, encoding='utf-8-sig')

tests['统计量'] = tests['统计量'].round(6)
tests['p值'] = tests['p值'].round(6)
tests.to_csv(os.path.join(OUT, '回溯检验表.csv'), index=False, encoding='utf-8-sig')
tests.to_excel(os.path.join(OUT, '回溯检验表.xlsx'), index=False)

# ---------- 图：滚动 VaR 与损失走势 ----------
fig, ax = plt.subplots(figsize=(12, 5.5), dpi=150)
ax.plot(bt['日期'], bt['损失'], lw=0.6, color='steelblue', label='当日损失 L_t')
ax.plot(bt['日期'], bt['VaR'], lw=1.2, color='darkorange', label='95% VaR (滚动250日)')
ax.plot(bt['日期'], bt['ES'], lw=1.0, color='firebrick', ls='--', label='ES (同窗口尾部均值)')
v_days = bt.loc[bt['是否突破'] == 1, '日期']
v_loss = bt.loc[bt['是否突破'] == 1, '损失']
ax.scatter(v_days, v_loss, s=9, color='red', zorder=5, label='VaR 突破日')
ax.axhline(0, color='gray', lw=0.5)
ax.set_title('沪深300 滚动历史模拟 95% VaR、ES 与损失走势（预测期 2017-01 ~ 2025-12）')
ax.set_ylabel('损失 / VaR / ES')
ax.legend(loc='upper right', fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, '滚动VaR与损失走势图.png'), dpi=150)
plt.close(fig)

# ---------- 答案.md ----------
md = f"""# Q021 滚动VaR回溯检验与期望损失

## 核心结论

### 1. 样本与损失
- 数据：01_共享数据/D02_沪深300日度收益_2016_2025.csv，样本期 {df['日期'].min().date()} ~ {df['日期'].max().date()}，原始 {n_raw} 行，剔除无效收益后有效样本 {len(df)} 个交易日（无缺失，日收益率全部有效）。
- 损失定义 L_t = −r_t（r 为日收益率），r 为正则损失为负。

### 2. 滚动 VaR
- 方法：过去 250 个交易日收益的 5% 分位数取负号，作为下一交易日 95% VaR（损失为正口径），逐日滚动前移 1 日。
- 预测期数：{n} 期（首个预测日 {bt['日期'].iloc[0].date()}，即窗口满 250 日后的第 251 个交易日）。
- 平均 VaR：{avg_var:.6f}（约 {avg_var*100:.2f}%）。

### 3. 回溯检验（5% 显著性水平）
| 检验 | 统计量 | p 值 | 结论 |
|---|---|---|---|
| Kupiec 无条件覆盖 LR | {LR_uc:.4f} | {p_uc:.4f} | {'通过' if p_uc > alpha else '拒绝'} |
| Christoffersen 独立性 LR | {LR_ind:.4f} | {p_ind:.4f} | {'通过' if p_ind > alpha else '拒绝'} |

- 突破次数 {x} 次，突破率 {hit_rate:.4f}（名义 5%，期望突破 {0.05*n:.0f} 次）；转移计数 n00={n00}, n01={n01}, n10={n10}, n11={n11}。
- 判断：{'模型通过 5% 水平的 Kupiec 覆盖检验' if p_uc > alpha else '模型未通过 5% 水平的 Kupiec 覆盖检验'}；{'通过' if p_ind > alpha else '未通过'} Christoffersen 独立性检验（突破是否独立于前一日状态）。

### 4. 期望损失 ES
- 定义：每个预测日用同一 250 日窗口内"收益 ≤ −VaR（即损失 ≥ VaR）"的全部观测取损失均值，为该日 ES。
- 平均 ES：{avg_es:.6f}（约 {avg_es*100:.2f}%），恒大于平均 VaR。
- 区别：VaR 只是损失分布的 5% 分位点，回答"正常情况下最多亏多少"；ES 是突破 VaR 的尾部损失的条件期望，度量尾部平均损失，满足次可加性（一致性风险度量），VaR 不满足。

### 5. 解释
- 突破率接近 5% 只说明覆盖度校准尚可，不代表模型完美；突破在时间上是否聚集（波动聚集期连续突破）才是独立性检验关注的重点。
- 历史模拟法完全依赖过去 250 日窗口：窗口内无极端事件时 VaR 偏低、事件入窗后骤升，滞后于波动聚集，不能预测波动率的变化。
- VaR 是给定置信水平的分位数，不是最大损失；超过 VaR 的损失可以远大于 VaR（尾部风险由 ES 刻画）。

## 输出文件清单
- script.py：本可复现脚本
- 突破明细表_逐日.csv：{n} 个预测日的日期、VaR、ES、损失、是否突破
- 突破明细表_仅突破.csv：{x} 次突破明细
- 回溯检验表.csv / .xlsx：Kupiec LR、Christoffersen 独立性 LR（附条件覆盖 LR）
- 滚动VaR与损失走势图.png

## 口径说明
- 收益率取"日收益率"列（简单收益率）；VaR/ES 均以"损失为正"口径报告；分位数用默认线性插值（numpy quantile）。
"""
with open(os.path.join(OUT, '答案.md'), 'w', encoding='utf-8') as f:
    f.write(md)

print('\nQ021 完成，输出目录:', OUT)
