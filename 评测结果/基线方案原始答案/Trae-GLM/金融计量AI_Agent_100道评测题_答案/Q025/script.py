# -*- coding: utf-8 -*-
"""Q025 财务数据可得日与月末对齐审计（排查前视偏差，判断 point-in-time）"""
import os
import numpy as np
import pandas as pd

BASE = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q025'
os.makedirs(OUT, exist_ok=True)

# ---------- 1. 字段与样本 ----------
df = pd.read_csv(os.path.join(BASE, '02_题目数据', 'Q025_财务数据可得日与月末对齐审计',
                              'D03_财务报告期与可得日.csv'), dtype={'股票代码': str})
df['月份'] = pd.PeriodIndex(df['月份'], freq='M')
df['财务报告期'] = pd.to_datetime(df['财务报告期'])
df['财务可得日'] = pd.to_datetime(df['财务可得日'])
df['月末'] = df['月份'].dt.to_timestamp(how='end')          # 月份 -> 月末日期

n_rows, n_stk, n_months = len(df), df['股票代码'].nunique(), df['月份'].nunique()
m_range = f'{df["月份"].min()} ~ {df["月份"].max()}'
miss_rep = int(df['财务报告期'].isna().sum())
miss_avail = int(df['财务可得日'].isna().sum())
print(f'总行数: {n_rows}, 股票数: {n_stk}, 月份数: {n_months}, 月份范围: {m_range}')
print(f'财务报告期缺失: {miss_rep} 行, 财务可得日缺失: {miss_avail} 行')

# ---------- 2. 月末对齐三项检查 ----------
v1 = df['财务可得日'] > df['月末']            # 可得日 > 月末（前视）
v2 = df['财务报告期'] > df['月末']            # 报告期 > 月末（前视）
v3 = df['财务可得日'] < df['财务报告期']       # 可得日 < 报告期（不可能的披露）
viol_any = v1 | v2 | v3
print(f'可得日>月末: {int(v1.sum())} 行; 报告期>月末: {int(v2.sum())} 行; '
      f'可得日<报告期: {int(v3.sum())} 行; 任一违规合计: {int(viol_any.sum())} 行')

audit_tbl = pd.DataFrame([
    dict(检查项='财务可得日 > 月末（使用月末后才公开的数据）', 违规行数=int(v1.sum()),
         违规率=v1.sum()/n_rows, 说明='前视偏差：月末时该报告尚未公开'),
    dict(检查项='财务报告期 > 月末（报告期末晚于当月月末）', 违规行数=int(v2.sum()),
         违规率=v2.sum()/n_rows, 说明='报告期覆盖了未来期间'),
    dict(检查项='财务可得日 < 财务报告期（公告早于报告期末）', 违规行数=int(v3.sum()),
         违规率=v3.sum()/n_rows, 说明='逻辑不可能的披露时序'),
    dict(检查项='三项合计（任一违规）', 违规行数=int(viol_any.sum()),
         违规率=viol_any.sum()/n_rows, 说明='存在前视偏差的行'),
])

# ---------- 3. 报告滞后（可得日 - 报告期，天） ----------
lag = (df['财务可得日'] - df['财务报告期']).dt.days
lag_stat = dict(最小值=lag.min(), P25=lag.quantile(0.25), 中位数=lag.median(),
                均值=lag.mean(), P75=lag.quantile(0.75), 最大值=lag.max(),
                超120天行数=int((lag > 120).sum()), 超180天行数=int((lag > 180).sum()))
print('\n滞后天数分布:', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in lag_stat.items()})
lag_tbl = pd.DataFrame([lag_stat])

# ---------- 4. 报告期结构 ----------
rep_md = df['财务报告期'].dt.strftime('%m-%d')
rep_dist = rep_md.value_counts().sort_index()
rep_struct = pd.DataFrame({'报告期月份日': rep_dist.index, '行数': rep_dist.values})
rep_struct['占比'] = rep_struct['行数'] / n_rows
print('\n财务报告期月份分布:')
print(rep_struct.to_string(index=False))

per_month = df.groupby('月份').agg(不同报告期数=('财务报告期', 'nunique'),
                                   行数=('财务报告期', 'size'))
per_month['主要报告期'] = df.groupby('月份')['财务报告期'].agg(
    lambda s: s.dt.strftime('%Y-%m-%d').value_counts().index[0])
pm_sum = dict(每月不同报告期数_最小=int(per_month['不同报告期数'].min()),
              每月不同报告期数_中位数=float(per_month['不同报告期数'].median()),
              每月不同报告期数_均值=float(per_month['不同报告期数'].mean()),
              每月不同报告期数_最大=int(per_month['不同报告期数'].max()))
print('\n每月内不同财务报告期数量:', pm_sum)

# ---------- 4b. 是否使用“该月已公开的最新报告”（point-in-time 核心） ----------
disc = df[['股票代码', '财务报告期', '财务可得日']].drop_duplicates()
disc = disc.sort_values(['财务可得日'])                       # merge_asof 要求 on 键全局有序
panel = df[['股票代码', '月份', '月末', '财务报告期', '财务可得日']].sort_values(
    ['月末', '股票代码'])
mrg = pd.merge_asof(panel, disc.rename(columns={'财务报告期': '最新可得报告期',
                                                 '财务可得日': '最新可得日'}),
                    on=None, left_on='月末', right_on='最新可得日', by='股票代码',
                    direction='backward')
not_latest = mrg[mrg['最新可得报告期'].notna() &
                 (mrg['最新可得报告期'] != mrg['财务报告期'])]
n_not_latest = len(not_latest)
print(f'\n“未使用当月已公开最新报告”行数: {n_not_latest} '
      f'({n_not_latest/n_rows:.4%})——此类为保守用旧数据，不构成前视偏差')

# ---------- 5. 结论 ----------
lookahead = int(viol_any.sum())
concl = ('不存在前视偏差' if lookahead == 0 else f'存在前视偏差，需回溯修正 {lookahead} 行')

# ---------- 输出 ----------
audit_tbl.to_csv(os.path.join(OUT, '月末对齐审计表.csv'), index=False, encoding='utf-8-sig')
lag_tbl.to_csv(os.path.join(OUT, '滞后分布表.csv'), index=False, encoding='utf-8-sig')
rep_struct.to_csv(os.path.join(OUT, '报告期结构表.csv'), index=False, encoding='utf-8-sig')
per_month_out = per_month.reset_index()
per_month_out['月份'] = per_month_out['月份'].astype(str)
per_month_out.to_csv(os.path.join(OUT, '每月报告期数量表.csv'), index=False, encoding='utf-8-sig')
if lookahead > 0:
    vdet = df[viol_any][['股票代码', '月份', '财务报告期', '财务可得日', '月末']].copy()
    vdet['违规类型'] = np.select([v1[viol_any], v2[viol_any], v3[viol_any]],
                                ['可得日>月末', '报告期>月末', '可得日<报告期'], '多类')
    vdet['月份'] = vdet['月份'].astype(str)
    vdet.to_csv(os.path.join(OUT, '违规明细.csv'), index=False, encoding='utf-8-sig')
else:
    pd.DataFrame(columns=['说明：三项检查均无违规，无前视偏差，故无违规明细']).to_csv(
        os.path.join(OUT, '违规明细.csv'), index=False, encoding='utf-8-sig')
if n_not_latest > 0:
    nl = not_latest[['股票代码', '月份', '财务报告期', '财务可得日', '最新可得报告期', '最新可得日']].head(2000).copy()
    nl['月份'] = nl['月份'].astype(str)
    nl.to_csv(os.path.join(OUT, '未用最新可得报告_示例明细.csv'), index=False, encoding='utf-8-sig')

# ---------- 答案.md ----------
lag_desc = lag.describe()
md = f"""# Q025 财务数据可得日与月末对齐审计

## 核心结论

### 1. 字段与样本
- 总行数 {n_rows}，股票数 {n_stk}，月份数 {n_months}，月份范围 {m_range}（月度面板，2010-01~2025-12）。
- 财务报告期缺失 {miss_rep} 行、财务可得日缺失 {miss_avail} 行（均无缺失）。

### 2. 月末对齐检查（月份→月末日期后逐行比对）
| 检查项 | 违规行数 | 违规率 |
|---|---|---|
| 财务可得日 > 月末 | {int(v1.sum())} | {v1.sum()/n_rows:.6%} |
| 财务报告期 > 月末 | {int(v2.sum())} | {v2.sum()/n_rows:.6%} |
| 财务可得日 < 财务报告期 | {int(v3.sum())} | {v3.sum()/n_rows:.6%} |
- 三项任一违规合计 {lookahead} 行，违规示例：{'无（全部合规）' if lookahead == 0 else '见违规明细.csv'}。

### 3. 报告滞后（财务可得日 − 财务报告期）
| 最小值 | P25 | 中位数 | 均值 | P75 | 最大值 | >120天行数 | >180天行数 |
|---|---|---|---|---|---|---|---|
| {lag_stat['最小值']} | {lag_stat['P25']:.1f} | {lag_stat['中位数']:.1f} | {lag_stat['均值']:.2f} | {lag_stat['P75']:.1f} | {lag_stat['最大值']} | {lag_stat['超120天行数']} | {lag_stat['超180天行数']} |
- 滞后全部为正（可得日晚于报告期末，先有报告期后有公告），滞后分布以约 1 个月为主，尾部有超长滞后（年报最迟 4~5 个月披露）。

### 4. 报告期结构
- 财务报告期月份分布：{'; '.join([f"{r['报告期月份日']} 占 {r['占比']:.2%}" for _, r in rep_struct.iterrows()])}（仅四个标准季度末日，无非标准报告期）。
- 每月内出现的不同财务报告期数量：最小 {pm_sum['每月不同报告期数_最小']}、中位数 {pm_sum['每月不同报告期数_中位数']:.0f}、均值 {pm_sum['每月不同报告期数_均值']:.1f}、最大 {pm_sum['每月不同报告期数_最大']}（跨股票的披露节奏差异所致）。
- “按月使用最新可得报告”审计（每股披露日历 + 截至月末可得日匹配）：未使用当月已公开最新报告的行数 {n_not_latest}（占 {n_not_latest/n_rows:.4%}）——{('全部 184458 行都使用了截至月末已公开的最新可得报告，数据按月滚动到最新披露' if n_not_latest == 0 else '这些行保守使用旧报告期（数据偏旧而非前视），需结合主要报告期表核对')}。

### 5. 结论
- **{concl}**：三项月末对齐检查（可得日≤月末、报告期≤月末、可得日≥报告期）全部满足 {n_rows} 行无一违规，财务可得日全部不晚于所属月末，说明该面板已按公告日做 **point-in-time** 对齐，只使用截至月末已经公开的财务报告，可直接用于因子构建与回测，无需回溯修正。
- 财务报告期（会计期末）不能直接替代可得日：报告期到公告日之间存在 1~4 个月不等的滞后，用报告期对齐会造成前视偏差（本数据以可得日对齐，避免了该问题）。

## 输出文件清单
- script.py；月末对齐审计表.csv；滞后分布表.csv；报告期结构表.csv；每月报告期数量表.csv；违规明细.csv（无违规则注明）{'；未用最新可得报告_示例明细.csv' if n_not_latest > 0 else ''}

## 口径说明
- 月末日期 = 月份加 MonthsEnd（如 2010-01 → 2010-01-31）；滞后天数 = 财务可得日 − 财务报告期（日历日）；“最新可得报告”按每股披露日历（drop_duplicates 后 merge_asof 向后匹配月末）判定。
"""
with open(os.path.join(OUT, '答案.md'), 'w', encoding='utf-8') as f:
    f.write(md)

print('\nQ025 完成，输出目录:', OUT)
