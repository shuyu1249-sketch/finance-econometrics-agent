# -*- coding: utf-8 -*-
"""Q006 等权与市值加权投资组合收益比较
数据：
  01_共享数据/D03_上市公司月度面板.csv（usecols 只读所需列）
  02_题目数据/Q006_等权与市值加权投资组合收益比较/D10_停牌与退市事件.csv
口径要点：
  - 固定样本 = 面板内全部 1786 只股票，不按历史表现挑选
  - 每月成分 = 当月有有效月收益的股票；缺失收益不填 0，按不参与处理并统计缺失条数
  - 等权 w = 1/N_t；市值加权 w = 上月末流通市值 / Σ上月末流通市值（校验上月与当月相邻）
  - 几何年化 = (期末财富指数)^(12/月数) - 1；年化波动 = 月收益样本标准差 × sqrt(12)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q006'

# ---------- 1. 读取面板（只读需要的列） ----------
cols = ['股票代码', '股票名称', '月份', '月收益率', '月末流通市值_亿元']
df = pd.read_csv(ROOT + r'\01_共享数据\D03_上市公司月度面板.csv',
                 usecols=cols, dtype={'股票代码': str}, encoding='utf-8-sig')
df['月份'] = pd.PeriodIndex(df['月份'], freq='M')

n_rows, n_stocks, n_months = len(df), df['股票代码'].nunique(), df['月份'].nunique()
dup = df.duplicated(['股票代码', '月份']).sum()
assert dup == 0, f'面板存在 (股票,月份) 重复 {dup} 行'
print(f'面板：{n_rows} 行，{n_stocks} 只股票，{n_months} 个月（{df["月份"].min()} ~ {df["月份"].max()}）')

# ---------- 2. 上月末流通市值（校验相邻月） ----------
# 面板月份连续（月度频率），股票 i 在 t 月市值加权可参与 <=> i 在 t-1 月有记录（上月末市值存在）
# 且 t 月收益有效。t-1 必须为 t 的上一个日历月（PeriodIndex 加减保证）。
prev = df[['股票代码', '月份', '月末流通市值_亿元']].copy()
prev['月份'] = prev['月份'] + 1                      # 该行市值作为下一月的权重基准
prev = prev.rename(columns={'月末流通市值_亿元': '上月末流通市值_亿元'})
df = df.merge(prev, on=['股票代码', '月份'], how='left', validate='one_to_one')

df['收益有效'] = df['月收益率'].notna()
df['参与市值加权'] = df['收益有效'] & df['上月末流通市值_亿元'].notna()

# ---------- 3. 每月组合收益 ----------
# 等权：当月有效收益股票的简单平均
eq = df[df['收益有效']].groupby('月份')['月收益率'].agg(['mean', 'size'])
eq.columns = ['等权组合收益', '等权成分数Nt']
# 市值加权：以上月末流通市值为权重的加权平均
vw = df[df['参与市值加权']].groupby('月份').apply(
    lambda x: pd.Series({
        '市值加权组合收益': np.average(x['月收益率'], weights=x['上月末流通市值_亿元']),
        '市值加权成分数': len(x),
        '市值加权权重和校验': x['上月末流通市值_亿元'].sum() / x['上月末流通市值_亿元'].sum()}),
    include_groups=False)
# 每月基础统计：当月行数、有效收益数、缺失条数
base = df.groupby('月份').agg(当月记录数=('股票代码', 'size'), 有效收益数=('收益有效', 'sum'))
base['缺失收益条数'] = base['当月记录数'] - base['有效收益数']
port = base.join(eq).join(vw.drop(columns=['市值加权权重和校验']))
port['缺失收益条数'] = port['缺失收益条数'].astype(int)
port = port.reset_index()
print(f'\n等权组合可计算月份：{port["等权组合收益"].notna().sum()} 个'
      f'（首个可计算月 {port.loc[port["等权组合收益"].notna(), "月份"].min()}）')
print(f'市值加权组合可计算月份：{port["市值加权组合收益"].notna().sum()} 个'
      f'（首个可计算月 {port.loc[port["市值加权组合收益"].notna(), "月份"].min()}）')
print(f'全部月份缺失收益条数合计：{int(port["缺失收益条数"].sum())}'
      f'（其中 2010-01 为 {int(port.loc[port["月份"] == pd.Period("2010-01"), "缺失收益条数"].iloc[0])} 条，'
      f'该月全部股票收益缺失）')

# ---------- 4. 累计财富指数（期初=1，首月即 1+R1） ----------
for c in ['等权', '市值加权']:
    r = port[f'{c}组合收益'].dropna()
    port[f'{c}财富指数'] = np.nan
    port.loc[r.index, f'{c}财富指数'] = (1 + r).cumprod().values
    T = len(r)
    geo = (1 + r).prod() ** (12 / T) - 1
    vol = r.std(ddof=1) * np.sqrt(12)
    cum = (1 + r).prod() - 1
    mmean = r.mean()
    print(f'\n[{c}组合] 可计算月数={T}，区间累计收益={cum:.6f}，几何年化={geo:.6f}，'
          f'年化波动={vol:.6f}，月均收益={mmean:.6f}，月收益标准差={r.std(ddof=1):.6f}')
    port.attrs[f'{c}_geo'] = geo
    port.attrs[f'{c}_vol'] = vol
    port.attrs[f'{c}_cum'] = cum
    port.attrs[f'{c}_T'] = T

eq_geo, vw_geo = port.attrs['等权_geo'], port.attrs['市值加权_geo']
print(f'\n等权 − 市值加权 几何年化差 = {eq_geo - vw_geo:.6f}（等权{"跑赢" if eq_geo > vw_geo else "跑输"}）')

# ---------- 5. 市值五分位分组与最小市值组权重 ----------
pool = df[df['参与市值加权']].copy()
pool['上月末流通市值_亿元'] = pool['上月末流通市值_亿元'].astype(float)
# 每月按上月末市值五分位（1=最小市值组，5=最大市值组）
pool['市值分组'] = pool.groupby('月份')['上月末流通市值_亿元'].transform(
    lambda s: pd.qcut(s.rank(method='first'), 5, labels=[1, 2, 3, 4, 5]).astype(int))

# 市值加权组合内权重
mv_sum = pool.groupby('月份')['上月末流通市值_亿元'].transform('sum')
pool['市值加权权重'] = pool['上月末流通市值_亿元'] / mv_sum
# 等权组合内权重（分母为当月全部有效收益股票数 Nt）
nt_map = df[df['收益有效']].groupby('月份')['股票代码'].size()
# 等权组合内权重 = 1/N_t（N_t 为当月有效收益股票数）
pool['等权权重'] = 1.0 / pool['月份'].map(nt_map)

# 最小市值组（组1）每月在两种组合中的合计权重
w1_vw = pool[pool['市值分组'] == 1].groupby('月份')['市值加权权重'].sum()
w1_eq = pool[pool['市值分组'] == 1].groupby('月份')['等权权重'].sum()
print(f'\n最小市值组（上月末市值五分位最低20%）平均合计权重：'
      f'等权组合 {w1_eq.mean():.6f}，市值加权组合 {w1_vw.mean():.6f}')
# 最大市值组对照
w5_vw = pool[pool['市值分组'] == 5].groupby('月份')['市值加权权重'].sum()
w5_eq = pool[pool['市值分组'] == 5].groupby('月份')['等权权重'].sum()
print(f'最大市值组平均合计权重：等权组合 {w5_eq.mean():.6f}，市值加权组合 {w5_vw.mean():.6f}')

# 各市值组平均月收益（当月收益），解释等权超额收益来源
g_ret = pool.groupby(['月份', '市值分组'])['月收益率'].mean().unstack()
print('\n各市值组平均月收益（组1=最小市值）：')
for k in [1, 2, 3, 4, 5]:
    print(f'  组{k}：{g_ret[k].mean():.6f}（月均）')
print(f'最小市值组 − 最大市值组 月均收益差：{g_ret[1].mean() - g_ret[5].mean():.6f}')

# ---------- 6. 存活偏差：退市/停牌事件表 ----------
d10 = pd.read_csv(ROOT + r'\02_题目数据\Q006_等权与市值加权投资组合收益比较\D10_停牌与退市事件.csv',
                  dtype={'证券代码': str}, encoding='utf-8-sig')
cnt = d10['停牌类型说明'].value_counts()
n_delist, n_suspend, n_pause = int(cnt.get('退市', 0)), int(cnt.get('停牌', 0)), int(cnt.get('暂停上市', 0))
print(f'\nD10 事件表：{len(d10)} 条，其中停牌 {n_suspend} 条、退市 {n_delist} 条、暂停上市 {n_pause} 条；'
      f'涉及证券 {d10["证券代码"].nunique()} 只')
in_panel = d10[d10['证券代码'].isin(df['股票代码'].unique())]
print(f'退市事件证券中出现在面板固定样本内的：'
      f'{d10[d10["停牌类型说明"] == "退市"]["证券代码"].isin(df["股票代码"].unique()).sum()} / {n_delist} 只')

# ---------- 7. 输出文件 ----------
# 7.1 每月权重表（长表）
# 等权权重对"当月有有效收益"的全部股票赋值 1/N_t（含无上月市值、不参与市值加权的股票）
nt_all = df[df['收益有效']].groupby('月份')['股票代码'].size()
df['等权权重'] = np.where(df['收益有效'], 1.0 / df['月份'].map(nt_all), np.nan)
wtab = df.merge(pool[['股票代码', '月份', '市值分组', '市值加权权重']],
                on=['股票代码', '月份'], how='left', validate='one_to_one')
wtab['月份'] = wtab['月份'].astype(str)
wtab = wtab.rename(columns={'月收益率': '当月月收益率', '上月末流通市值_亿元': '上月末流通市值_亿元'})
wtab.to_csv(OUT + r'\Q006_每月权重表.csv', index=False, encoding='utf-8-sig')
print(f'\n已输出 每月权重表：{len(wtab)} 行')

# 7.2 组合收益表
port['月份'] = port['月份'].astype(str)
port[['月份', '当月记录数', '有效收益数', '缺失收益条数', '等权成分数Nt', '等权组合收益',
      '市值加权成分数', '市值加权组合收益', '等权财富指数', '市值加权财富指数']].to_csv(
    OUT + r'\Q006_组合收益.csv', index=False, encoding='utf-8-sig')
print('已输出 组合收益表')

# 7.3 图：财富指数 + 月度收益对比
pts = pd.PeriodIndex(port['月份'], freq='M').to_timestamp()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True,
                               gridspec_kw={'height_ratios': [3, 2]})
ax1.plot(pts, port['等权财富指数'], label='等权组合', lw=1.6)
ax1.plot(pts, port['市值加权财富指数'], label='市值加权组合', lw=1.6)
ax1.set_title('Q006 等权与市值加权组合：累计财富指数与月度收益对比（2010-02 ~ 2025-12，期初=1）')
ax1.set_ylabel('财富指数（期初=1）')
ax1.legend()
ax1.grid(alpha=0.3)
ax2.bar(pts, port['等权组合收益'], width=20, alpha=0.55, label='等权组合月收益')
ax2.plot(pts, port['市值加权组合收益'], color='tab:red', lw=0.9, alpha=0.9, label='市值加权组合月收益')
ax2.axhline(0, color='k', lw=0.6)
ax2.set_ylabel('月度收益率')
ax2.set_xlabel('月份')
ax2.legend(loc='lower left')
ax2.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT + r'\Q006_财富指数与收益对比图.png', dpi=150)
plt.close(fig)
print('已输出 财富指数与收益对比图 PNG')

# ---------- 8. 汇总指标存档（供答案.md 核对） ----------
summary = pd.DataFrame({
    '指标': ['股票数', '月份数', '面板行数', '等权可计算月数', '市值加权可计算月数', '缺失收益条数合计',
             '等权几何年化', '等权年化波动', '等权累计收益', '市值加权几何年化', '市值加权年化波动',
             '市值加权累计收益', '等权-市值加权几何年化差', '最小市值组等权平均权重', '最小市值组市值加权平均权重',
             '最大市值组等权平均权重', '最大市值组市值加权平均权重', '最小市值组月均收益', '最大市值组月均收益',
             '停牌事件数', '退市事件数', '暂停上市事件数'],
    '数值': [n_stocks, n_months, n_rows, port.attrs['等权_T'], port.attrs['市值加权_T'],
             int(port['缺失收益条数'].sum()), eq_geo, port.attrs['等权_vol'], port.attrs['等权_cum'],
             vw_geo, port.attrs['市值加权_vol'], port.attrs['市值加权_cum'], eq_geo - vw_geo,
             w1_eq.mean(), w1_vw.mean(), w5_eq.mean(), w5_vw.mean(),
             g_ret[1].mean(), g_ret[5].mean(), n_suspend, n_delist, n_pause]})
summary.to_csv(OUT + r'\Q006_汇总指标.csv', index=False, encoding='utf-8-sig')
print('已输出 汇总指标')
print('\n===== Q006 计算完成 =====')
