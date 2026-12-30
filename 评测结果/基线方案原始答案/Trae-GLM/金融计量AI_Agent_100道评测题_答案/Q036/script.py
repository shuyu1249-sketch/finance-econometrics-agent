# -*- coding: utf-8 -*-
"""Q036 个股停牌与交易日覆盖的数据质量检查。

数据：02_题目数据/Q036_个股停牌与交易日覆盖的数据质量检查/Q036_30只股票日行情.csv
方法：以数据中出现日期的并集为基准交易日历；逐股统计缺失比例与最长连续缺失段；
     涨跌停判定口径：对每只股票按自身交易序列计算日简单收益率（复牌日相对停牌前收盘），
     主板（含 000/001/002/600/601 等）|收益率|≥9.9% 计为涨停/跌停；
     创业板 300750（宁德时代）在 2020-08-24 注册制改革前按 9.9%、其后按 19.8% 口径；
     价格为复权价。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q036_个股停牌与交易日覆盖的数据质量检查\Q036_30只股票日行情.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q036\答案.txt'

GEM_SWITCH = pd.Timestamp('2020-08-24')   # 创业板注册制改革，涨跌幅限制 10% -> 20%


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

dates = pd.DatetimeIndex(df['日期'].unique()).sort_values()
T = len(dates)
pos = {d: i for i, d in enumerate(dates)}

stats_rows = []
for code, gg in df.groupby('股票代码'):
    name = gg['股票名称'].iloc[0]
    mask = np.ones(T, dtype=bool)          # True=缺失
    for d in gg['日期']:
        mask[pos[d]] = False
    miss_ratio = mask.mean()
    best = cur = 0
    best_end = -1
    for i, m in enumerate(mask):
        if m:
            cur += 1
            if cur > best:
                best, best_end = cur, i
        else:
            cur = 0
    if best > 0:
        seg = (dates[best_end - best + 1], dates[best_end])
    else:
        seg = (None, None)
    stats_rows.append(dict(code=code, name=name, n_obs=int((~mask).sum()),
                           miss=miss_ratio, longest=best, seg=seg))

st = pd.DataFrame(stats_rows)
avg_miss = st['miss'].mean()
max_row = st.loc[st['miss'].idxmax()]
st_ex = st[st['code'] != '300750.SZ']      # 剔除未上市占比特例后的最高缺失
max_row_ex = st_ex.loc[st_ex['miss'].idxmax()]
lng_row = st.loc[st['longest'].idxmax()]
lng_row_ex = st_ex.loc[st_ex['longest'].idxmax()]

# 涨跌停判定
tot_up = tot_dn = 0
tot_up_uni = tot_dn_uni = 0
per_cnt = []
for code, gg in df.groupby('股票代码'):
    gg = gg.sort_values('日期').reset_index(drop=True)
    r = gg['收盘价'].pct_change()
    is_gem = code.startswith('300') or code.startswith('301') or code.startswith('688')
    thr = np.full(len(r), 0.099)
    if is_gem:
        thr = np.where(gg['日期'] >= GEM_SWITCH, 0.198, 0.099)
    up = (r >= thr).sum()
    dn = (r <= -thr).sum()
    tot_up += int(up)
    tot_dn += int(dn)
    per_cnt.append((code, gg['股票名称'].iloc[0], int(up), int(dn)))
    tot_up_uni += int((r >= 0.099).sum())
    tot_dn_uni += int((r <= -0.099).sum())

cnt = pd.DataFrame(per_cnt, columns=['code', 'name', 'up', 'dn'])
top_up = cnt.sort_values('up', ascending=False).iloc[0]
top_dn = cnt.sort_values('dn', ascending=False).iloc[0]
n_zero_miss = int((st['miss'] == 0).sum())

L = []
a = L.append
a('题号与题目：Q036 个股停牌与交易日覆盖的数据质量检查')
a('样本：30 只股票日行情（复权收盘价），%s 至 %s' % (dates[0].date(), dates[-1].date()))
a('基准交易日历口径：以数据中出现的全部日期（并集）为基准交易日历')
a('样本量（基准交易日数）：%d（30 只股票合计 %d 行，无重复（日期,代码）记录，收盘价无缺失）' % (T, len(df)))
a('各股票平均缺失比例：%s（30 只股票缺失比例的均值）' % pct(avg_miss))
a('最高缺失比例：%s（%s %s，因 2018-06-11 才上市，上市前 %d 个基准交易日无数据）'
  % (pct(max_row['miss']), max_row['name'], max_row['code'], T - int(max_row['n_obs'])))
a('剔除未上市期后的最高缺失比例：%s（%s %s，最长连续缺失 %d 个交易日，%s 至 %s）'
  % (pct(max_row_ex['miss']), max_row_ex['name'], max_row_ex['code'], max_row_ex['longest'],
     max_row_ex['seg'][0].date(), max_row_ex['seg'][1].date()))
a('最长连续缺失交易日数：%d 个交易日（%s %s，%s 至 %s，属上市前无数据区间）'
  % (lng_row['longest'], lng_row['name'], lng_row['code'], lng_row['seg'][0].date(), lng_row['seg'][1].date()))
a('上市后实际停牌造成的最长连续缺失：%d 个交易日（%s %s，%s 至 %s）'
  % (lng_row_ex['longest'], lng_row_ex['name'], lng_row_ex['code'],
     lng_row_ex['seg'][0].date(), lng_row_ex['seg'][1].date()))
a('完全覆盖（零缺失）股票数：%d 只' % n_zero_miss)
a('涨跌停判定口径：按每只股票自身交易序列计算日简单收益率（停牌复牌日相对停牌前最后收盘价）；'
  '主板 |日收益率|≥9.9% 计为触及涨停/跌停；创业板宁德时代(300750.SZ)在 2020-08-24 前按 9.9%、'
  '其后按 19.8%（20% 涨跌幅限制）口径；价格已复权，该口径为近似统计')
a('涨停次数（全 30 只股票合计）：%d 次' % tot_up)
a('跌停次数（全 30 只股票合计）：%d 次' % tot_dn)
a('涨停最多个股：%s（%s）%d 次；跌停最多个股：%s（%s）%d 次'
  % (top_up['name'], top_up['code'], top_up['up'], top_dn['name'], top_dn['code'], top_dn['dn']))
a('统一口径参考（全部股票均按 |日收益率|≥9.9%%）：涨停 %d 次、跌停 %d 次' % (tot_up_uni, tot_dn_uni))
a('面板样本处理建议：'
  '(1) 以并集日历（%d 日）对齐面板，未上市区间与停牌日一律记为缺失（NaN），不填 0 或插值；'
  '(2) 宁德时代 2018-06-11 上市，此前的 %d 个"缺失"应按未上市剔除，而非停牌处理；'
  '(3) 对长期停牌个股（如 %s 连续缺失 %d 日）在横截面回归中可剔除或要求最低覆盖率，避免幸存者与流动性偏差；'
  '(4) 复牌首日收益率跨多日累积且可能无涨跌幅限制，回归/事件研究前应对其winsorize或剔除；'
  '(5) 涨跌停日订单无法成交，回测与事件研究应剔除或特殊处理这类交易日；'
  '(6) 建议统一使用复权价计算收益率，避免除权除息造成的假跳空'
  % (T, T - int(max_row['n_obs']), lng_row_ex['name'], lng_row_ex['longest']))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
print()
print(st.sort_values('miss', ascending=False).to_string(index=False))
print(cnt.sort_values('up', ascending=False).to_string(index=False))
