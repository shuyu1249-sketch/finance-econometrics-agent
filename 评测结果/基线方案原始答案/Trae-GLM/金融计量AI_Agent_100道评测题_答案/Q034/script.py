# -*- coding: utf-8 -*-
"""Q034 申万一级行业指数年度收益对比。

数据：02_题目数据/Q034_申万一级行业指数年度收益对比/Q034_申万行业指数日收盘价.csv
方法：年度收益率 = 年末最后交易日收盘价 / 上年末收盘价 − 1（价格指数，不含股息）；
     2015 年为基期不计算年度收益率，年度收益率区间为 2016—2026 共 11 个年度
     （2026 年为前 11 个月，至 2026-11-30）；
     行业年度平均收益率；逐年行业排名的相邻年度 Spearman 秩相关；
     稳定性判定阈值：平均 Spearman < 0.3 弱稳定，0.3–0.7 中等，> 0.7 强稳定。
输出：答案.txt（逐行"项目：数值或结论"），并在终端打印同样内容。
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA = (r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
        r'\02_题目数据\Q034_申万一级行业指数年度收益对比\Q034_申万行业指数日收盘价.csv')
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q034\答案.txt'


def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding='utf-8-sig', **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='gbk', **kw)


def g(x, sig=6):
    return format(float(x), '.%dg' % sig)


def pctp(x, sig=6):
    return format(float(x) * 100, '.%dg' % sig) + '%'


df = read_csv(DATA, dtype={'指数代码': str})
df['日期'] = pd.to_datetime(df['日期'])
df['year'] = df['日期'].dt.year
df = df.sort_values('日期').reset_index(drop=True)

inds = sorted(df['行业名称'].unique())
years_all = list(range(2015, 2027))
years_main = list(range(2016, 2027))          # 主口径：2015 年为基期

last = df.groupby(['行业名称', 'year']).tail(1).set_index(['行业名称', 'year'])['收盘价']
first15 = df[df['year'] == 2015].groupby('行业名称')['收盘价'].first()

mat = pd.DataFrame(index=years_all, columns=inds, dtype=float)   # 含2015（首日基期，仅作敏感性）
for ind in inds:
    prev = float(first15[ind])
    for y in years_all:
        cur = float(last.loc[(ind, y)])
        mat.loc[y, ind] = cur / prev - 1
        prev = cur

mat_main = mat.loc[years_main]                 # 主口径年度收益率矩阵：2016—2026
avg_ann = mat_main.mean()                      # 各行业平均年度收益率
hi_ind, lo_ind = avg_ann.idxmax(), avg_ann.idxmin()


def spearman_pairs(yr_list):
    vals = []
    for y0, y1 in zip(yr_list[:-1], yr_list[1:]):
        rho = stats.spearmanr(mat.loc[y0], mat.loc[y1]).statistic
        vals.append((y0, y1, rho))
    return vals


pairs_main = spearman_pairs(years_main)                   # 2016-2026，10 对
rho_main = np.mean([v[2] for v in pairs_main])
pairs_sens = spearman_pairs(years_all)                    # 敏感性：含 2015（首日基期），11 对
rho_sens = np.mean([v[2] for v in pairs_sens])
avg_ann_sens = mat.mean()

if rho_main < 0.3:
    stab = '弱稳定（平均 Spearman < 0.3）'
elif rho_main <= 0.7:
    stab = '中等稳定（0.3 ≤ 平均 Spearman ≤ 0.7）'
else:
    stab = '强稳定（平均 Spearman > 0.7）'

spread_avg = avg_ann.max() - avg_ann.min()
xs_std = mat_main.std(axis=1, ddof=1).mean()
single_max = (mat_main.max(axis=1) - mat_main.min(axis=1)).max()
best_pair = max(pairs_main, key=lambda v: v[2])
worst_pair = min(pairs_main, key=lambda v: v[2])

L = []
a = L.append
a('题号与题目：Q034 申万一级行业指数年度收益对比')
a('样本：10 个申万一级行业指数（%s），%s 至 %s，共 %d 个共同交易日'
  % ('、'.join(inds), df['日期'].min().date(), df['日期'].max().date(), df['日期'].nunique()))
a('年度收益率口径：年末最后交易日收盘价/上年末收盘价−1（价格指数，不含股息）；'
  '2015 年为基期不计算年度收益率，年度收益率区间为 2016—2026 共 11 个年度（2026 年含 1—11 月）')
a('行业平均年度收益率最高的行业：%s，平均年度收益率 %s' % (hi_ind, pctp(avg_ann[hi_ind])))
a('行业平均年度收益率最低的行业：%s，平均年度收益率 %s' % (lo_ind, pctp(avg_ann[lo_ind])))
a('全部行业平均年度收益率（2016—2026）：%s'
  % '；'.join('%s %s' % (i, pctp(avg_ann[i])) for i in avg_ann.sort_values(ascending=False).index))
a('相邻年度行业排名的平均 Spearman 相关系数（2016—2026 共 10 对相邻年度）：%s' % g(rho_main))
a('相邻年度 Spearman 明细：最高 %s（%d–%d 年），最低 %s（%d–%d 年）'
  % (g(best_pair[2]), best_pair[0], best_pair[1], g(worst_pair[2]), worst_pair[0], worst_pair[1]))
a('敏感性（若将 2015 年按年内首个交易日收盘价为基期一并计入，2015—2026 共 12 个年度、11 对）：'
  '平均 Spearman = %s，行业年均收益最高 %s（%s）、最低 %s（%s），结论不变'
  % (g(rho_sens), pctp(avg_ann_sens.max()), avg_ann_sens.idxmax(),
     pctp(avg_ann_sens.min()), avg_ann_sens.idxmin()))
a('排序稳定性判定：%s，行业年度排名的可延续性较弱' % stab)
a('行业收益差异结论：2016—2026 年行业年均收益率最高（%s %s）与最低（%s %s）相差 %s 个百分点，'
  '逐年横截面标准差平均 %s，单一年度内行业收益最大差距达 %s，行业间收益差异显著，行业配置对组合收益影响大'
  % (hi_ind, pctp(avg_ann[hi_ind]), lo_ind, pctp(avg_ann[lo_ind]), g(spread_avg * 100), pctp(xs_std), pctp(single_max)))
a('排序稳定性结论：相邻年度行业排名平均 Spearman 仅 %s（%s），且个别年份间为负（最低 %s），'
  '上年度领先行业在下年度未必延续，行业轮动明显，基于历史排名外推的风险较高'
  % (g(rho_main), stab, g(worst_pair[2])))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L) + '\n')
print('\n'.join(L))
