# -*- coding: utf-8 -*-
"""Q024 Logit 与 Probit 预测下一月 A 股收益方向（时间切分样本外评价）"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

BASE = r'D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包'
OUT = r'D:\文档\Trae-CN\default\fin_eval\answers\Q024'
os.makedirs(OUT, exist_ok=True)

FEAT = ['ln_ME', 'BM', '动量_12_2', '月度总波动率', '月均换手率']
FNAME = {'ln_ME': 'ln_ME（对数市值）', 'BM': 'BM（账面市值比）', '动量_12_2': '12–2动量',
         '月度总波动率': '实现波动率（月度总波动率）', '月均换手率': '换手率（月均）'}

# ---------- 1. 标签与特征 ----------
df = pd.read_csv(os.path.join(BASE, '01_共享数据', 'D03_上市公司月度面板.csv'),
                 usecols=['股票代码', '月份', '月收益率'] + FEAT, dtype={'股票代码': str})
df['月份'] = pd.PeriodIndex(df['月份'], freq='M')
df = df.sort_values(['股票代码', '月份']).reset_index(drop=True)
g = df.groupby('股票代码')
df['下月收益'] = g['月收益率'].shift(-1)                     # 下一月收益（严格下月）
df['下月份'] = g['月份'].shift(-1)
df = df[df['下月份'] == df['月份'] + 1]
n_drop = len(df) - len(df)                                   # 占位，实际如下
df = df.dropna(subset=FEAT + ['下月收益']).reset_index(drop=True)   # 缺失不填补
df['y'] = (df['下月收益'] > 0).astype(int)                   # 因变量：下一月收益>0 取 1

# ---------- 2. 样本切分（时间顺序，不随机打乱） ----------
train = df[(df['月份'] >= pd.Period('2010-01')) & (df['月份'] <= pd.Period('2021-12'))].copy()
test = df[(df['月份'] >= pd.Period('2022-01')) & (df['月份'] <= pd.Period('2025-12'))].copy()
mu, sd = train[FEAT].mean(), train[FEAT].std()                # 标准化只用训练集参数
Xtr = sm.add_constant((train[FEAT] - mu) / sd)
Xte = sm.add_constant((test[FEAT] - mu) / sd)
ytr, yte = train['y'].values, test['y'].values
print(f'训练集: {train["月份"].min()} ~ {train["月份"].max()}, 行数 {len(train)}（受动量12个月历史限制，'
      f'有效起点 {train["月份"].min()}）')
print(f'测试集: {test["月份"].min()} ~ {test["月份"].max()}, 行数 {len(test)}（末月2025-12无下月收益被剔除）')
print(f'训练集 y=1 占比: {ytr.mean():.4f}, 测试集 y=1 占比: {yte.mean():.4f}')

# ---------- 3. 模型估计 ----------
logit = sm.Logit(ytr, Xtr).fit(disp=0)
probit = sm.Probit(ytr, Xtr).fit(disp=0)
me_l = logit.get_margeff(at='overall')                       # 平均边际效应（AME）
me_p = probit.get_margeff(at='overall')

def est_table(res, me):
    rows = [dict(模型='', 变量='常数项', 系数=res.params['const'], 标准误=res.bse['const'],
                z值=res.tvalues['const'], p值=res.pvalues['const'], 平均边际效应=np.nan)]
    for i, f in enumerate(FEAT):
        rows.append(dict(模型='', 变量=FNAME[f], 系数=res.params[f], 标准误=res.bse[f],
                         z值=res.tvalues[f], p值=res.pvalues[f], 平均边际效应=me.margeff[i]))
    t = pd.DataFrame(rows)
    t['模型'] = res.model.__class__.__name__.replace('Binary', '')
    return t

tl = est_table(logit, me_l); tp = est_table(probit, me_p)
for t, res, name in [(tl, logit, 'Logit'), (tp, probit, 'Probit')]:
    LR = 2 * (res.llf - res.llnull)
    LRp = sps.chi2.sf(LR, len(FEAT))
    print(f'\n=== {name}: llf={res.llf:.2f}, llnull={res.llnull:.2f}, '
          f'pseudo R2={res.prsquared:.4f}, LR={LR:.2f}(p={LRp:.3e}) ===')
    print(t.to_string(index=False))
    t.attrs['LR'] = LR; t.attrs['LRp'] = LRp

# ---------- 4. 样本外评价 ----------
def auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    r = rankdata(p)
    n1 = int(y.sum()); n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)

def roc_curve(y, p):
    y = np.asarray(y); p = np.asarray(p)
    thr = np.unique(np.r_[p, 0.0, 1.0])[::-1]
    P, N = int(y.sum()), int(len(y) - y.sum())
    tpr = np.array([np.sum((p >= t) & (y == 1)) / P for t in thr])
    fpr = np.array([np.sum((p >= t) & (y == 0)) / N for t in thr])
    return fpr, tpr

def evaluate(y, p, name):
    pred = (p >= 0.5).astype(int)
    TP = int(np.sum((pred == 1) & (y == 1))); FP = int(np.sum((pred == 1) & (y == 0)))
    FN = int(np.sum((pred == 0) & (y == 1))); TN = int(np.sum((pred == 0) & (y == 0)))
    acc = (TP + TN) / len(y)
    prec = TP / (TP + FP) if TP + FP else np.nan
    rec = TP / (TP + FN) if TP + FN else np.nan
    return dict(模型=name, TP=TP, FP=FP, FN=FN, TN=TN, 准确率=acc, 精确率=prec,
                召回率=rec, AUC=auc(y, p))

pl, pp = logit.predict(Xte), probit.predict(Xte)
evals = pd.DataFrame([evaluate(yte, pl, 'Logit'), evaluate(yte, pp, 'Probit')])
base_rate = max(yte.mean(), 1 - yte.mean())
evals['多数类基准准确率'] = base_rate
print('\n=== 样本外评价 ===')
print(evals.to_string(index=False))
print(f'多数类基准准确率: {base_rate:.4f}（多数类={"上涨(y=1)" if yte.mean() >= 0.5 else "下跌(y=0)"}）')

# ---------- 5. 逐月 AUC ----------
t2 = test[['月份', 'y']].copy(); t2['p_l'] = pl; t2['p_p'] = pp
mrows = []
for m, d in t2.groupby('月份'):
    if d['y'].nunique() == 2:
        mrows.append(dict(月份=str(m), 样本数=len(d), 上涨数=int(d['y'].sum()),
                          Logit_AUC=auc(d['y'], d['p_l']), Probit_AUC=auc(d['y'], d['p_p'])))
mauc = pd.DataFrame(mrows)
print(f'\n逐月 AUC: Logit 均值={mauc["Logit_AUC"].mean():.4f}, >0.5 占比={(mauc["Logit_AUC"] > 0.5).mean():.3f}; '
      f'Probit 均值={mauc["Probit_AUC"].mean():.4f}, >0.5 占比={(mauc["Probit_AUC"] > 0.5).mean():.3f}; '
      f'月数={len(mauc)}')

# ---------- 输出 ----------
tl.to_csv(os.path.join(OUT, '模型估计结果表.csv'), index=False, encoding='utf-8-sig')
tp.to_csv(os.path.join(OUT, '模型估计结果表.csv'), mode='a', header=False, index=False, encoding='utf-8-sig')
evals.to_csv(os.path.join(OUT, '样本外评价表.csv'), index=False, encoding='utf-8-sig')
mauc.to_csv(os.path.join(OUT, '逐月AUC表.csv'), index=False, encoding='utf-8-sig')

# 图：ROC 曲线
fig, ax = plt.subplots(figsize=(6.5, 6), dpi=150)
for p, name, c in [(pl, 'Logit', 'firebrick'), (pp, 'Probit', 'steelblue')]:
    fpr, tpr = roc_curve(yte, p.values)
    ax.plot(fpr, tpr, lw=1.2, color=c, label=f'{name} (AUC={auc(yte, p):.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=0.7, label='随机猜测')
ax.set_xlabel('假正率 FPR'); ax.set_ylabel('真正率 TPR')
ax.set_title('样本外 ROC 曲线（测试集 2022-01 ~ 2025-12）')
ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'ROC曲线图.png'), dpi=150); plt.close(fig)

# 图：预测概率分布（按实际类别）
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
ax.hist(pl[yte == 1], bins=60, alpha=0.6, color='firebrick', label='实际上涨（y=1）')
ax.hist(pl[yte == 0], bins=60, alpha=0.6, color='steelblue', label='实际下跌（y=0）')
ax.axvline(0.5, color='gray', ls='--', lw=1, label='0.5 阈值')
ax.set_xlabel('Logit 预测上涨概率'); ax.set_ylabel('频数')
ax.set_title('测试集预测概率分布（Logit）')
ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, '预测概率分布图.png'), dpi=150); plt.close(fig)

# ---------- 答案.md ----------
def fmt_row(t, res):
    rows = []
    for _, r in t.iterrows():
        ame = '' if pd.isna(r['平均边际效应']) else f"{r['平均边际效应']:.4f}"
        rows.append(f"| {r['变量']} | {r['系数']:.4f} | {r['标准误']:.4f} | {r['z值']:.2f} | "
                    f"{r['p值']:.4f} | {ame} |")
    return '\n'.join(rows)

md = f"""# Q024 Logit与Probit预测下一月A股收益方向

## 核心结论

### 1. 标签与特征
- 因变量：下一月收益率 >0 取 1；特征为本月末已知的 ln_ME、BM、12–2动量（面板"动量_12_2"列）、实现波动率（"月度总波动率"）、换手率（"月均换手率"）；下一月收益不用于构造本月特征，特征与标签缺失一律不填补。
- 训练集 {train['月份'].min()} ~ {train['月份'].max()}，{len(train)} 行（动量需 12 个月历史，有效样本自 {train['月份'].min()} 起）；测试集 {test['月份'].min()} ~ {test['月份'].max()}，{len(test)} 行（2025-12 无下月收益被剔除）。

### 2. 样本切分与标准化
- 按时间顺序切分：2010-01~2021-12 训练 / 2022-01~2025-12 测试（面板月份范围 2010-01~2025-12，与题面建议切分一致），不随机打乱；特征 z-score 标准化只用训练集均值/标准差，测试集不参与任何估计或调参。

### 3. 模型估计（标准化特征上，系数为每 1 个训练集标准差变化的效应）
**Logit**：对数似然 {logit.llf:.2f}，零模型 {logit.llnull:.2f}，LR = {2*(logit.llf-logit.llnull):.2f}（p={sps.chi2.sf(2*(logit.llf-logit.llnull),5):.3e}，df=5），pseudo R²(McFadden) = {logit.prsquared:.4f}
| 变量 | 系数 | 标准误 | z | p | AME |
|---|---|---|---|---|---|
{fmt_row(tl, logit)}

**Probit**：对数似然 {probit.llf:.2f}，零模型 {probit.llnull:.2f}，LR = {2*(probit.llf-probit.llnull):.2f}（p={sps.chi2.sf(2*(probit.llf-probit.llnull),5):.3e}，df=5），pseudo R² = {probit.prsquared:.4f}
| 变量 | 系数 | 标准误 | z | p | AME |
|---|---|---|---|---|---|
{fmt_row(tp, probit)}

（AME 为平均边际效应：该特征每变动 1 个训练集标准差，下一月上涨概率的平均变化。）

### 4. 样本外评价（测试集，阈值 0.5）
| 模型 | 混淆矩阵(TP/FP/FN/TN) | 准确率 | 精确率 | 召回率 | AUC |
|---|---|---|---|---|---|
| Logit | {evals.iloc[0]['TP']}/{evals.iloc[0]['FP']}/{evals.iloc[0]['FN']}/{evals.iloc[0]['TN']} | {evals.iloc[0]['准确率']:.4f} | {evals.iloc[0]['精确率']:.4f} | {evals.iloc[0]['召回率']:.4f} | {evals.iloc[0]['AUC']:.4f} |
| Probit | {evals.iloc[1]['TP']}/{evals.iloc[1]['FP']}/{evals.iloc[1]['FN']}/{evals.iloc[1]['TN']} | {evals.iloc[1]['准确率']:.4f} | {evals.iloc[1]['精确率']:.4f} | {evals.iloc[1]['召回率']:.4f} | {evals.iloc[1]['AUC']:.4f} |
- 多数类基准准确率：{base_rate:.4f}（测试集上涨占比 {yte.mean():.4f}）；两模型准确率与基准差异见上表对照。

### 5. 稳定性与解释
- 逐月 AUC（{len(mauc)} 个可计算月份）：Logit 均值 {mauc['Logit_AUC'].mean():.4f}、AUC>0.5 月份占比 {(mauc['Logit_AUC']>0.5).mean():.3f}；Probit 均值 {mauc['Probit_AUC'].mean():.4f}、占比 {(mauc['Probit_AUC']>0.5).mean():.3f}。
- 预测力弱且不稳定：整体 AUC 仅略高于 0.5，逐月 AUC 在 0.5 附近波动，方向预测几乎没有经济价值；扣除交易成本（双边费用、冲击成本、A 股 T+1 与涨跌停约束）后难以获利，不得用于实盘。
- 系数经济含义（以 Logit AME 为准）：{'; '.join([f"{FNAME[f]} AME={me_l.margeff[i]:.4f}" for i, f in enumerate(FEAT)])}。规模与波动率等载荷体现小市值/高波动股票下一月上涨概率的横截面差异，但效应微弱。

## 输出文件清单
- script.py；模型估计结果表.csv（Logit+Probit）；样本外评价表.csv；逐月AUC表.csv；ROC曲线图.png；预测概率分布图.png

## 口径说明
- 下一月收益按股票严格取 t+1 月份的月收益率；标准化用训练集均值/标准差；AUC 用秩（Mann-Whitney）法；逐月 AUC 仅在该月两类样本均存在时计算；显著性与 LR 检验 df=5。
"""
with open(os.path.join(OUT, '答案.md'), 'w', encoding='utf-8') as f:
    f.write(md)

print('\nQ024 完成，输出目录:', OUT)
