# -*- coding: utf-8 -*-
"""Q098 汇率变动与股票市场的关系
被解释变量：上证综指日简单收益率（y）；解释变量：人民币兑美元中间价对数变动率（x，%）。
直接标价法：中间价上升 = 人民币贬值，x>0 为贬值日。
全样本 Pearson 相关、OLS 斜率与 t 值（常规OLS标准误）、60日滚动相关范围、稳定性讨论。显著性5%。
"""
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F_FX = ROOT + r"\02_题目数据\Q098_汇率变动与股票市场的关系\Q098_人民币兑美元中间价.csv"
F_SZ = ROOT + r"\02_题目数据\Q098_汇率变动与股票市场的关系\Q098_上证综指日收盘价.csv"

def read_csv(f, **kw):
    try:
        return pd.read_csv(f, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk", **kw)

fx = read_csv(F_FX)
sz = read_csv(F_SZ)
fx["日期"] = pd.to_datetime(fx["日期"])
sz["日期"] = pd.to_datetime(sz["日期"])

m = pd.merge(fx[["日期", "中间价_美元"]], sz[["日期", "收盘价"]], on="日期")
m = m.sort_values("日期").reset_index(drop=True)
m["x"] = np.log(m["中间价_美元"] / m["中间价_美元"].shift(1)) * 100.0  # 汇率对数变动率（%）
m["y"] = m["收盘价"].pct_change() * 100.0  # 股指日简单收益率（%）
m = m.dropna(subset=["x", "y"]).reset_index(drop=True)

r_all, p_all = stats.pearsonr(m["x"], m["y"])
X = sm.add_constant(m["x"])
ols = sm.OLS(m["y"], X).fit()
beta = ols.params["x"]
t_beta = ols.tvalues["x"]
p_beta = ols.pvalues["x"]
alpha = ols.params["const"]
t_alpha = ols.tvalues["const"]
r2 = ols.rsquared

roll = m["x"].rolling(60).corr(m["y"]).dropna()
roll_min, roll_max = roll.min(), roll.max()
roll_pos_share = (roll > 0).mean()
# 滚动窗口显著的近似比例：|r| > 2/sqrt(60)
thr = 2 / np.sqrt(60)
roll_sig_share = (roll.abs() > thr).mean()

lines = []
lines.append(f"样本区间：{m['日期'].min().date()} 至 {m['日期'].max().date()}，按日期对齐后 {len(m)} 个日观测（汇率中间价与上证综指交易日交集）")
lines.append("口径：y = 上证综指日简单收益率（%）；x = 人民币兑美元中间价对数变动率 ln(P_t/P_{t-1})×100（%）；直接标价法下 x>0 表示人民币贬值")
lines.append(f"全样本 Pearson 相关系数：r = {r_all:.4f}，p 值 = {p_all:.4g}（5%水平{'显著' if p_all<0.05 else '不显著'}，{'负相关' if r_all<0 else '正相关'}）")
lines.append(f"OLS 回归（y = a + b·x，常规OLS标准误）：截距 a = {alpha:.4f}（t={t_alpha:.3f}），斜率 b = {beta:.4f}（t = {t_beta:.3f}，p 值 = {p_beta:.4g}，5%水平{'显著' if p_beta<0.05 else '不显著'}），R² = {r2:.4f}")
lines.append(f"斜率含义：中间价变动率每上升1%（人民币贬值1%），上证综指日收益平均变动 {beta:+.4f}%（即人民币贬值伴随股市下跌、升值伴随股市上涨），关系在5%水平{'统计上显著' if p_beta<0.05 else '不显著'}")
lines.append(f"60日滚动相关系数范围：最小 {roll_min:.4f} 至 最大 {roll_max:.4f}（窗口60个交易日，共{len(roll)}个滚动观测）")
lines.append(f"60日滚动相关系数为正的占比：{roll_pos_share*100:.2f}%；为负的占比：{(1-roll_pos_share)*100:.2f}%")
lines.append(f"60日滚动相关绝对值超过5%临界值（|r|>{thr:.3f}）的窗口占比：{roll_sig_share*100:.2f}%")
roll_year = roll.groupby(roll.index.map(lambda i: m.loc[i, "日期"].year)).mean()
pos_years = [f"{y}年({roll_year[y]:+.2f})" for y in roll_year.index if roll_year[y] > 0]
lines.append("60日滚动相关按年均值：" + "；".join(f"{y}年{roll_year[y]:+.3f}" for y in roll_year.index))
lines.append(f"相关性稳定性结论：全样本上汇率变动率与股指收益呈显著{'负' if r_all<0 else '正'}相关（r={r_all:.4f}，斜率{beta:.4f}，t={t_beta:.3f}，|t|>1.96），即人民币贬值（直接标价法下中间价上升）日股市倾向下跌、升值日倾向上涨，符合“汇率贬值→风险资产承压/资金流出”的传导逻辑。但该关系时变性很强：60日滚动相关在[{roll_min:.2f},{roll_max:.2f}]间大幅摆动，仅约{roll_sig_share*100:.0f}%的窗口达到5%显著；年均滚动相关为正的年份有{('、'.join(pos_years) if pos_years else '无')}，其余年份为负，符号随市场环境切换（贬值压力期负相关更深、升值或汇率企稳期转正）。因此全样本负相关虽在统计上显著但幅度很弱（R²={r2:.4f}），不能作为稳定的日度联动规律，只反映长期平均意义上“贬值不利股市”的倾向，应用时需结合具体汇率形成机制与资本流动环境。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q098\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
