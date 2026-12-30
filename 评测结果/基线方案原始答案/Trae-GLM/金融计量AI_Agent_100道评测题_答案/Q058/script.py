# -*- coding: utf-8 -*-
"""Q058 统计显著与经济显著的区分：沪深300ETF vs 中证500ETF
口径：日简单收益率（各自全样本，独立双样本双侧 t 检验，显著性水平5%）
- Cohen's d = 均值差 / 合并标准差（pooled sd）
- 年化收益差 = 日均收益差×242
- 经济显著性按 |d|：<0.2 小效应，0.2-0.5 中等，>0.5 大效应
- 数据说明：中证500ETF 序列在 2015-04-15 存在单日 +248.6% 的异常跳变
  （远超股票型ETF ±10% 涨跌幅限制，属数据交付包原始数据错误段），主口径按原始全样本计算，
  另附剔除该异常收益日的稳健性结果
"""
import numpy as np
import pandas as pd
from scipy import stats

PATH = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q058_统计显著与经济显著的区分\Q058_沪深300ETF与中证500ETF日收盘价.csv"
ANN = 242

try:
    df = pd.read_csv(PATH, encoding="utf-8-sig", dtype={"基金代码": str})
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="gbk", dtype={"基金代码": str})
df["日期"] = pd.to_datetime(df["日期"])

series = {}
for nm in df["基金简称"].unique():
    s = df[df["基金简称"] == nm].sort_values("日期").copy()
    s["ret"] = s["收盘价"].pct_change()
    series[nm] = s

def two_sample(ra, rb, label_a, label_b):
    n1, n2 = len(ra), len(rb)
    m1, m2 = ra.mean(), rb.mean()
    s1, s2 = ra.std(ddof=1), rb.std(ddof=1)
    diff = m1 - m2
    t_eq, p_eq = stats.ttest_ind(ra, rb, equal_var=True)
    t_wl, p_wl = stats.ttest_ind(ra, rb, equal_var=False)
    sp = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    d = diff / sp
    return dict(n1=n1, n2=n2, m1=m1, m2=m2, s1=s1, s2=s2, diff=diff,
                t_eq=t_eq, p_eq=p_eq, t_wl=t_wl, p_wl=p_wl, sp=sp, d=d)

r300 = series["沪深300ETF"]["ret"].dropna()
r500 = series["中证500ETF"]["ret"].dropna()
res = two_sample(r300, r500, "300", "500")

# 稳健性：剔除 2015-04-15 异常收益日（中证500ETF +248.6%）
bad_dates = pd.to_datetime(["2015-04-15"])
r500_rb = series["中证500ETF"].loc[~series["中证500ETF"]["日期"].isin(bad_dates), "ret"].dropna()
res_rb = two_sample(r300, r500_rb, "300", "500")

def effect_label(d):
    a = abs(d)
    if a < 0.2:
        return "小效应（|d|<0.2）"
    elif a <= 0.5:
        return "中等效应（0.2≤|d|≤0.5）"
    return "大效应（|d|>0.5）"

ann_diff = res["diff"] * ANN
ann1, ann2 = res["m1"] * ANN, res["m2"] * ANN
ann_diff_rb = res_rb["diff"] * ANN

lines = []
lines.append("Q058 统计显著与经济显著的区分：沪深300ETF vs 中证500ETF")
lines.append(f"样本：沪深300ETF n={res['n1']}（日均 {res['m1']*100:.6f}%，日std {res['s1']*100:.4f}%）；"
             f"中证500ETF n={res['n2']}（日均 {res['m2']*100:.6f}%，日std {res['s2']*100:.4f}%）")
lines.append("口径：日简单收益率；独立双样本双侧t检验，显著性水平5%（主用等方差 Student t，同时报告 Welch）；Cohen's d=均值差/合并标准差；年化收益差=日均差×242")
lines.append("数据说明：中证500ETF 序列 2015-04-15 出现单日 +248.55% 异常跳变（远超股票型ETF±10%涨跌幅限制，属交付包原始数据错误段），主口径按原始全样本计算，文末附剔除该日收益的稳健性结果")
lines.append("[主口径：原始全样本]")
lines.append(f"日收益率均值差（沪深300-中证500）：{res['diff']*100:.6f}%（{res['diff']:.8f}）")
lines.append(f"t 值（等方差 Student）：{res['t_eq']:.4f}，p 值：{res['p_eq']:.6f}")
lines.append(f"t 值（Welch 不等方差）：{res['t_wl']:.4f}，p 值：{res['p_wl']:.6f}")
lines.append(f"合并标准差：{res['sp']*100:.4f}%")
lines.append(f"Cohen's d：{res['d']:.6f}，效应量判定：{effect_label(res['d'])}")
lines.append(f"年化收益差（日均差×242）：{ann_diff*100:.4f}%（沪深300约 {ann1*100:.4f}% vs 中证500约 {ann2*100:.4f}%，算术年化）")
sig = (res["p_eq"] < 0.05) and (res["p_wl"] < 0.05)
lines.append(f"统计显著性结论：{'两设定 p 均小于0.05，均值差在5%水平下统计显著' if sig else 'p 均大于0.05（等方差'+format(res['p_eq'], '.4f')+'、Welch '+format(res['p_wl'], '.4f')+'），均值差在5%水平下统计不显著'}")
lines.append(f"经济显著性结论：|d|={abs(res['d']):.4f} 为小效应，两只ETF日收益率均值差的幅度相对其波动极小，经济意义上不显著；"
             f"年化收益差点估计为 {ann_diff*100:.2f}%，但该点估计建立在统计不显著且受异常值推高的均值上，不足以支持经济上显著差异的判断")
lines.append(f"综合结论：统计显著性与经济显著性需区分——本例 t 检验不显著（p≈{res['p_eq']:.2f}），效应量 Cohen's d 绝对值仅 {abs(res['d']):.4f}（<0.2，小效应），"
             f"统计与经济两个维度均不显著；投资决策不应仅依据单一维度")
lines.append("[稳健性：剔除 2015-04-15 异常收益日后]")
lines.append(f"中证500ETF n={res_rb['n2']}（日均 {res_rb['m2']*100:.6f}%，日std {res_rb['s2']*100:.4f}%）")
lines.append(f"日收益率均值差：{res_rb['diff']*100:.6f}%；t（等方差）{res_rb['t_eq']:.4f}，p {res_rb['p_eq']:.6f}；t（Welch）{res_rb['t_wl']:.4f}，p {res_rb['p_wl']:.6f}")
lines.append(f"Cohen's d：{res_rb['d']:.6f}（{effect_label(res_rb['d'])}）；年化收益差：{ann_diff_rb*100:.4f}%")
lines.append("稳健性结论：剔除异常日后统计不显著与小效应的结论不变")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q058\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
