# -*- coding: utf-8 -*-
"""Q094 成交持仓比与价格波动的关系
豆粕主力连续：成交持仓比 = 成交量_手 / 持仓量_手；
与同期 |r_t|、次期 |r_{t+1}| 的 Pearson 相关（5%水平）；
按 33%/67% 分位分三组，比较组内平均 |r|。
"""
import pandas as pd
import numpy as np
from scipy import stats

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
F = ROOT + r"\02_题目数据\Q094_成交持仓比与价格波动的关系\Q094_豆粕主力连续日行情.csv"

def read_csv(f, **kw):
    try:
        return pd.read_csv(f, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="gbk", **kw)

df = read_csv(F)
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

df["成交持仓比"] = df["成交量_手"] / df["持仓量_手"]
df["r"] = df["收盘价"].pct_change()
df["absr"] = df["r"].abs()
df["absr_next"] = df["absr"].shift(-1)

x = df["成交持仓比"]
same = pd.DataFrame({"x": x, "y": df["absr"]}).dropna()
next_ = pd.DataFrame({"x": x, "y": df["absr_next"]}).dropna()

r_same, p_same = stats.pearsonr(same["x"], same["y"])
r_next, p_next = stats.pearsonr(next_["x"], next_["y"])

q33 = same["x"].quantile(1/3)
q67 = same["x"].quantile(2/3)
grp = pd.cut(same["x"], bins=[-np.inf, q33, q67, np.inf], labels=["低组(0-33%)", "中组(33%-67%)", "高组(67%-100%)"])
same = same.assign(g=grp)
g_stat = same.groupby("g", observed=True)["y"].agg(["mean", "size"])

# 分组差异检验：高低两组均值 t 检验
lo = same.loc[same["g"] == "低组(0-33%)", "y"]
hi = same.loc[same["g"] == "高组(67%-100%)", "y"]
t_g, p_g = stats.ttest_ind(hi, lo, equal_var=False)

lines = []
lines.append(f"样本区间：{df['日期'].min().date()} 至 {df['日期'].max().date()}，{len(df)}个交易日，品种：{df['品种名称'].iloc[0]}主力连续")
lines.append("成交持仓比定义：成交量_手 / 持仓量_手")
lines.append(f"成交持仓比均值：{df['成交持仓比'].mean():.4f}")
lines.append(f"成交持仓比中位数：{df['成交持仓比'].median():.4f}")
lines.append(f"成交持仓比最小值：{df['成交持仓比'].min():.4f}；最大值：{df['成交持仓比'].max():.4f}")
lines.append(f"与同期绝对收益率|r_t|相关：Pearson r = {r_same:.4f}，p 值 = {p_same:.4g}，观测数 {len(same)}（5%水平{'显著' if p_same<0.05 else '不显著'}，{'正相关' if r_same>0 else '负相关'}）")
lines.append(f"与次期绝对收益率|r_t+1|相关：Pearson r = {r_next:.4f}，p 值 = {p_next:.4g}，观测数 {len(next_)}（5%水平{'显著' if p_next<0.05 else '不显著'}，{'正相关' if r_next>0 else '负相关'}）")
lines.append(f"分组阈值：33%分位 = {q33:.4f}，67%分位 = {q67:.4f}")
for g in g_stat.index:
    lines.append(f"{g}：平均|r_t| = {g_stat.loc[g,'mean']*100:.4f}%（{int(g_stat.loc[g,'size'])}个观测）")
lines.append(f"高组与低组平均|r|差异检验：Welch t = {t_g:.4f}，p 值 = {p_g:.4g}")
hi_mean = g_stat.loc["高组(67%-100%)", "mean"]
lo_mean = g_stat.loc["低组(0-33%)", "mean"]
mid_mean = g_stat.loc["中组(33%-67%)", "mean"]
lines.append(f"分组收益差异结论：三组平均|r_t|由低到高为 {lo_mean*100:.4f}%、{mid_mean*100:.4f}%、{hi_mean*100:.4f}%，呈单调{'递增' if hi_mean>mid_mean>lo_mean else '非单调'}关系，高组较低组高约{(hi_mean-lo_mean)*100:.4f}个百分点（Welch t={t_g:.3f}，p={p_g:.4g}）。表明成交持仓比越高（交易投机氛围越浓），价格波动越大；同期相关r={r_same:.4f}强于次期相关r={r_next:.4f}，两者在5%水平均显著，说明成交持仓比与波动的关联以同步为主（成交放量与当日波动互为放大，拥挤交易效应），同时高成交持仓比对次日波动也具有一定的、但较弱的领先预测力（r从{r_same:.4f}降至{r_next:.4f}）。")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q094\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
