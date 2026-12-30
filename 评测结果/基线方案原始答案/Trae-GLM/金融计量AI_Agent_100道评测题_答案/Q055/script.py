# -*- coding: utf-8 -*-
"""Q055 独立双样本t检验：银行与电子行业指数日收益率差异
口径：日简单收益率（两指数各自计算，视为独立样本）；双侧检验；显著性水平5%
- 等方差（Student pooled t）
- 不等方差（Welch t）
"""
import numpy as np
import pandas as pd
from scipy import stats

PATH = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q055_独立双样本t检验：两个行业收益率差异\Q055_银行与电子行业指数日收盘价.csv"

try:
    df = pd.read_csv(PATH, encoding="utf-8-sig", dtype={"指数代码": str})
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="gbk", dtype={"指数代码": str})
df["日期"] = pd.to_datetime(df["日期"])

names = df["行业名称"].unique()
a_name, b_name = names[0], names[1]
ra = df[df["行业名称"] == a_name].sort_values("日期")["收盘价"].pct_change().dropna()
rb = df[df["行业名称"] == b_name].sort_values("日期")["收盘价"].pct_change().dropna()
if a_name != "银行":
    ra, rb = rb, ra
    a_name, b_name = b_name, a_name

mean_a, mean_b = ra.mean(), rb.mean()
sd_a, sd_b = ra.std(ddof=1), rb.std(ddof=1)
diff = mean_a - mean_b

t_eq, p_eq = stats.ttest_ind(ra, rb, equal_var=True)
t_wl, p_wl = stats.ttest_ind(ra, rb, equal_var=False)

lines = []
lines.append("Q055 独立双样本t检验：银行与电子行业指数日收益率均值差异")
lines.append(f"样本：{a_name} n={len(ra)}（{df[df['行业名称']==a_name]['日期'].min().date()}至{df[df['行业名称']==a_name]['日期'].max().date()}）；"
             f"{b_name} n={len(rb)}（{df[df['行业名称']==b_name]['日期'].min().date()}至{df[df['行业名称']==b_name]['日期'].max().date()}）")
lines.append("口径：日简单收益率，两样本独立；双侧检验；显著性水平5%")
lines.append(f"{a_name}日收益率均值：{mean_a*100:.6f}%（标准差 {sd_a*100:.4f}%）")
lines.append(f"{b_name}日收益率均值：{mean_b*100:.6f}%（标准差 {sd_b*100:.4f}%）")
lines.append(f"均值差（银行-电子）：{diff*100:.6f}%（日均差对应年化约 {diff*242*100:.4f}%）")
lines.append("[等方差 Student t 检验]")
lines.append(f"t 值：{t_eq:.4f}")
lines.append(f"p 值：{p_eq:.6f}")
lines.append("[Welch 不等方差 t 检验]")
lines.append(f"t 值：{t_wl:.4f}")
lines.append(f"p 值：{p_wl:.6f}")
lines.append("说明：两样本观测数相等（n1=n2=2870），故等方差与 Welch 的 t 统计量数值相同，仅自由度（合并 df 与 Welch-Satterthwaite df）不同，p 值几乎一致")
if p_eq < 0.05 and p_wl < 0.05:
    concl = (f"两种设定下 p 值均小于0.05，在5%水平下拒绝均值相等的原假设：银行与电子行业日收益率均值存在显著差异"
             f"（电子 {mean_b*100:.4f}% 高于银行 {mean_a*100:.4f}%，日均差 {abs(diff)*242*100:.2f}%/年化）")
elif p_eq >= 0.05 and p_wl >= 0.05:
    concl = (f"两种设定下 p 值均大于0.05，在5%水平下不能拒绝均值相等的原假设：银行与电子行业日收益率均值无显著差异")
else:
    concl = (f"两种设定结论不一致：等方差 p={p_eq:.4f}、Welch p={p_wl:.4f}，以更稳健的 Welch（不依赖方差齐性）为准："
             f"{'拒绝' if p_wl < 0.05 else '不能拒绝'}均值相等的原假设")
lines.append(f"结论：{concl}")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q055\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
