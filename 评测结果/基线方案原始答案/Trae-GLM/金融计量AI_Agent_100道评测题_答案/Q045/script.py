# -*- coding: utf-8 -*-
# Q045 历史模拟法VaR与突破统计
# 数据: 2015-01-05 至 2026-11-30 日频, 沪深300指数收盘价
# 方法: 历史模拟法; 经验分位数线性插值; VaR以正数表示损失; 静态回测(样本内)
import pandas as pd
import numpy as np

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q045_历史模拟法VaR与突破统计\Q045_沪深300指数日收盘价.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q045\答案.txt"

df = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
df["收盘价"] = pd.to_numeric(df["收盘价"])
df = df.sort_values("日期")
r = df["收盘价"].pct_change().dropna()  # 日简单收益率
n = len(r)

lines = []
lines.append("Q045 历史模拟法VaR与突破统计（沪深300指数，2015-01-05至2026-11-30，日频）")
lines.append("口径：日简单收益率全样本；历史模拟法VaR = -经验分位数（numpy线性插值），以正数表示损失；突破定义为日收益 < -VaR（样本内静态回测）")
lines.append(f"日收益观测数：{n}")

V = {}
for cl, p in (("95%", 0.05), ("99%", 0.01)):
    q = np.quantile(r, p)          # 经验分位数（线性插值），为负
    var = -q                        # 正数损失
    breaches = (r < -var).sum()
    rate = breaches / n
    expected = p * n
    V[cl] = (var, breaches, rate, expected)
    lines.append(f"{cl}置信水平单日VaR：{var*100:.4f}%（对应收益分布{int((1-p)*100)}%经验分位数{q*100:.4f}%）")
    lines.append(f"{cl}VaR样本内突破次数：{breaches}次（日收益 < -VaR 的天数）")
    lines.append(f"{cl}VaR样本内突破率：{rate*100:.4f}%（{breaches}/{n}）")
    lines.append(f"{cl}VaR期望突破次数（名义）：{expected:.1f}次，期望突破率{p*100:.0f}%；实际突破{'多于' if breaches>expected else '少于' if breaches<expected else '等于'}名义预期")

v95, b95, r95, _ = V["95%"]
v99, b99, r99, _ = V["99%"]
lines.append(f"结论：历史模拟法下沪深300单日VaR(95%)为{v95*100:.4f}%、VaR(99%)为{v99*100:.4f}%；样本内突破率分别为{r95*100:.4f}%（{b95}次）与{r99*100:.4f}%（{b99}次），与名义5%/1%水平基本一致，历史模拟法对该样本极端损失的覆盖基本合理")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for ln in lines:
    print(ln)
