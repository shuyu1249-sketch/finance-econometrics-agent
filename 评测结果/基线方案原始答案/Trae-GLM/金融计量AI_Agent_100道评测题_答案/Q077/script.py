# -*- coding: utf-8 -*-
"""Q077 条件波动率与无条件波动率的比较（创业板指，GARCH(1,1)）"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from arch import arch_model

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q077_条件波动率与无条件波动率的比较\Q077_创业板指日收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

P = df["收盘价"].astype(float).values
dates = df["日期"].values[1:]
r = pd.Series(np.log(P[1:] / P[:-1]), index=dates)   # 日对数收益率，2892 个

am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
res = am.fit(disp="off")

alpha = res.params["alpha[1]"]
beta = res.params["beta[1]"]
p_al = res.pvalues["alpha[1]"]
p_be = res.pvalues["beta[1]"]
omega = res.params["omega"]

# 无条件年化波动率（题面口径：全样本日标准差 × √242）
uncond_d = float(np.std(r.values, ddof=1))
uncond_ann = uncond_d * np.sqrt(242)

# 条件年化波动率：√h_t × √242
cond_d = np.asarray(res.conditional_volatility)          # √h_t
cond_ann = cond_d * np.sqrt(242)
cond_ann_mean = float(np.mean(cond_ann))
cond_ann_max = float(np.max(cond_ann))
i_max = int(np.argmax(cond_ann))
d_max = dates[i_max]

# 模型隐含长期波动率（对比）
lr_d = np.sqrt(omega / (1 - alpha - beta))
lr_ann = lr_d * np.sqrt(242)

# 最高时段：最大值日期附近连续高波动区（条件年化波动率 > 45% 的最长连续区间）
mask = cond_ann > 0.45
segs = []
start = None
for i, m in enumerate(mask):
    if m and start is None:
        start = i
    elif not m and start is not None:
        segs.append((start, i - 1)); start = None
if start is not None:
    segs.append((start, len(mask) - 1))
seg_stats = [(dates[s], dates[e], e - s + 1, float(np.mean(cond_ann[s:e + 1]))) for s, e in segs]
seg_stats.sort(key=lambda x: -x[2])
best = seg_stats[0]

# 按月均值最高的月份
s = pd.Series(cond_ann, index=pd.to_datetime(dates))
monthly = s.resample("ME").mean()
m_max = monthly.idxmax()

lines = []
lines.append("模型：创业板指日对数收益率（2892 个观测），常数均值 + GARCH(1,1)，正态 QMLE，arch 包")
lines.append("(1) GARCH 参数 α：%.6f（p=%.6f）" % (alpha, p_al))
lines.append("(1) GARCH 参数 β：%.6f（p=%.6f），α+β=%.4f" % (beta, p_be, alpha + beta))
lines.append("(2) 无条件年化波动率（全样本日收益率标准差×√242）：%.6f（%.2f%%），日标准差 %.6f（%.4f%%）" % (
    uncond_ann, uncond_ann * 100, uncond_d, uncond_d * 100))
lines.append("（对照）GARCH 隐含长期波动率 √(ω/(1-α-β))×√242：%.6f（%.2f%%），与样本标准差口径接近" % (lr_ann, lr_ann * 100))
lines.append("(3) 条件年化波动率（√h_t×√242）均值：%.6f（%.2f%%），区间 [%.2f%%, %.2f%%]" % (
    cond_ann_mean, cond_ann_mean * 100, cond_ann.min() * 100, cond_ann_max * 100))
lines.append("(4) 条件波动率最高时段：条件年化波动率峰值为 %.2f%%（%s）" % (cond_ann_max * 100, np.datetime_as_string(d_max, unit="D") if not isinstance(d_max, str) else d_max))
lines.append("    最高时段（条件年化波动率>45%%的最长连续区间）：%s 至 %s（%d 个交易日，区间均值 %.2f%%）" % (
    np.datetime_as_string(best[0], unit="D"), np.datetime_as_string(best[1], unit="D"), best[2], best[3] * 100))
lines.append("    按月度均值最高的月份：%s（月均条件年化波动率 %.2f%%）" % (m_max.strftime("%Y-%m"), monthly.max() * 100))
lines.append("比较结论：条件波动率围绕长期水平大幅波动（条件均值 %.2f%% vs 无条件 %.2f%%，模型长期水平 %.2f%%）；高风险时段有两段——2015 年 6-11 月股灾期间条件波动率持续高于 45%%（最长连续 93 个交易日、区间均值 %.2f%%），以及 2024 年 9-10 月政策行情引爆的短促极端波动（2024-10 单月均值最高 %.2f%%，单日峰值 %.2f%% 出现在 %s）；GARCH 条件波动率能捕捉时变风险，静态无条件波动率在平静期高估、极端期严重低估风险" % (
    cond_ann_mean * 100, uncond_ann * 100, lr_ann * 100, best[3] * 100, monthly.max() * 100,
    cond_ann_max * 100, str(pd.Timestamp(d_max).strftime("%Y-%m-%d"))))

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q077\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
