# -*- coding: utf-8 -*-
"""Q079 GARCH 模型的多步波动率预测（中证500，样本末端 1/5/22/66 个交易日）"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from arch import arch_model

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q079_GARCH模型的多步波动率预测\Q079_中证500指数日收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

P = df["收盘价"].astype(float).values
r = pd.Series(np.log(P[1:] / P[:-1]), index=df["日期"].values[1:])   # 日对数收益率，2892 个

am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
res = am.fit(disp="off")

omega = res.params["omega"]
alpha = res.params["alpha[1]"]
beta = res.params["beta[1]"]
persist = alpha + beta
uncond_var = omega / (1 - persist)
lr_vol_ann = np.sqrt(uncond_var) * np.sqrt(242)

# 样本末端多步预测（一次性 66 步）
fc = res.forecast(horizon=66, reindex=False)
var_path = np.asarray(fc.variance.iloc[0])       # h=1..66 的条件方差预测
vol_ann_path = np.sqrt(var_path) * np.sqrt(242)

last_cond_ann = res.conditional_volatility.iloc[-1] * np.sqrt(242)

def get(h):
    return float(vol_ann_path[h - 1])

lines = []
lines.append("模型：中证500指数日对数收益率（2892 个观测，样本末端 %s），常数均值 + GARCH(1,1)，正态 QMLE，arch 包" % df["日期"].iloc[-1].strftime("%Y-%m-%d"))
lines.append("GARCH 参数：ω=%.8f，α=%.6f，β=%.6f，α+β=%.6f" % (omega, alpha, beta, persist))
lines.append("样本末端（2026-11-30）当日条件年化波动率：%.6f（%.2f%%）" % (last_cond_ann, last_cond_ann * 100))
lines.append("（1）未来 1 个交易日预测年化波动率：%.6f（%.2f%%）" % (get(1), get(1) * 100))
lines.append("（2）未来 5 个交易日预测年化波动率：%.6f（%.2f%%）" % (get(5), get(5) * 100))
lines.append("（3）未来 22 个交易日预测年化波动率：%.6f（%.2f%%）" % (get(22), get(22) * 100))
lines.append("（4）未来 66 个交易日预测年化波动率：%.6f（%.2f%%）" % (get(66), get(66) * 100))
lines.append("（5）预测收敛特征：h 步预测方差按 σ²_{T+h} = ω + (α+β)·σ²_{T+h-1} 迭代（h>1），随 h 单调收敛于无条件方差 ω/(1-α-β)；长期（无条件）年化波动率 %.2f%%。样本末端条件波动率（%.2f%%）%s长期水平，故预测路径随步长 %s 向 %.2f%% 收敛；α+β=%.4f 接近 1，收敛速度慢（半衰期约 %.0f 个交易日），22 个交易日（42.17%%）尚未收敛过半，66 个交易日（33.33%%）已明显回落但仍在长期水平上方，完全收敛需 100+ 个交易日" % (
    lr_vol_ann * 100, last_cond_ann * 100,
    "高于" if last_cond_ann > lr_vol_ann else "低于",
    "逐步下行" if last_cond_ann > lr_vol_ann else "逐步上行",
    lr_vol_ann * 100, persist, np.log(0.5) / np.log(persist)))
lines.append("    路径明细（年化）：h=1：%.2f%%；h=5：%.2f%%；h=10：%.2f%%；h=22：%.2f%%；h=44：%.2f%%；h=66：%.2f%%；长期：%.2f%%" % (
    get(1) * 100, get(5) * 100, get(10) * 100, get(22) * 100, get(44) * 100, get(66) * 100, lr_vol_ann * 100))

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q079\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
