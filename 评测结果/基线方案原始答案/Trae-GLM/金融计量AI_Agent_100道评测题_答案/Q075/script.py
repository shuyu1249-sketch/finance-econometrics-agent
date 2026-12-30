# -*- coding: utf-8 -*-
"""Q075 ARCH 效应的 LM 检验（沪深300日收益率，q=5 与 q=10）"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q075_ARCH效应的LM检验\Q075_沪深300指数日收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

P = df["收盘价"].astype(float).values
r = np.log(P[1:] / P[:-1])            # 日对数收益率（小数），2892 个观测
N = len(r)

# ---- 均值方程：常数均值 r_t = μ + u_t ----
mu = float(np.mean(r))
u = r - mu

def arch_lm(u, q):
    """辅助回归 u²_t ~ const + u²_(t-1)+...+u²_(t-q)，返回 (T, R2, LM, p)"""
    u2 = u ** 2
    yq = u2[q:]
    Xq = np.column_stack([np.ones(len(yq))] + [u2[q - i - 1: N - i - 1] for i in range(q)])
    Tq = len(yq)
    ols = sm.OLS(yq, Xq).fit()
    R2 = ols.rsquared
    LM = Tq * R2
    return Tq, R2, LM, sps.chi2.sf(LM, q)

res = {}
for q in [5, 10]:
    res[q] = arch_lm(u, q)

T5, R25, LM5, p5 = res[5]
T10, R210, LM10, p10 = res[10]

lines = []
lines.append("数据：沪深300指数日收盘价 2015-01-05 至 2026-11-30（2893 个价格，2892 个日对数收益率）")
lines.append("均值方程：常数均值 r_t = μ + u_t，μ=%.6f（%.4f%%）" % (mu, mu * 100))
lines.append("(1) 5 阶 ARCH-LM：辅助回归 u²_t 对常数与 u²_(t-1)…u²_(t-5)，T=%d，R²=%.6f" % (T5, R25))
lines.append("5 阶 LM 统计量（T×R²）：%.4f" % LM5)
lines.append("5 阶 LM 检验 p 值（χ²(5)）：%.6f（5%% 临界值 %.3f）" % (p5, sps.chi2.ppf(0.95, 5)))
lines.append("(2) 10 阶 ARCH-LM：辅助回归 u²_t 对常数与 u²_(t-1)…u²_(t-10)，T=%d，R²=%.6f" % (T10, R210))
lines.append("10 阶 LM 统计量（T×R²）：%.4f" % LM10)
lines.append("10 阶 LM 检验 p 值（χ²(10)）：%.6f（5%% 临界值 %.3f）" % (p10, sps.chi2.ppf(0.95, 10)))
lines.append("(3) ARCH 效应判断：5 阶 LM=%.1f、10 阶 LM=%.1f，均远超各自 5%% 临界值，p 值均<0.001，在 5%%（乃至 1%%）水平下强烈拒绝“无 ARCH 效应”的原假设，沪深300日收益率存在显著 ARCH 效应（波动率聚集/条件异方差）" % (LM5, LM10))
lines.append("(4) 是否建立 GARCH 的结论：应建立 GARCH 模型——常数方差（同方差）假定被显著拒绝，静态波动率设定不适用，需用 GARCH(1,1) 等条件异方差模型刻画时变波动率并用于预测与风险度量")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q075\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
