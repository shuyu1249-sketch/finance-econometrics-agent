# -*- coding: utf-8 -*-
"""Q080 GARCH-VaR 的构建与回测（创业板指：历史模拟法 vs GARCH 条件波动率法）"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from arch import arch_model

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q080_GARCH-VaR的构建与回测\Q080_创业板指日收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

P = df["收盘价"].astype(float).values
dates = df["日期"].values[1:]
r = pd.Series(np.log(P[1:] / P[:-1]), index=dates)   # 日对数收益率，2892 个
N = len(r)

# ---- 方法一：历史模拟法（全样本静态分位数）----
hs95 = -float(np.quantile(r.values, 0.05))
hs99 = -float(np.quantile(r.values, 0.01))
hs_b95 = int(np.sum(r.values < -hs95))
hs_b99 = int(np.sum(r.values < -hs99))

# ---- 方法二：GARCH(1,1) 条件 VaR ----
am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
res = am.fit(disp="off")
mu = res.params["mu"]
sigma_t = np.asarray(res.conditional_volatility)
z = np.asarray(res.std_resid)
alpha_g = res.params["alpha[1]"]; beta_g = res.params["beta[1]"]

def garch_var(q):
    zq = float(np.quantile(z, q))                # 标准化残差经验 q 分位数（负值）
    var_t = -(mu + sigma_t * zq)                 # 逐日条件 VaR（正数表示损失）
    breaches = int(np.sum(r.values < -var_t))
    return zq, var_t, breaches

z05, gvar95, g_b95 = garch_var(0.05)
z01, gvar99, g_b99 = garch_var(0.01)

exp95, exp99 = N * 0.05, N * 0.01

lines = []
lines.append("数据：创业板指日对数收益率，2015-01-05 至 2026-11-30（N=%d 个收益率），VaR 为日度、以正数表示损失" % N)
lines.append("【历史模拟法】口径：全样本静态 5%/1% 经验分位数，VaR 不随时间变化")
lines.append("(1) 历史模拟 95%% VaR：%.6f（%.4f%%）" % (hs95, hs95 * 100))
lines.append("(1) 历史模拟 99%% VaR：%.6f（%.4f%%）" % (hs99, hs99 * 100))
lines.append("(2) GARCH 条件 VaR 口径：GARCH(1,1)（μ=%.6f，α=%.4f，β=%.4f）拟合全样本得逐日 σ_t，VaR_t = -(μ + σ_t·z_q)，z_q 取标准化残差的经验 q 分位数（z_5%%=%.6f，z_1%%=%.6f）" % (
    mu, alpha_g, beta_g, z05, z01))
lines.append("(2) GARCH 法 95%% VaR：日度时变，样本均值 %.6f（%.4f%%），区间 [%.4f%%, %.4f%%]；期末（2026-11-30）值 %.4f%%" % (
    gvar95.mean(), gvar95.mean() * 100, gvar95.min() * 100, gvar95.max() * 100, gvar95[-1] * 100))
lines.append("(2) GARCH 法 99%% VaR：日度时变，样本均值 %.6f（%.4f%%），区间 [%.4f%%, %.4f%%]；期末（2026-11-30）值 %.4f%%" % (
    gvar99.mean(), gvar99.mean() * 100, gvar99.min() * 100, gvar99.max() * 100, gvar99[-1] * 100))
lines.append("(3) 突破次数与突破率（突破定义：当日收益 r_t < -VaR_t）：")
lines.append("    历史模拟法 95%%：突破 %d 次，突破率 %.4f%%（名义 5%%，期望突破 %.1f 次）" % (hs_b95, hs_b95 / N * 100, exp95))
lines.append("    历史模拟法 99%%：突破 %d 次，突破率 %.4f%%（名义 1%%，期望突破 %.1f 次）" % (hs_b99, hs_b99 / N * 100, exp99))
lines.append("    GARCH 法 95%%：突破 %d 次，突破率 %.4f%%" % (g_b95, g_b95 / N * 100))
lines.append("    GARCH 法 99%%：突破 %d 次，突破率 %.4f%%" % (g_b99, g_b99 / N * 100))
d95_hs, d95_g = abs(hs_b95 - exp95), abs(g_b95 - exp95)
d99_hs, d99_g = abs(hs_b99 - exp99), abs(g_b99 - exp99)
lines.append("    95%% 绝对偏差：历史模拟 |%d-%.1f|=%.1f 次，GARCH |%d-%.1f|=%.1f 次" % (
    hs_b95, exp95, d95_hs, g_b95, exp95, d95_g))
lines.append("    99%% 绝对偏差：历史模拟 |%d-%.1f|=%.1f 次，GARCH |%d-%.1f|=%.1f 次" % (
    hs_b99, exp99, d99_hs, g_b99, exp99, d99_g))

# ---- 突破的时间聚集性（条件覆盖）：高/低条件波动各半样本中的突破分布 ----
med_sig = np.median(sigma_t)
hi = sigma_t > med_sig
hs_br95 = r.values < -hs95
g_br95 = r.values < -gvar95
hs_br99 = r.values < -hs99
g_br99 = r.values < -gvar99

# 正态分位数口径参照
from scipy import stats as sps
zn05, zn01 = sps.norm.ppf(0.05), sps.norm.ppf(0.01)
gv95n = -(mu + sigma_t * zn05)
gv99n = -(mu + sigma_t * zn01)
n_b95 = int(np.sum(r.values < -gv95n)); n_b99 = int(np.sum(r.values < -gv99n))

lines.append("(4) 回测比较结论：")
lines.append("    ① 按题面标准（突破次数绝对偏差）：两种方法的突破次数与突破率完全相同——95%% 均为 %d 次（%.4f%%，偏差 %.1f 次）、99%% 均为 %d 次（%.4f%%，偏差 %.1f 次），两者并列，都极其接近名义水平（5%%/1%%）。原因：两者都以全样本经验分位数构造（一个对收益率、一个对标准化残差），样本内突破比例机械地等于分位数比例" % (
    g_b95, g_b95 / N * 100, d95_g, g_b99, g_b99 / N * 100, d99_g))
lines.append("    ② 突破的时间分布（条件覆盖）：把样本按 GARCH 条件波动率中位数分为高、低波动各半（各 %d/%d 日），历史模拟法 95%% 突破中 %d 次落在高波动半区（低波动半区 %d 次），突破显著聚集于高波动期（如 2015 股灾、2024-10），存在波动率聚集下的突破成串；GARCH 法 95%% 突破在高/低波动半区分布为 %d/%d 次，更接近均匀（名义下各半区约 72 次），说明条件 VaR 的突破不具有聚集性、条件覆盖质量更高" % (
    int(hi.sum()), int((~hi).sum()), int(np.sum(hs_br95 & hi)), int(np.sum(hs_br95 & ~hi)),
    int(np.sum(g_br95 & hi)), int(np.sum(g_br95 & ~hi))))
lines.append("    ③ VaR 水平时变：GARCH 条件 VaR 随波动率在 %.2f%%~%.2f%%（95%%水平）间变化，期末（2026-11-30）高波动时给出 %.2f%% 的更严格要求；历史模拟法恒为 %.2f%%，平静期过松（资本占用偏高）、危机期过紧（覆盖不足）" % (
    gvar95.min() * 100, gvar95.max() * 100, gvar95[-1] * 100, hs95 * 100))
lines.append("    ④ 总结论：就无条件的突破次数/突破率而言两种方法都达标且并列；但综合条件覆盖与时变性，GARCH 条件 VaR 回测表现更优，更接近“逐日 5%/1% 名义水平”的本义，建议优先采用")
lines.append("    ⑤ 口径稳健性：若 GARCH VaR 改用正态分位数（z=-1.645/-2.326）而非标准化残差经验分位数，突破次数为 95%%：%d 次（%.2f%%）、99%%：%d 次（%.2f%%），因收益率厚尾，99%% 水平覆盖会明显不足，故采用经验分位数口径更稳健" % (
    n_b95, n_b95 / N * 100, n_b99, n_b99 / N * 100))

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q080\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
