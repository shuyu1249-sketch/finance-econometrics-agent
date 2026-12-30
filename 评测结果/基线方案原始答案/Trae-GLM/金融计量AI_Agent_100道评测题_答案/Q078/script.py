# -*- coding: utf-8 -*-
"""Q078 杠杆效应的 EGARCH 检验（沪深300，EGARCH(1,1) vs GARCH(1,1)）"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from arch import arch_model

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q078_杠杆效应的EGARCH检验\Q078_沪深300指数日收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

P = df["收盘价"].astype(float).values
r = pd.Series(np.log(P[1:] / P[:-1]), index=df["日期"].values[1:])   # 日对数收益率，2892 个

# EGARCH(1,1)：ln σ²_t = ω + α(|z_{t-1}| - E|z|) + γ z_{t-1} + β ln σ²_{t-1}
am_e = arch_model(r, mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="normal", rescale=False)
res_e = am_e.fit(disp="off")
# GARCH(1,1)
am_g = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
res_g = am_g.fit(disp="off")

omega_e = res_e.params["omega"]
alpha_e = res_e.params["alpha[1]"]
gamma_e = res_e.params["gamma[1]"]
beta_e = res_e.params["beta[1]"]
p_gam = res_e.pvalues["gamma[1]"]
p_al_e = res_e.pvalues["alpha[1]"]
p_be_e = res_e.pvalues["beta[1]"]

alpha_g = res_g.params["alpha[1]"]
beta_g = res_g.params["beta[1]"]

# 利好/利空 1 个标准差冲击对条件波动的影响（EGARCH 结构）
shock = 1.0
d_good = alpha_e * (shock - np.sqrt(2 / np.pi)) + gamma_e * shock
d_bad = alpha_e * (shock - np.sqrt(2 / np.pi)) - gamma_e * shock
ratio_bad_good = d_bad / d_good if d_good != 0 else np.nan

lines = []
lines.append("数据：沪深300指数日对数收益率，2015-01-05 至 2026-11-30（2892 个观测），arch 包，正态 QMLE")
lines.append("EGARCH(1,1) 设定：ln σ²_t = ω + α(|z_(t-1)| − E|z|) + γ·z_(t-1) + β·ln σ²_(t-1)，z=ε/σ")
lines.append("(1) EGARCH 不对称项 γ：%.6f（p=%.6f）" % (gamma_e, p_gam))
lines.append("(1) γ 的 t 值：%.4f（%s）" % (res_e.tvalues["gamma[1]"], "5% 水平下显著" if p_gam < 0.05 else "5% 水平下不显著"))
lines.append("(2) EGARCH 的 α：%.6f（p=%.6f）" % (alpha_e, p_al_e))
lines.append("(2) EGARCH 的 β：%.6f（p=%.6f）" % (beta_e, p_be_e))
lines.append("（补充）EGARCH 的 ω：%.6f；对数方差持续性由 β 刻画（β=%.4f<1，对数条件方差平稳）" % (omega_e, beta_e))
lines.append("(3) AIC 比较：GARCH(1,1) AIC=%.4f（α=%.4f，β=%.4f，α+β=%.4f）；EGARCH(1,1) AIC=%.4f" % (
    res_g.aic, alpha_g, beta_g, alpha_g + beta_g, res_e.aic))
aic_pref = "EGARCH" if res_e.aic < res_g.aic else "GARCH"
lines.append("    AIC 差（EGARCH−GARCH）=%.4f，按 AIC %s 拟合更优" % (res_e.aic - res_g.aic, aic_pref))
lines.append("    （参考）BIC：GARCH=%.4f，EGARCH=%.4f（%s 更小）" % (res_g.bic, res_e.bic, "GARCH" if res_g.bic < res_e.bic else "EGARCH"))
lev = (gamma_e < 0) and (p_gam < 0.05)
if lev:
    lines.append("(4) 杠杆效应结论：γ=%.4f<0 且 p=%.6f<0.05，5%% 水平下显著，沪深300存在显著杠杆效应——利空消息（负冲击）对波动的抬升大于同等幅度利好消息；1 个标准差冲击下负冲击使 ln σ² 增加 %.4f、正冲击增加 %.4f（约 %.2f 倍）" % (
        gamma_e, p_gam, d_bad, d_good, ratio_bad_good))
else:
    lines.append("(4) 杠杆效应结论：γ=%.4f<0（方向上指向利空冲击影响更大：1 个标准差负冲击使 ln σ² 增加 %.4f，正冲击 %.4f，点估计约 %.2f 倍），但 p=%.4f > 0.05、t=%.2f，5%% 水平下不显著，不能认定沪深300日收益率存在统计上显著的杠杆效应" % (
        gamma_e, d_bad, d_good, ratio_bad_good, p_gam, res_e.tvalues["gamma[1]"]))
    lines.append("    结合 AIC：不对称项不显著且 EGARCH 的 AIC 亦不占优，本样本中对称 GARCH(1,1) 已足够刻画沪深300的波动动态，杠杆效应证据不足")
if lev:
    lines.append("    模型选择：EGARCH 显著捕捉不对称效应且 AIC 更低，建议采用 EGARCH(1,1)")

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q078\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
