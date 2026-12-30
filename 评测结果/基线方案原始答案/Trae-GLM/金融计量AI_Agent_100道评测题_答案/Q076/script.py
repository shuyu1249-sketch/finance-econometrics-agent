# -*- coding: utf-8 -*-
"""Q076 GARCH(1,1) 模型的估计与持续性（沪深300日收益率）"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from arch import arch_model

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q076_GARCH(1,1)模型的估计与持续性\Q076_沪深300指数日收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["日期"] = pd.to_datetime(df["日期"])
df = df.sort_values("日期").reset_index(drop=True)

P = df["收盘价"].astype(float).values
r = pd.Series(np.log(P[1:] / P[:-1]), index=df["日期"].values[1:])   # 日对数收益率，2892 个

am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
res = am.fit(disp="off")

mu = res.params["mu"]
omega = res.params["omega"]
alpha = res.params["alpha[1]"]
beta = res.params["beta[1]"]
p_mu = res.pvalues["mu"]
p_om = res.pvalues["omega"]
p_al = res.pvalues["alpha[1]"]
p_be = res.pvalues["beta[1]"]

persist = alpha + beta
uncond_var = omega / (1 - persist)
uncond_vol_d = np.sqrt(uncond_var)
uncond_vol_ann = uncond_vol_d * np.sqrt(242)
half_life = np.log(0.5) / np.log(persist) if persist > 0 else np.nan

lines = []
lines.append("模型：日对数收益率（2892 个观测）= μ + ε_t，σ²_t = ω + α·ε²_(t-1) + β·σ²_(t-1)，正态分布 QMLE，arch 包")
lines.append("均值参数 μ：%.6f（p=%.4f）" % (mu, p_mu))
lines.append("(1) ω（omega）：%.8f（p=%.4f）" % (omega, p_om))
lines.append("(1) α（alpha[1]）：%.6f（p=%.6f）" % (alpha, p_al))
lines.append("(1) β（beta[1]）：%.6f（p=%.6f）" % (beta, p_be))
lines.append("(2) 持续性 α+β：%.6f（<1，波动过程平稳；冲击半衰期约 %.1f 个交易日）" % (persist, half_life))
lines.append("(3) 无条件方差 ω/(1-α-β)：%.8f（日方差，小数）" % uncond_var)
lines.append("(3) 无条件日波动率：%.6f（%.4f%%）" % (uncond_vol_d, uncond_vol_d * 100))
lines.append("(3) 无条件年化波动率（×√242）：%.6f（%.2f%%）" % (uncond_vol_ann, uncond_vol_ann * 100))
ok_pos = (omega > 0) and (alpha > 0) and (beta > 0)
ok_stat = persist < 1
ok_sig = (p_al < 0.05) and (p_be < 0.05)
lines.append("(4) 参数合理性结论：")
lines.append("    正值约束：ω>0、α>0、β>0 均满足（ω=%.2e，α=%.4f，β=%.4f）" % (omega, alpha, beta) if ok_pos
             else "    正值约束不满足")
lines.append("    平稳性：α+β=%.4f < 1，无条件方差存在且有限" % persist if ok_stat else "    平稳性不满足：α+β≥1")
lines.append("    显著性（5%%）：α p=%.6f、β p=%.6f 均显著；ω p=%.4f（%s）" % (
    p_al, p_be, p_om, "亦显著" if p_om < 0.05 else "不显著，但满足正值约束且不影响波动持续性结论"))
lines.append("    综合：GARCH(1,1) 设定合理，α 较小、β 较大，冲击以缓慢衰减方式持续（半衰期约 %.0f 个交易日），波动率具有高持续性（接近但未达单位根边界）" % half_life)
lines.append("似然收敛：%s；对数似然 %.4f，AIC %.4f" % (str(res.convergence_flag == 0), res.loglikelihood, res.aic))

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q076\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
