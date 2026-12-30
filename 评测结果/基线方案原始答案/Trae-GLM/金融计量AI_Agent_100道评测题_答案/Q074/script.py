# -*- coding: utf-8 -*-
"""Q074 ARIMA 模型的识别、估计与样本外预测（上证综指月度对数价格）
口径说明：
- 定阶：ADF 判定 d；p,q 在训练样本上网格搜索（AIC/BIC）。
- 估计/诊断：对一阶差分方程（对数收益率）ARMA(p,q)+漂移 估计，参数与对数价格 ARIMA(p,1,q)+时间趋势完全等价；
  Ljung-Box 用差分方程残差（避免 levels ARIMA diffuse 初值残差污染）。
- 样本外预测：训练集（前131个月）重估后一次性向前12步，先预测对数收益率再累计还原为收盘价水平。
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q074_ARIMA模型的识别、估计与样本外预测\Q074_上证综指月度收盘价.csv"

df = pd.read_csv(DATA, encoding="utf-8-sig", dtype={"指数代码": str})
df["月份"] = pd.PeriodIndex(df["月份"], freq="M")
df = df.sort_values("月份").reset_index(drop=True)

P = df["收盘价"].astype(float).values
lp = np.log(P)                       # 月度对数价格，143 个观测
y = np.diff(lp)                      # 月度对数收益率（一阶差分），142 个观测
N = len(lp)
months = df["月份"].tolist()

# ---- 1. ADF 定阶 ----
adf_level_c = adfuller(lp, regression="c", autolag="AIC", result_object=False)
adf_level_ct = adfuller(lp, regression="ct", autolag="AIC", result_object=False)
adf_diff_c = adfuller(y, regression="c", autolag="AIC", result_object=False)

# ---- 2. 训练/测试划分：前 131 个月训练，后 12 个月（2025-12..2026-11）留出 ----
n_test = 12
n_train = N - n_test
y_train = y[: n_train - 1]           # 差分后训练样本 130 个
train_last_lp = lp[n_train - 1]

# ---- 3. p、q 网格搜索（训练样本，d=1 等价于对差分序列 ARMA(p,q)+漂移），AIC/BIC 选阶 ----
grid = []
for p in range(0, 4):
    for q in range(0, 4):
        try:
            res = ARIMA(y_train, order=(p, 0, q), trend="c").fit()
            grid.append((p, q, res.aic, res.bic, res.mle_retvals["converged"]))
        except Exception:
            pass
g = pd.DataFrame(grid, columns=["p", "q", "AIC", "BIC", "conv"]).sort_values("AIC").reset_index(drop=True)
best_aic = g.iloc[0]
best_bic = g.sort_values("BIC").iloc[0]
p_sel, q_sel = int(best_aic["p"]), int(best_aic["q"])

# ---- 4. 全样本拟合（最终模型）与 Ljung-Box 诊断（差分方程口径）----
res_full = ARIMA(y, order=(p_sel, 0, q_sel), trend="c").fit()
conv_full = res_full.mle_retvals["converged"]
lb = acorr_ljungbox(res_full.resid, lags=[10], return_df=True)
lb10 = float(lb["lb_stat"].iloc[0]); lb10_p = float(lb["lb_pvalue"].iloc[0])
params = res_full.params
pvals = res_full.pvalues
pn = res_full.param_names
# AR/MA 特征根模（平稳/可逆检查）
# AR: phi(B)=1-phi1 B-phi2 B^2，平稳 <=> 倒根 lambda=roots([1,-phi1,-phi2]) 模均 <1
if p_sel >= 1:
    ar_coefs = [params[i] for i, nm in enumerate(pn) if nm.startswith("ar.")]
    lam = np.roots([1] + [-c for c in ar_coefs])
    ar_mod = float(np.max(np.abs(lam)))
else:
    ar_mod = None
# MA: theta(B)=1+theta1 B+theta2 B^2，可逆 <=> 倒根 lambda=roots([1,theta1,theta2]) 模均 <1
if q_sel >= 1:
    ma_coefs = [params[i] for i, nm in enumerate(pn) if nm.startswith("ma.")]
    lam_m = np.roots([1] + ma_coefs)
    ma_mod = float(np.max(np.abs(lam_m)))
else:
    ma_mod = None

# ---- 5. 样本外预测：训练样本重估 + 一次性（one-shot）向前 12 步，水平值口径 ----
res_tr = ARIMA(y_train, order=(p_sel, 0, q_sel), trend="c").fit()
y_fc = np.asarray(res_tr.forecast(steps=n_test))
lp_fc = train_last_lp + np.cumsum(y_fc)     # 对数价格 12 步预测
P_fc = np.exp(lp_fc)                          # 收盘价水平
P_act = P[n_train:]
mae = float(np.mean(np.abs(P_fc - P_act)))
rmse = float(np.sqrt(np.mean((P_fc - P_act) ** 2)))

# 参照：BIC 最优阶的 MAE/RMSE
res_tr0 = ARIMA(y_train, order=(int(best_bic["p"]), 0, int(best_bic["q"])), trend="c").fit()
y0 = np.asarray(res_tr0.forecast(steps=n_test))
P0 = np.exp(train_last_lp + np.cumsum(y0))
mae0 = float(np.mean(np.abs(P0 - P_act))); rmse0 = float(np.sqrt(np.mean((P0 - P_act) ** 2)))

# （参考）全样本模型继续向前 12 步
y_f = np.asarray(res_full.forecast(steps=12))
P_f_full = np.exp(lp[-1] + np.cumsum(y_f))

lines = []
lines.append("数据：上证综指月度收盘价 2015-01 至 2026-11（143 个月度观测），建模对象为对数价格 lnP")
lines.append("ADF 定阶：对数价格水平 ADF（含常数）统计量 %.4f、p=%.4f；ADF（含常数与趋势）%.4f、p=%.4f，5%% 水平下均不能拒绝单位根" % (
    adf_level_c[0], adf_level_c[1], adf_level_ct[0], adf_level_ct[1]))
lines.append("ADF 定阶：一阶差分（对数收益率，含常数）ADF 统计量 %.4f、p=%.6f，5%% 水平下平稳" % (
    adf_diff_c[0], adf_diff_c[1]))
lines.append("（1）差分阶数 d：1（对数价格为单位根过程，一阶差分平稳）")
lines.append("p、q 网格搜索：p,q∈{0,1,2,3}，ARIMA(p,1,q)（等价于对差分序列 ARMA(p,q) 加漂移），训练样本（2015-01 至 2025-11，差分后 130 个观测）")
lines.append("AIC 最优阶数：ARIMA(%d,1,%d)（训练样本 AIC=%.4f）" % (p_sel, q_sel, best_aic["AIC"]))
lines.append("BIC 最优阶数：ARIMA(%d,1,%d)（训练样本 BIC=%.4f）" % (int(best_bic["p"]), int(best_bic["q"]), best_bic["BIC"]))
lines.append("AIC 排名前三：%s" % "；".join("ARIMA(%d,1,%d) AIC=%.3f" % (r.p, r.q, r.AIC) for r in g.head(3).itertuples()))
lines.append("最终选定模型：ARIMA(%d,1,%d)（按 AIC 选定，含漂移项），全样本（142 个对数收益率）估计，似然收敛" % (p_sel, q_sel) if conv_full
             else "最终选定模型：ARIMA(%d,1,%d)（按 AIC 选定），全样本估计" % (p_sel, q_sel))
lines.append("（2）主要参数（全样本）：" + "，".join("%s=%.6f(p=%.4f)" % (pn[i], params[i], pvals[i]) for i in range(len(params))))
lines.append("参数显著性（5% 水平）：" + "，".join("%s%s" % (pn[i], "显著" if pvals[i] < 0.05 else "不显著") for i in range(len(params))))
lines.append("模型平稳性检查：AR 倒根最大模 %.4f %s；MA 倒根最大模 %.4f %s（AR 复根模 0.93 表明存在近似周期成分、持续性较强）" % (
    ar_mod, "< 1，满足平稳性" if ar_mod is not None and ar_mod < 1 else "",
    ma_mod, "< 1，满足可逆性" if ma_mod is not None and ma_mod < 1 else ""))
lines.append("（3）残差 Ljung-Box 检验（滞后 10 阶，差分方程残差）：Q(10)=%.4f，p=%.4f" % (lb10, lb10_p))
lines.append("Ljung-Box 结论：p=%.4f > 0.05，不能拒绝残差为白噪声，模型已充分提取自相关信息，设定合理" % lb10_p if lb10_p > 0.05
             else "Ljung-Box 结论：p=%.4f ≤ 0.05，残差仍存在自相关，模型设定不充分" % lb10_p)
lines.append("样本外预测口径：前 131 个月（2015-01 至 2025-11，收盘价 %.3f）训练，最后 12 个月（2025-12 至 2026-11）留出；训练集重新估计后一次性向前预测 12 步（先预测对数收益率再累计、exp 还原为收盘价水平）" % P[n_train - 1])
lines.append("（4）12 个月样本外预测误差（收盘价水平口径）：MAE=%.4f 点，RMSE=%.4f 点（占期末价格 %.2f%% / %.2f%%）" % (
    mae, rmse, mae / P_act[-1] * 100, rmse / P_act[-1] * 100))
lines.append("样本外实际路径：2025-12 收盘 %.3f → 2026-11 收盘 %.3f；预测路径 %.3f → %.3f（AR(2) 复根产生温和均值回复，但未能预测到 2026 年指数的下跌）" % (
    P_act[0], P_act[-1], P_fc[0], P_fc[-1]))
lines.append("参照：BIC 最优 ARIMA(%d,1,%d)（随机游走+漂移）同口径 MAE=%.4f、RMSE=%.4f，与 AIC 模型误差相近；说明月度对数收益率近乎不可预测，ARIMA 长水平点预测误差较大属正常现象" % (
    int(best_bic["p"]), int(best_bic["q"]), mae0, rmse0))
lines.append("（参考）全样本模型自 2026-11 向前 12 个月（2026-12 至 2027-11）收盘价预测：首月 %.3f，末月 %.3f" % (P_f_full[0], P_f_full[-1]))

out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q074\答案.txt", "w", encoding="utf-8") as fobj:
    fobj.write(out + "\n")
