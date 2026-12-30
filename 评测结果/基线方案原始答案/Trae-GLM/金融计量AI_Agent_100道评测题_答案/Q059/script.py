# -*- coding: utf-8 -*-
"""Q059 CAPM单因子回归与Beta估计：比亚迪 vs 沪深300
口径：
- 日简单收益率；三个序列按日期内连接（inner join）取共同交易日
- 无风险利率：一年期国债收益率（列名 收益率_1年，单位%），年化折算到日：rf_daily = 收益率_1年/100/242
- 超额收益：比亚迪超额 = 个股日收益 − rf_daily；市场超额 = 沪深300日收益 − rf_daily
- OLS：比亚迪超额 = Alpha + Beta×市场超额 + e；普通标准误与 Newey-West（HAC）标准误，
  HAC 滞后阶数按 Newey-West(1994) 自动选择 m = floor(4*(T/100)^(2/9))
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q059_CAPM单因子回归与Beta估计"

def read_csv(path, **kw):
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="gbk", **kw)

stock = read_csv(BASE + r"\Q059_比亚迪日收盘价.csv", dtype={"股票代码": str})
mkt = read_csv(BASE + r"\Q059_沪深300日收盘价.csv", dtype={"指数代码": str})
rf = read_csv(BASE + r"\Q059_一年期国债收益率.csv")

stock["日期"] = pd.to_datetime(stock["日期"])
mkt["日期"] = pd.to_datetime(mkt["日期"])
rf["日期"] = pd.to_datetime(rf["日期"])

s = stock.sort_values("日期").set_index("日期")["收盘价"].rename("p_stock")
m = mkt.sort_values("日期").set_index("日期")["收盘价"].rename("p_mkt")
rfrf = rf.sort_values("日期").set_index("日期")["收益率_1年"].rename("rf_ann_pct")

data = pd.concat([s, m, rfrf], axis=1, join="inner").dropna()
data["r_stock"] = data["p_stock"].pct_change()
data["r_mkt"] = data["p_mkt"].pct_change()
data["rf_daily"] = data["rf_ann_pct"] / 100.0 / 242.0
data = data.dropna(subset=["r_stock", "r_mkt"])

y = (data["r_stock"] - data["rf_daily"]).rename("ex_stock")
x = (data["r_mkt"] - data["rf_daily"]).rename("ex_mkt")
X = sm.add_constant(x)
T = len(y)

res_ols = sm.OLS(y, X).fit()
nw_lags = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
res_nw = sm.OLS(y, X).fit().get_robustcov_results(cov_type="HAC", maxlags=nw_lags)

alpha, beta = res_ols.params["const"], res_ols.params["ex_mkt"]
bname = "ex_mkt"
alpha_se, beta_se = res_ols.bse["const"], res_ols.bse[bname]
alpha_t, beta_t = res_ols.tvalues["const"], res_ols.tvalues[bname]
alpha_p, beta_p = res_ols.pvalues["const"], res_ols.pvalues[bname]
alpha_se_nw = res_nw.bse[0]
beta_se_nw = res_nw.bse[1]
alpha_t_nw = res_nw.tvalues[0]
beta_t_nw = res_nw.tvalues[1]
alpha_p_nw = res_nw.pvalues[0]
beta_p_nw = res_nw.pvalues[1]
r2 = res_ols.rsquared

mean_rf_ann = data["rf_ann_pct"].mean()

lines = []
lines.append("Q059 CAPM单因子回归与Beta估计：比亚迪相对沪深300")
lines.append(f"样本区间：{data.index.min().date()} 至 {data.index.max().date()}（三序列共同交易日，日收益样本 T={T}）")
lines.append("口径：日简单收益率；rf_daily = 一年期国债收益率%/100/242（样本期平均一年期国债收益率 "
             f"{mean_rf_ann:.4f}%，对应平均 rf_daily≈{mean_rf_ann/100/242*100:.6f}%）；"
             "超额收益=日收益−rf_daily；OLS 含截距；普通标准误与 Newey-West(HAC) 标准误（滞后阶数按 Newey-West(1994) 自动选择 m=floor(4*(T/100)^(2/9))）")
lines.append(f"[Alpha（日频截距）]")
lines.append(f"Alpha（日）：{alpha*100:.6f}%（{alpha:.8f}）")
lines.append(f"Alpha 年化（×242）：{alpha*242*100:.4f}%")
lines.append(f"Alpha t 值（普通标准误）：{alpha_t:.4f}，p 值：{alpha_p:.6f}")
lines.append(f"Alpha t 值（Newey-West，滞后{nw_lags}）：{alpha_t_nw:.4f}，p 值：{alpha_p_nw:.6f}")
lines.append(f"[Beta]")
lines.append(f"Beta：{beta:.6f}")
lines.append(f"Beta t 值（普通标准误）：{beta_t:.4f}")
lines.append(f"Beta t 值（Newey-West，滞后{nw_lags}）：{beta_t_nw:.4f}")
lines.append(f"Beta 标准误（普通 / Newey-West）：{beta_se:.6f} / {beta_se_nw:.6f}")
lines.append(f"[R²]")
lines.append(f"R²：{r2:.6f}")
sig_a = (alpha_p < 0.05) and (alpha_p_nw < 0.05)
if sig_a:
    concl = (f"Alpha 在5%水平下显著异于零（普通 p={alpha_p:.4f}，Newey-West p={alpha_p_nw:.4f}），"
             f"年化 Alpha {alpha*242*100:.2f}%，比亚迪在控制市场风险后仍有显著超额收益（显著正 Alpha），"
             f"与CAPM 假设（超额收益完全由 Beta 解释）相悖")
else:
    concl = (f"Alpha 在5%水平下不显著异于零（普通 p={alpha_p:.4f}，Newey-West p={alpha_p_nw:.4f}），"
             f"年化 Alpha {alpha*242*100:.2f}% 的点估计不具统计显著性，不能拒绝 CAPM 的 Alpha=0 原假设，"
             f"样本期比亚迪的超额收益可由市场因子（Beta={beta:.2f}）解释")
lines.append(f"[结论]")
lines.append(f"结论：{concl}")
out = "\n".join(lines)
print(out)
with open(r"D:\文档\Trae-CN\default\fin_eval\answers\Q059\答案.txt", "w", encoding="utf-8") as f:
    f.write(out + "\n")
