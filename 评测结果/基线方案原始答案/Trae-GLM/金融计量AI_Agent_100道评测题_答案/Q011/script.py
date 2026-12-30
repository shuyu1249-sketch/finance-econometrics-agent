# -*- coding: utf-8 -*-
"""
Q011 中国市场三因子模型估计与 Alpha 检验（贵州茅台 600519）
样本：与 Q010 完全相同——D03 面板中 600519 的月收益率与 D04 中国市场因子表
      按月份内连接、两者均有效的月份。
模型：(R_i - RF) = alpha + b1*Mkt_RF + b2*SMB + b3*HML + e
标准误：Newey-West（Bartlett 核，滞后 4 期，HAC）
另做：同样本 CAPM 对照、H0: b2=b3=0 联合 F 检验
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q011"
CODE = "600519"
NW_LAGS = 4

# ---------- 1. 读取与样本构建（与 Q010 完全相同的样本） ----------
panel = pd.read_csv(
    rf"{ROOT}\01_共享数据\D03_上市公司月度面板.csv",
    usecols=["股票代码", "月份", "月收益率"],
    dtype={"股票代码": str, "月份": str},
)
stock = panel[panel["股票代码"] == CODE].dropna(subset=["月收益率"]).copy()
fac = pd.read_csv(
    rf"{ROOT}\01_共享数据\D04_中国市场因子.csv", dtype={"月份": str}
)
df = stock.merge(fac, on="月份", how="inner")
# 内连接后剔除任一回归变量缺失的月份
df = df.dropna(subset=["月收益率", "RF", "Mkt_RF", "SMB", "HML"]).copy()
df = df.sort_values("月份").reset_index(drop=True)
df["exret"] = df["月收益率"] - df["RF"]
n = len(df)
print(f"样本期：{df['月份'].min()} ~ {df['月份'].max()}，样本量 n = {n}")

# ---------- 2. 三因子回归（Newey-West 滞后 4） ----------
X3 = sm.add_constant(df[["Mkt_RF", "SMB", "HML"]])
m3 = sm.OLS(df["exret"], X3)
r3 = m3.fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
# 同方差（经典）版本，用于联合检验的对照
r3_ols = m3.fit()


def result_rows(res, names, label):
    rows = []
    ci = res.conf_int()
    for nm in names:
        k = "const" if nm in ("alpha", "α") else nm
        rows.append(
            {
                "模型": label,
                "变量": nm,
                "系数": res.params[k],
                "标准误_NW4": res.bse[k],
                "t值": res.tvalues[k],
                "p值": res.pvalues[k],
                "CI95下限": ci.loc[k, 0],
                "CI95上限": ci.loc[k, 1],
            }
        )
    return rows


names3 = ["alpha", "Mkt_RF", "SMB", "HML"]
rows3 = result_rows(r3, names3, "三因子")
tbl3 = pd.DataFrame(rows3)
tbl3["R2"] = r3.rsquared
tbl3["调整R2"] = r3.rsquared_adj
tbl3["样本量"] = n
tbl3["标准误类型"] = f"Newey-West(滞后{NW_LAGS})"
tbl3.to_csv(rf"{OUT}\三因子回归结果表.csv", index=False, encoding="utf-8-sig")
print("\n=== 三因子回归（NW4） ===")
print(
    tbl3[["变量", "系数", "标准误_NW4", "t值", "p值", "CI95下限", "CI95上限"]]
    .to_string(index=False)
)
print(f"R2={r3.rsquared:.6f}  调整R2={r3.rsquared_adj:.6f}")

# ---------- 3. 同样本 CAPM 对照（复现 Q010 设定） ----------
X1 = sm.add_constant(df[["Mkt_RF"]])
m1 = sm.OLS(df["exret"], X1)
r1 = m1.fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
tbl1 = pd.DataFrame(result_rows(r1, ["alpha", "Mkt_RF"], "CAPM"))
tbl1["R2"] = r1.rsquared
tbl1["调整R2"] = r1.rsquared_adj
tbl1["样本量"] = n
tbl1["标准误类型"] = f"Newey-West(滞后{NW_LAGS})"
tbl1.to_csv(rf"{OUT}\CAPM回归结果表.csv", index=False, encoding="utf-8-sig")

comp = pd.DataFrame(
    {
        "模型": ["CAPM(Q010)", "三因子", "变化(三因子-CAPM)"],
        "alpha": [r1.params["const"], r3.params["const"],
                  r3.params["const"] - r1.params["const"]],
        "alpha_t值": [r1.tvalues["const"], r3.tvalues["const"],
                      r3.tvalues["const"] - r1.tvalues["const"]],
        "alpha_p值": [r1.pvalues["const"], r3.pvalues["const"], np.nan],
        "alpha_5%显著": [
            "是" if r1.pvalues["const"] < 0.05 else "否",
            "是" if r3.pvalues["const"] < 0.05 else "否",
            "",
        ],
        "beta_Mkt_RF": [r1.params["Mkt_RF"], r3.params["Mkt_RF"],
                        r3.params["Mkt_RF"] - r1.params["Mkt_RF"]],
        "R2": [r1.rsquared, r3.rsquared, r3.rsquared - r1.rsquared],
        "调整R2": [r1.rsquared_adj, r3.rsquared_adj,
                   r3.rsquared_adj - r1.rsquared_adj],
        "样本量": [n, n, 0],
    }
)
comp.to_csv(rf"{OUT}\与CAPM对照表.csv", index=False, encoding="utf-8-sig")
print("\n=== 与 CAPM 对照 ===")
print(comp.to_string(index=False))

# ---------- 4. 联合检验 H0: b_SMB = b_HML = 0 ----------
R = np.zeros((2, 4))
R[0, 2] = 1.0  # SMB
R[1, 3] = 1.0  # HML
wt_hac = r3.wald_test(R, use_f=True, scalar=True)     # NW(HAC) 协方差下的 Wald F
wt_ols = r3_ols.wald_test(R, use_f=True, scalar=True)  # 经典同方差 F
jt = pd.DataFrame(
    {
        "检验": ["联合F检验(H0: β_SMB=β_HML=0)", "联合F检验_经典同方差口径"],
        "统计量类型": ["Wald F(Newey-West 4期协方差)", "F(经典同方差)"],
        "F统计量": [float(wt_hac.statistic), float(wt_ols.statistic)],
        "分子自由度": [2, 2],
        "分母自由度": [r3.df_resid, r3_ols.df_resid],
        "p值": [float(wt_hac.pvalue), float(wt_ols.pvalue)],
        "结论": [
            "拒绝H0" if wt_hac.pvalue < 0.05 else "不能拒绝H0",
            "拒绝H0" if wt_ols.pvalue < 0.05 else "不能拒绝H0",
        ],
    }
)
jt.to_csv(rf"{OUT}\联合检验结果.csv", index=False, encoding="utf-8-sig")
print("\n=== 联合检验 H0: β_SMB = β_HML = 0 ===")
print(jt.to_string(index=False))

print("\n输出完成：三因子回归结果表.csv / CAPM回归结果表.csv / 与CAPM对照表.csv / 联合检验结果.csv")
