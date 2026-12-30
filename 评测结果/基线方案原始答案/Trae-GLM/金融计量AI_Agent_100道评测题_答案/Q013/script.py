# -*- coding: utf-8 -*-
"""
Q013 滚动窗口 CAPM 贝塔稳定性（贵州茅台 600519）
1) Q013 专用 D03_贵州茅台月度面板 + D04 中国市场因子，按月份内连接，双方有效
2) 全样本 CAPM：(r_i - RF) = alpha + beta*Mkt_RF + eps（OLS 标准误）
3) 60 个月滚动窗口、每次前移 1 个月（窗口内须满 60 个月）
4) 分段：窗口结束月 2015-01~2019-12 vs 2020-01~2025-12
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q013"
CODE = "600519"
WINDOW = 60

# ---------- 1. 样本与合并 ----------
stock = pd.read_csv(
    rf"{ROOT}\02_题目数据\Q013_滚动窗口CAPM贝塔稳定性\D03_贵州茅台月度面板.csv",
    usecols=["股票代码", "月份", "月收益率"],
    dtype={"股票代码": str, "月份": str},
)
stock = stock[stock["股票代码"] == CODE]
fac = pd.read_csv(rf"{ROOT}\01_共享数据\D04_中国市场因子.csv", dtype={"月份": str})
df = stock.merge(fac, on="月份", how="inner")
df = df.dropna(subset=["月收益率", "RF", "Mkt_RF"]).sort_values("月份").reset_index(drop=True)
df["exret"] = df["月收益率"] - df["RF"]
n = len(df)
print(f"最终样本期：{df['月份'].min()} ~ {df['月份'].max()}，月数 n = {n}")

# ---------- 2. 全样本 CAPM ----------
X = sm.add_constant(df[["Mkt_RF"]])
res = sm.OLS(df["exret"], X).fit()
fs_rows = []
ci = res.conf_int()
for k, nm in [("const", "alpha"), ("Mkt_RF", "beta")]:
    fs_rows.append(
        {
            "参数": nm,
            "系数": res.params[k],
            "标准误": res.bse[k],
            "t值": res.tvalues[k],
            "p值": res.pvalues[k],
            "CI95下限": ci.loc[k, 0],
            "CI95上限": ci.loc[k, 1],
        }
    )
full_tab = pd.DataFrame(fs_rows)
full_tab.to_csv(rf"{OUT}\全样本回归表.csv", index=False, encoding="utf-8-sig")
print("\n=== 全样本 CAPM（OLS） ===")
print(full_tab.to_string(index=False))
print(f"R2 = {res.rsquared:.6f}，样本量 = {n}")

# ---------- 3. 60 个月滚动窗口（每次前移 1 个月） ----------
betas = []
for i in range(WINDOW - 1, n):
    w = df.iloc[i - WINDOW + 1 : i + 1]
    assert len(w) == WINDOW
    r = sm.OLS(w["exret"], sm.add_constant(w[["Mkt_RF"]])).fit()
    betas.append({"窗口结束月份": w["月份"].iloc[-1], "beta": r.params["Mkt_RF"], "窗口样本量": int(r.nobs)})
roll = pd.DataFrame(betas)
roll.to_csv(rf"{OUT}\滚动beta序列.csv", index=False, encoding="utf-8-sig")
n_win = len(roll)
b_mean, b_min, b_max = roll["beta"].mean(), roll["beta"].min(), roll["beta"].max()
share_gt1 = (roll["beta"] > 1).mean()
month_min = roll.loc[roll["beta"].idxmin(), "窗口结束月份"]
month_max = roll.loc[roll["beta"].idxmax(), "窗口结束月份"]
print(f"\n窗口数 = {n_win}；β 均值 = {b_mean:.6f}，最小 = {b_min:.6f}（结束月 {month_min}），"
      f"最大 = {b_max:.6f}（结束月 {month_max}）；β>1 窗口占比 = {share_gt1:.4f}")

# ---------- 4. 分段比较 ----------
roll["seg"] = np.where(
    roll["窗口结束月份"] <= "2019-12", "2015-01~2019-12",
    np.where(roll["窗口结束月份"] >= "2020-01", "2020-01~2025-12", "其他"),
)
seg_tab = (
    roll.groupby("seg")["beta"]
    .agg(窗口数="count", 均值="mean", 标准差="std", 最小值="min", 最大值="max")
    .reset_index()
)
seg_tab["区间说明"] = [
    f"窗口结束月落在{r['seg']}的滚动窗口" for _, r in seg_tab.iterrows()
]
seg_tab.to_csv(rf"{OUT}\分段均值表.csv", index=False, encoding="utf-8-sig")
print("\n=== 分段均值 ===")
print(seg_tab.to_string(index=False))
s1 = roll.loc[roll["seg"] == "2015-01~2019-12", "beta"]
s2 = roll.loc[roll["seg"] == "2020-01~2025-12", "beta"]
print(f"前段均值 {s1.mean():.6f} vs 后段均值 {s2.mean():.6f}；后段-前段 = {s2.mean()-s1.mean():.6f}")

# ---------- 5. 滚动 β 走势图 ----------
fig, ax = plt.subplots(figsize=(11, 5))
x = pd.PeriodIndex(roll["窗口结束月份"], freq="M").to_timestamp()
ax.plot(x, roll["beta"], lw=1.4, color="#1f77b4", label="滚动β（60个月窗口）")
ax.axhline(1.0, color="gray", ls="--", lw=1, label="β=1")
ax.axhline(res.params["Mkt_RF"], color="#d62728", ls=":", lw=1.2,
           label=f"全样本β={res.params['Mkt_RF']:.3f}")
ax.set_title("600519 贵州茅台 滚动窗口 CAPM β（窗口=60 个月，每次前移 1 个月）")
ax.set_xlabel("窗口结束月份")
ax.set_ylabel("β")
ax.legend(loc="best")
fig.tight_layout()
fig.savefig(rf"{OUT}\滚动beta走势图.png", dpi=150)
print("\n输出完成：全样本回归表.csv / 滚动beta序列.csv / 滚动beta走势图.png / 分段均值表.csv")
