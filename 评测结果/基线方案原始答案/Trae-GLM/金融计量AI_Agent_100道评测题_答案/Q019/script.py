# -*- coding: utf-8 -*-
"""
Q019 A股上市公司重大公告事件研究（贵州茅台 2023-10-31 盘后提价公告，事件日 2023-11-01）
估计窗 [-250,-30] 市场模型；事件窗 [-10,+10]；AR/CAR 检验；BHAR(0,+20) 检验
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
Q19 = ROOT + r"\02_题目数据\Q019_A股上市公司重大公告事件研究"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q019"

info = pd.read_csv(Q19 + r"\D07_事件信息表.csv", encoding="utf-8-sig", dtype={"证券代码": str})
d = pd.read_csv(Q19 + r"\D07_事件研究数据.csv", encoding="utf-8-sig", dtype={"股票代码": str})
d["交易日期"] = pd.to_datetime(d["交易日期"])
d = d.sort_values("交易日期").reset_index(drop=True)
print("事件信息: ", info.iloc[0]["证券简称"], info.iloc[0]["公告日期"], "→事件日", info.iloc[0]["事件日t0"],
      "估计窗", info.iloc[0]["估计窗口"], "事件窗", info.iloc[0]["事件窗口"])
t0 = d.loc[d["距事件日交易日数"] == 0, "交易日期"].iloc[0]
print("数据中 t=0 对应日期:", t0.date(), " 观测:", len(d))

est = d[d["是否估计窗口"] == 1].copy()
evw = d[d["是否事件窗口"] == 1].copy()
overlap = int(((d["是否事件窗口"] == 1) & (d["是否估计窗口"] == 1)).sum())
print(f"估计窗 {len(est)} 个观测 [{est['距事件日交易日数'].min():.0f},{est['距事件日交易日数'].max():.0f}]；"
      f"事件窗 {len(evw)} 个观测 [{evw['距事件日交易日数'].min():.0f},{evw['距事件日交易日数'].max():.0f}]；两窗重叠={overlap}")
assert overlap == 0

# ---------- 市场模型（估计窗） ----------
Xest = sm.add_constant(est["市场日收益率"].values)
m_est = sm.OLS(est["个股日收益率"].values, Xest).fit()
alpha, beta = m_est.params
r2 = m_est.rsquared
sigma_ar = np.sqrt(m_est.mse_resid)     # AR 的标准差（残差标准差）
df_est = int(m_est.df_resid)
print(f"\n市场模型(估计窗 n={len(est)}): alpha={alpha:.6f}, beta={beta:.4f}, R2={r2:.4f}, "
      f"AR标准差={sigma_ar:.6f}, alpha的t={m_est.tvalues[0]:.2f}(p={m_est.pvalues[0]:.3f}), "
      f"beta的t={m_est.tvalues[1]:.2f}")

# ---------- AR 与检验 ----------
d["AR"] = d["个股日收益率"] - (alpha + beta * d["市场日收益率"])

def ar_test(tau):
    row = d[d["距事件日交易日数"] == tau]
    ar = row["AR"].iloc[0]
    tstat = ar / sigma_ar
    p = 2 * stats.t.sf(abs(tstat), df_est)
    return ar, tstat, p

def car_test(t1, t2):
    seg = d[(d["距事件日交易日数"] >= t1) & (d["距事件日交易日数"] <= t2)]
    L = t2 - t1 + 1
    assert len(seg) == L, f"窗口[{t1},{t2}]观测不完整"
    car = seg["AR"].sum()
    se = sigma_ar * np.sqrt(L)
    tstat = car / se
    p = 2 * stats.t.sf(abs(tstat), df_est)
    return car, se, tstat, p, L

res_rows = []
a0, t0v, p0 = ar_test(0)
res_rows.append(dict(项目="AR0(事件日 2023-11-01)", 数值=a0, 标准误=sigma_ar, t值=t0v, p值=p0, 窗口长度=1))
for w in [(-1, 1), (-3, 3), (-10, 10), (-10, -1), (0, 10), (0, 20)]:
    car, se, tstat, p, L = car_test(*w)
    res_rows.append(dict(项目=f"CAR[{w[0]},{w[1]}]", 数值=car, 标准误=se, t值=tstat, p值=p, 窗口长度=L))

# ---------- BHAR(0,+20) ----------
seg20 = d[(d["距事件日交易日数"] >= 0) & (d["距事件日交易日数"] <= 20)].copy()
assert len(seg20) == 21
bh_gross = np.prod(1 + seg20["个股日收益率"]) - 1
bh_mkt = np.prod(1 + seg20["市场日收益率"]) - 1
bhar = bh_gross - bh_mkt
M = np.prod(1 + seg20["市场日收益率"])
# 几何异常日收益 g_t=(1+Ri)/(1+Rm)-1，BHAR = M*(Π(1+g)-1)
seg20["g"] = (1 + seg20["个股日收益率"]) / (1 + seg20["市场日收益率"]) - 1
est_g = (1 + est["个股日收益率"]) / (1 + est["市场日收益率"]) - 1
sigma_g = est_g.std(ddof=1)
g_sum = seg20["g"].sum()
# 一阶近似 Var(BHAR) ≈ M^2 * sigma_g^2 * 21
se_bhar = M * sigma_g * np.sqrt(21)
t_bhar = bhar / se_bhar
p_bhar = 2 * stats.t.sf(abs(t_bhar), df_est)
# 对数口径（等价复核）Λ=Σln(1+g)
est_lg = np.log(1 + est["个股日收益率"]) - np.log(1 + est["市场日收益率"])
sigma_lg = est_lg.std(ddof=1)
Lam = np.log(1 + bh_gross) - np.log(1 + bh_mkt)
t_lam = Lam / (sigma_lg * np.sqrt(21))
p_lam = 2 * stats.t.sf(abs(t_lam), df_est)
res_rows.append(dict(项目="BHAR[0,+20](几何,Π(1+Ri)-Π(1+Rm))", 数值=bhar, 标准误=se_bhar, t值=t_bhar,
                     p值=p_bhar, 窗口长度=21))
res_rows.append(dict(项目="BHAR对数口径 Λ=ln(1+Ri累计)-ln(1+Rm累计)", 数值=Lam, 标准误=sigma_lg*np.sqrt(21),
                     t值=t_lam, p值=p_lam, 窗口长度=21))
car0_20, se0_20, t0_20, p0_20, L0_20 = car_test(0, 20)
res_rows.append(dict(项目="CAR[0,+20](算术,作对照)", 数值=car0_20, 标准误=se0_20, t值=t0_20, p值=p0_20, 窗口长度=21))
res_rows.append(dict(项目="BHAR个股买入持有累计收益", 数值=bh_gross, 标准误=np.nan, t值=np.nan, p值=np.nan, 窗口长度=21))
res_rows.append(dict(项目="BHAR市场买入持有累计收益", 数值=bh_mkt, 标准误=np.nan, t值=np.nan, p值=np.nan, 窗口长度=21))
res_tab = pd.DataFrame(res_rows)
res_tab.to_csv(OUT + r"\AR_CAR与BHAR检验表.csv", index=False, encoding="utf-8-sig")
print("\n", res_tab.to_string(index=False))

# ---------- 事件窗逐日 AR/CAR 表 ----------
evw2 = d[(d["距事件日交易日数"] >= -10) & (d["距事件日交易日数"] <= 10)][
    ["交易日期", "距事件日交易日数", "个股日收益率", "市场日收益率", "AR"]].copy()
evw2["AR_t值"] = evw2["AR"] / sigma_ar
evw2["AR_p值"] = 2 * stats.t.sf(abs(evw2["AR_t值"]), df_est)
evw2["CAR_负10至t"] = evw2["AR"].cumsum()
evw2.to_csv(OUT + r"\事件窗逐日AR_CAR表.csv", index=False, encoding="utf-8-sig")
print("\n事件窗逐日:\n", evw2[["距事件日交易日数", "个股日收益率", "AR", "AR_t值", "AR_p值"]].to_string(index=False))

# ---------- 走势图 ----------
ev_ext = d[(d["距事件日交易日数"] >= -10) & (d["距事件日交易日数"] <= 20)].copy()
car_base = ev_ext.loc[ev_ext["距事件日交易日数"] == -10, "AR"].iloc[0]
ev_ext["CAR路径"] = ev_ext["AR"].cumsum() - car_base
# BHAR 路径以 τ=0 为基点（与检验表 BHAR[0,+20] 口径一致），τ<0 记 NaN 不绘制
pos_ext = ev_ext[ev_ext["距事件日交易日数"] >= 0].copy()
bh_path = np.cumprod(1 + pos_ext["个股日收益率"].values) - np.cumprod(1 + pos_ext["市场日收益率"].values)
pos_ext["BHAR路径"] = bh_path
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
ax = axes[0]
ax.bar(ev_ext["距事件日交易日数"], ev_ext["AR"], color=["#d62728" if x == 0 else "#1f77b4" for x in ev_ext["距事件日交易日数"]])
ax.axhline(0, color="gray", lw=0.8)
ax.axvline(0, color="gray", lw=0.8, ls="--")
ax.set_ylabel("AR（日异常收益）")
ax.set_title("Q019 贵州茅台提价公告（2023-10-31 盘后）事件研究：AR 与 CAR/BHAR 走势")
ax = axes[1]
ax.plot(ev_ext["距事件日交易日数"], ev_ext["CAR路径"], marker="o", ms=3, lw=1.5, label="CAR（算术累计，τ=-10 起）")
ax.plot(pos_ext["距事件日交易日数"], pos_ext["BHAR路径"], marker="s", ms=3, lw=1.5, color="#2ca02c",
        label="BHAR（几何累计，τ=0 起）")
ax.axhline(0, color="gray", lw=0.8)
ax.axvline(0, color="gray", lw=0.8, ls="--")
ax.axvline(10, color="gray", lw=0.6, ls=":")
ax.set_xlabel("相对事件日交易日数（t=0 为 2023-11-01）")
ax.set_ylabel("累计异常收益")
ax.legend()
plt.tight_layout()
plt.savefig(OUT + r"\AR_CAR走势图.png", dpi=150)
plt.close(fig)

print("\nQ019 完成。")
