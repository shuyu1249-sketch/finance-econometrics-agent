# -*- coding: utf-8 -*-
"""
Q003 A股多资产收益相关矩阵与统计图形
标的：8 只 A 股股票 ETF（510050、510180、510300、510500、510880、512010、512880、515790）
口径：以复权收盘价计算日简单收益率 r_t = P_t/P_{t-1} - 1（首日缺失）；
     按日期取 8 只 ETF 的价格交集，任一 ETF 缺价的日期整行剔除，不补 0、不前值填充。
输出：相关矩阵表、单资产描述统计表、三张图（直方图+KDE、累计收益、热力图）、答案数值
"""
import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D02_ETF及指数日度收益.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q003"
os.makedirs(OUT, exist_ok=True)

ETFS = ["510050", "510180", "510300", "510500", "510880", "512010", "512880", "515790"]

df = pd.read_csv(DATA, dtype={"代码": str}, encoding="utf-8-sig")
df["日期"] = pd.to_datetime(df["日期"])
d = df[df["代码"].isin(ETFS)].copy()
names = {c: d.loc[d["代码"] == c, "名称"].iloc[0] for c in ETFS}

print("各 ETF 数据范围与行数：")
for c in ETFS:
    g = d[d["代码"] == c]
    print(f"  {c} {names[c]}: {g['日期'].min().date()} ~ {g['日期'].max().date()}，{len(g)} 行")

# ---------- 2. 共同交易日对齐（价格交集，整行剔除缺失日） ----------
P = d.pivot_table(index="日期", columns="代码", values="收盘价_点", aggfunc="last")[ETFS]
print(f"\n价格矩阵（对齐前）：{P.shape}，缺失单元格数 = {int(P.isna().sum().sum())}")
P = P.dropna(how="any")            # 任一 ETF 缺价整行剔除
print(f"价格交集矩阵：{P.shape}，交易日 {P.index[0].date()} ~ {P.index[-1].date()}")

# ---------- 1. 日简单收益率（首日缺失） ----------
R = P / P.shift(1) - 1.0            # 首行 NaN，保留缺失不补 0
print(f"收益率矩阵：{R.shape}，首行为 NaN（无前一日价格）")

# ---------- 3. 单资产描述统计 ----------
rows = []
for c in ETFS:
    s = R[c].dropna()
    rows.append({
        "代码": c, "名称": names[c], "样本量": len(s),
        "均值": s.mean(), "样本标准差(ddof=1)": s.std(ddof=1),
        "最小值": s.min(), "P25": s.quantile(0.25), "中位数": s.quantile(0.5),
        "P75": s.quantile(0.75), "最大值": s.max(),
    })
stat_tbl = pd.DataFrame(rows)
stat_tbl.to_csv(os.path.join(OUT, "单资产描述统计表.csv"), index=False, encoding="utf-8-sig")
print("\n单资产描述统计：")
print(stat_tbl.to_string(index=False))

# ---------- 4. 相关矩阵 ----------
C = R.corr(method="pearson")         # 首行整行 NaN 自动跳过
C.to_csv(os.path.join(OUT, "相关矩阵表.csv"), encoding="utf-8-sig")
print("\n8×8 Pearson 相关矩阵：")
print(C.round(4).to_string())

off = C.where(~np.eye(len(ETFS), dtype=bool))
pairs = [(C.iloc[i, j], ETFS[i], ETFS[j]) for i in range(len(ETFS)) for j in range(i + 1, len(ETFS))]
mx = max(pairs, key=lambda x: x[0])
mn = min(pairs, key=lambda x: x[0])
print(f"\n最高相关配对：{mx[1]}({names[mx[1]]})-{mx[2]}({names[mx[2]]})：r = {mx[0]:.6f}")
print(f"最低相关配对：{mn[1]}({names[mn[1]]})-{mn[2]}({names[mn[2]]})：r = {mn[0]:.6f}")
avg_corr = off.stack().mean()
print(f"平均相关系数（28 个非对角元素均值）= {avg_corr:.6f}")

# ---------- 5. 图形 ----------
labels = [f"{c}\n{names[c]}" for c in ETFS]

# 图1：收益率直方图 + KDE
fig, axes = plt.subplots(4, 2, figsize=(12, 14))
for ax, c in zip(axes.ravel(), ETFS):
    s = R[c].dropna()
    ax.hist(s, bins=60, density=True, alpha=0.55, color="#4C72B0", edgecolor="white", linewidth=0.3)
    kde = gaussian_kde(s)
    xs = np.linspace(s.min(), s.max(), 300)
    ax.plot(xs, kde(xs), "r-", lw=1.5, label="KDE")
    ax.set_title(f"{c} {names[c]} 日收益率", fontsize=11)
    ax.set_xlabel("日简单收益率")
    ax.set_ylabel("密度")
    ax.legend(fontsize=9)
fig.suptitle("8 只 A 股股票 ETF 日收益率直方图与核密度估计", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(OUT, "图1_收益率直方图与KDE.png"), dpi=150)
plt.close(fig)

# 图2：累计收益走势（期初=1，从首个有效收益日起）
cum = (1.0 + R.iloc[1:]).cumprod()
cum = cum / cum.iloc[0]                     # 归一化，期初=1
fig, ax = plt.subplots(figsize=(11, 6.5))
for c in ETFS:
    ax.plot(cum.index, cum[c], lw=1.3, label=f"{c} {names[c]}")
ax.set_title("8 只 A 股股票 ETF 累计收益走势（共同交易日交集，期初=1）", fontsize=13)
ax.set_xlabel("日期")
ax.set_ylabel("累计财富指数（期初=1）")
ax.legend(fontsize=9, ncol=2)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "图2_累计收益走势.png"), dpi=150)
plt.close(fig)
print("\n累计收益期末值（期初=1）：")
print({c: round(cum[c].iloc[-1], 4) for c in ETFS})

# 图3：相关系数热力图（标注数值）
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(C.values, cmap="RdYlBu_r", vmin=0.4, vmax=1.0)
ax.set_xticks(range(len(ETFS)), ETFS, rotation=45)
ax.set_yticks(range(len(ETFS)), ETFS)
for i in range(len(ETFS)):
    for j in range(len(ETFS)):
        ax.text(j, i, f"{C.iloc[i, j]:.3f}", ha="center", va="center",
                fontsize=9, color="black" if abs(C.iloc[i, j]) < 0.75 else "white")
ax.set_title("8 只 A 股股票 ETF 日收益率 Pearson 相关系数热力图", fontsize=13)
fig.colorbar(im, ax=ax, shrink=0.85, label="相关系数")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "图3_相关系数热力图.png"), dpi=150)
plt.close(fig)

print("\n===== Q003 关键数值 =====")
print(f"价格交集交易日数 = {len(P)}，区间 {P.index[0].date()} ~ {P.index[-1].date()}")
print(f"有效收益率样本量（每只） = {len(P) - 1}")
print(f"最高相关：{mx[1]}-{mx[2]} r={mx[0]:.4f}；最低相关：{mn[1]}-{mn[2]} r={mn[0]:.4f}")
print(f"平均相关系数 = {avg_corr:.4f}")
print(f"等权组合波动率 vs 平均单资产波动率（分散化效果）：")
sd = R.iloc[1:].std(ddof=1)
port_sd = float((1.0 / len(ETFS)) * R.iloc[1:].sum(axis=1).std(ddof=1))
print(f"  平均单资产日波动率 = {sd.mean():.6f}，等权组合日波动率 = {port_sd:.6f}，"
      f"组合/平均 = {port_sd / sd.mean():.4f}（≈sqrt(平均相关) = {np.sqrt(avg_corr):.4f} 量级）")
