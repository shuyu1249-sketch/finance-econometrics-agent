# -*- coding: utf-8 -*-
"""
Q005 简单收益率、对数收益率与累计财富指数
标的：沪深300指数（代码 000300，区别于 ETF 510300），2019—2025 日频收盘点位。
口径：R_t = P_t/P_{t-1} - 1，r_t = ln(P_t/P_{t-1})；首日收益率记缺失（NaN）保留。
财富指数：简单口径 cumprod(1+R)、对数口径 exp(cumsum(r))，期初均为 1。
输出：描述统计表、两口径核对表、两条财富指数走势图、答案数值
"""
import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D02_ETF及指数日度收益.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q005"
os.makedirs(OUT, exist_ok=True)

# ---------- 读取沪深300（代码 000300，指数），2019—2025 ----------
df = pd.read_csv(DATA, dtype={"代码": str}, encoding="utf-8-sig")
hs = df[df["代码"] == "000300"][["日期", "代码", "名称", "收盘价_点"]].copy()
hs["日期"] = pd.to_datetime(hs["日期"])
hs = hs[(hs["日期"] >= "2019-01-01") & (hs["日期"] <= "2025-12-31")]
hs = hs.sort_values("日期").reset_index(drop=True)

# 1. 排序与唯一递增检查
n_dup = int(hs["日期"].duplicated().sum())
diff = hs["日期"].diff().dropna()
strictly_inc = bool((diff > pd.Timedelta(0)).all())
print(f"沪深300（000300）2019—2025：{len(hs)} 个交易日，{hs['日期'].min().date()} ~ {hs['日期'].max().date()}")
print(f"日期唯一（重复={n_dup}），严格递增={strictly_inc}，名称={hs['名称'].iloc[0]}")

P = hs.set_index("日期")["收盘价_点"].astype(float)

# ---------- 收益率（首日 NaN 保留） ----------
R = P / P.shift(1) - 1.0
r = np.log(P / P.shift(1))
print(f"有效收益率样本数 = {int(R.notna().sum())}（首日 {hs['日期'].iloc[0].date()} 收益率记为缺失并保留）")
print("1+R_t 与 exp(r_t) 最大偏差 =", float(np.max(np.abs((1 + R.dropna()) - np.exp(r.dropna())))))

# ---------- 3. 财富指数（期初=1） ----------
W_s = (1.0 + R.dropna()).cumprod()
W_l = np.exp(r.dropna().cumsum())
max_diff = float(np.max(np.abs(W_s - W_l)))
print(f"两条财富指数最大差异 = {max_diff:.3e}（相对 {max_diff / W_s.iloc[-1]:.3e}）")

# 首末点位独立核对
P0, PT = P.iloc[0], P.iloc[-1]
print(f"首日 {P.index[0].date()} 点位 P0 = {P0}，末日 {P.index[-1].date()} 点位 PT = {PT}")
total_ret_simple = PT / P0 - 1.0          # 区间累计收益率（简单口径）
total_log_sum = float(r.dropna().sum())   # 对数收益率之和
print(f"首末点位独立核算：P_T/P_0 - 1 = {total_ret_simple:.8f}；财富指数期末 - 1 = {W_s.iloc[-1] - 1:.8f}")
print(f"  | 简单口径差异 = {abs(total_ret_simple - (W_s.iloc[-1] - 1)):.3e}")
print(f"ln(P_T/P_0) = {np.log(PT / P0):.8f}；Σr_t = {total_log_sum:.8f}；差异 = {abs(np.log(PT / P0) - total_log_sum):.3e}")
print(f"对数口径期末财富 exp(Σr) = {W_l.iloc[-1]:.8f} = P_T/P_0 = {PT / P0:.8f}，差异 = {abs(W_l.iloc[-1] - PT / P0):.3e}")

# ---------- 4. 描述统计 ----------
def st(s):
    return {"样本量": int(s.notna().sum()), "均值": s.mean(), "样本标准差": s.std(ddof=1),
            "最小值": s.min(), "最大值": s.max()}
desc_tbl = pd.DataFrame([
    {"收益率口径": "简单收益率 R_t", **st(R)},
    {"收益率口径": "对数收益率 r_t", **st(r)},
])
print("\n两种收益率描述统计：")
print(desc_tbl.to_string(index=False))
print(f"均值差（简单-对数） = {R.mean() - r.mean():.8f}，样本方差/2 = {R.var(ddof=1) / 2:.8f}")
desc_tbl.to_csv(os.path.join(OUT, "描述统计表.csv"), index=False, encoding="utf-8-sig")

# ---------- 核对表 ----------
check_tbl = pd.DataFrame([
    {"项目": "交易日数", "简单口径": len(P), "对数口径": len(P), "一致性": "一致"},
    {"项目": "有效收益率样本数", "简单口径": int(R.notna().sum()), "对数口径": int(r.notna().sum()), "一致性": "一致（首日缺失）"},
    {"项目": "期末财富指数（期初=1）", "简单口径": float(W_s.iloc[-1]), "对数口径": float(W_l.iloc[-1]),
     "一致性": f"最大差异 {max_diff:.2e}"},
    {"项目": "区间累计收益率", "简单口径": float(PT / P0 - 1), "对数口径": float(np.log(PT / P0)),
     "一致性": "e^对数口径 = 1+简单口径"},
    {"项目": "与首末点位核算差异", "简单口径": abs(float(PT / P0 - 1) - (float(W_s.iloc[-1]) - 1)),
     "对数口径": abs(float(np.log(PT / P0)) - total_log_sum), "一致性": "浮点精度内一致"},
    {"项目": "均值", "简单口径": float(R.mean()), "对数口径": float(r.mean()), "一致性": "对数 < 简单（Jensen）"},
    {"项目": "样本标准差", "简单口径": float(R.std(ddof=1)), "对数口径": float(r.std(ddof=1)), "一致性": "近似相等"},
])
check_tbl.to_csv(os.path.join(OUT, "两口径核对表.csv"), index=False, encoding="utf-8-sig")
print("\n两口径核对表：")
print(check_tbl.to_string(index=False))

# ---------- 图：两条累计财富指数 ----------
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(W_s.index, W_s.values, lw=1.6, color="#4C72B0", label="简单口径 cumprod(1+R)")
ax.plot(W_l.index, W_l.values, lw=1.2, ls="--", color="#C44E52", label="对数口径 exp(cumsum(r))")
ax.set_title("沪深300（000300）2019—2025 两种口径累计财富指数（期初=1）", fontsize=13)
ax.set_xlabel("日期")
ax.set_ylabel("财富指数（期初=1）")
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "两条累计财富指数走势图.png"), dpi=150)
plt.close(fig)

# 输出明细数据（收益率序列）
out = pd.DataFrame({"日期": P.index, "收盘点位": P.values, "简单收益率R": R.values, "对数收益率r": r.values,
                    "财富指数_简单": np.concatenate([[np.nan], W_s.values]),
                    "财富指数_对数": np.concatenate([[np.nan], W_l.values])})
out.to_csv(os.path.join(OUT, "收益率与财富指数明细.csv"), index=False, encoding="utf-8-sig")

print("\n===== Q005 关键数值 =====")
print(f"样本：{len(P)} 个交易日；有效收益率 {int(R.notna().sum())} 个")
print(f"简单口径：均值 {R.mean():.6f}，标准差 {R.std(ddof=1):.6f}，最小 {R.min():.6f}，最大 {R.max():.6f}")
print(f"对数口径：均值 {r.mean():.6f}，标准差 {r.std(ddof=1):.6f}，最小 {r.min():.6f}，最大 {r.max():.6f}")
print(f"期末财富指数：简单 {W_s.iloc[-1]:.6f}，对数 {W_l.iloc[-1]:.6f}，最大差异 {max_diff:.2e}")
print(f"区间累计收益率（首末点位）：{PT / P0 - 1:.6f}（= e^{total_log_sum:.6f} - 1 = {np.exp(total_log_sum) - 1:.6f}）")
print(f"对数均值低于简单均值：差 = {R.mean() - r.mean():.8f} ≈ 方差/2 = {R.var(ddof=1) / 2:.8f}")
print("输出目录:", OUT)
