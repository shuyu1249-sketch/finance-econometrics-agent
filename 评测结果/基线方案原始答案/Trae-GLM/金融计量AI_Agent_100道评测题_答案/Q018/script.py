# -*- coding: utf-8 -*-
"""
Q018 等权与逆波动率加权组合比较
6 只 A 股 ETF：华夏上证50、华安上证180、华泰柏瑞沪深300、南方中证500、华泰柏瑞红利、易方达沪深300医药
样本 2015-02~2025-12（131 个月）；等权每月重置 1/6；逆波动率用截至上月末 12 个月收益 std 计算 w=1/σ 归一化
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q018"

ETFS = ["华夏上证50ETF", "华安上证180ETF", "华泰柏瑞沪深300ETF", "南方中证500ETF",
        "华泰柏瑞红利ETF", "易方达沪深300医药卫生ETF"]

d = pd.read_csv(ROOT + r"\01_共享数据\D02_ETF月度收益.csv", encoding="utf-8-sig")
d["月份"] = d["月份"].astype(str)
allm = d.set_index("月份")[ETFS].sort_index()
print("数据总月份数:", len(allm))

START, END = "2015-02", "2025-12"
# 样本：6 只全部有效
full = allm[(allm.index >= START) & (allm.index <= END)].dropna()
print(f"样本: {len(full)} 个月, {full.index.min()} ~ {full.index.max()}, 缺失 {full.isna().sum().sum()}")

# ---------- 权重构造 ----------
sample_months = list(full.index)
w_iv = {}
for t in sample_months:
    # 截至 t-1 月末的过去 12 个月（含 t-1）
    pos = allm.index.get_loc(t)
    win = allm.iloc[pos - 12:pos][ETFS]          # [t-12, t-1]
    assert win.shape[0] == 12 and not win.isna().any().any(), f"窗口数据缺失: {t}"
    sigma = win.std(ddof=1)
    inv = 1.0 / sigma
    w_iv[t] = inv / inv.sum()
W_iv = pd.DataFrame(w_iv).T[ETFS]
W_iv.index.name = "月份"
W_ew = pd.DataFrame(1.0 / 6, index=full.index, columns=ETFS)

# ---------- 组合收益 ----------
r_ew = (W_ew * full).sum(axis=1)
r_iv = (W_iv * full).sum(axis=1)
print("\n等权月均 %.6f, 逆波动率月均 %.6f" % (r_ew.mean(), r_iv.mean()))

def perf(r, name):
    T = len(r)
    cum = np.prod(1 + r) - 1
    geo = (1 + cum) ** (12 / T) - 1
    vol = r.std(ddof=1) * np.sqrt(12)
    sharpe = r.mean() * 12 / vol
    nav = np.cumprod(1 + r)
    mdd = (nav / np.maximum.accumulate(nav) - 1).min()
    return dict(组合=name, 月数=T, 累计收益=cum, 几何年化收益=geo, 年化波动率=vol,
                夏普比率=sharpe, 月均收益=r.mean(), 最大回撤=mdd)

perf_tab = pd.DataFrame([perf(r_ew, "等权组合"), perf(r_iv, "逆波动率组合")])
perf_tab.to_csv(OUT + r"\两种组合绩效表.csv", index=False, encoding="utf-8-sig")
print("\n", perf_tab.to_string(index=False))

# ---------- 逆波动率权重统计 ----------
wstat = pd.DataFrame({
    "平均权重": W_iv.mean(),
    "最小权重": W_iv.min(),
    "最大权重": W_iv.max(),
})
wstat["全样本最小权重"] = W_iv.values.min()
wstat["全样本最大权重"] = W_iv.values.max()
wstat["等权基准"] = 1 / 6
wstat["月均换手贡献"] = (W_iv.diff().abs()).mean()
wstat.to_csv(OUT + r"\逆波动率平均权重表.csv", encoding="utf-8-sig")
print("\n逆波动率权重统计:\n", wstat.to_string())
assert abs(wstat["平均权重"].sum() - 1) < 1e-9

# 换手率：相邻月份权重变化绝对值之和的平均
turn_iv = W_iv.diff().abs().sum(axis=1).iloc[1:].mean()   # 130 个相邻对
turn_ew = W_ew.diff().abs().sum(axis=1).iloc[1:].mean()
print(f"\n逆波动率组合月度换手率(权重变化绝对和均值) = {turn_iv:.6f}")
print(f"等权组合月度换手率 = {turn_ew:.6f}")

# ---------- 累计净值图 ----------
fig, ax = plt.subplots(figsize=(10, 5.5))
nav_ew = np.cumprod(1 + r_ew.values)
nav_iv = np.cumprod(1 + r_iv.values)
x = pd.to_datetime(pd.Index(full.index) + "-01")
ax.plot(x, nav_ew, label="等权组合", lw=1.6)
ax.plot(x, nav_iv, label="逆波动率组合", lw=1.6)
ax.set_xlabel("月份")
ax.set_ylabel("累计净值（2015-02 初值=1）")
ax.set_title("Q018 等权 vs 逆波动率加权 ETF 组合累计净值（月度再平衡，不计交易成本）")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT + r"\累计净值图.png", dpi=150)
plt.close(fig)

# 逆波动率权重路径图（补充）
fig, ax = plt.subplots(figsize=(10, 5))
for c in ETFS:
    ax.plot(x, W_iv[c].values, lw=1.2, label=c)
ax.axhline(1 / 6, color="gray", ls="--", lw=1, label="等权 1/6")
ax.set_xlabel("月份")
ax.set_ylabel("权重")
ax.set_title("逆波动率组合权重路径（每月用过去 12 个月波动率重置）")
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT + r"\逆波动率权重路径图.png", dpi=150)
plt.close(fig)

# ---------- 明细输出 ----------
detail = pd.DataFrame({"月份": full.index, "等权收益": r_ew.values, "逆波动率收益": r_iv.values})
for c in ETFS:
    detail[f"w_{c}"] = W_iv[c].values
detail.to_csv(OUT + r"\组合月度收益与权重明细.csv", index=False, encoding="utf-8-sig")

print("\nQ018 完成。")
