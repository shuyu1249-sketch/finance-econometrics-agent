# -*- coding: utf-8 -*-
"""
Q017 双向固定效应模型的聚类标准误比较
y=月收益率, X=[ln_ME, BM, 动量_12_2, 月均换手率, 月度总波动率]，全非缺失样本
双向固定效应（公司FE+月份FE），比较 (a)普通 (b)按公司聚类 (c)按月份聚类 (d)双向聚类 四种标准误
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q017"

cols = ["月收益率", "ln_ME", "BM", "动量_12_2", "月均换手率", "月度总波动率"]
df = pd.read_csv(ROOT + r"\02_题目数据\Q017_双向固定效应聚类标准误比较\D03_上市公司月度面板_回归样本.csv",
                 encoding="utf-8-sig", dtype={"股票代码": str})
print("原始:", df.shape)
n_before = len(df)
df = df.dropna(subset=cols).copy()
n_after = len(df)
print(f"全非缺失样本: N={n_after} (剔除 {n_before - n_after}), 公司数={df['股票代码'].nunique()}, "
      f"月份数={df['月份'].nunique()}, 区间 {df['月份'].min()}~{df['月份'].max()}")

XVARS = ["ln_ME", "BM", "动量_12_2", "月均换手率", "月度总波动率"]
t_idx = pd.to_datetime(df["月份"] + "-01")
y = df[["月收益率"]].copy()
y.index = pd.MultiIndex.from_arrays([df["股票代码"], t_idx], names=["entity", "time"])
X = df[XVARS].copy()
X.index = y.index

mod = PanelOLS(y, X, entity_effects=True, time_effects=True)
fits = {
    "普通": mod.fit(cov_type="unadjusted"),
    "公司聚类": mod.fit(cov_type="clustered", cluster_entity=True),
    "月份聚类": mod.fit(cov_type="clustered", cluster_time=True),
    "双向聚类": mod.fit(cov_type="clustered", cluster_entity=True, cluster_time=True),
}
for k, r in fits.items():
    print(f"\n[{k}] N={r.nobs}, R2within={r.rsquared_within:.4f}, df_resid={r.df_resid}")
    print(pd.DataFrame({"coef": r.params, "se": r.std_errors, "t": r.tstats, "p": r.pvalues}).to_string())

# ---------- 表格输出 ----------
tab = pd.DataFrame({"变量": XVARS, "系数": fits["普通"].params.values})
for k, r in fits.items():
    tab[f"标准误_{k}"] = r.std_errors.values
    tab[f"t值_{k}"] = r.tstats.values
    tab[f"p值_{k}"] = r.pvalues.values
for k in ["公司聚类", "月份聚类", "双向聚类"]:
    tab[f"倍数_{k}vs普通"] = tab[f"标准误_{k}"] / tab["标准误_普通"]
tab_out = tab[["变量", "系数"] + [f"标准误_{k}" for k in fits]
             + [f"倍数_{k}vs普通" for k in ["公司聚类", "月份聚类", "双向聚类"]]
             + [f"t值_{k}" for k in fits] + [f"p值_{k}" for k in fits]]
tab_out.to_csv(OUT + r"\四种标准误对比表.csv", index=False, encoding="utf-8-sig")

tval_tab = tab[["变量", "系数"] + [f"t值_{k}" for k in fits] + [f"p值_{k}" for k in fits]]
tval_tab.to_csv(OUT + r"\系数与t值表.csv", index=False, encoding="utf-8-sig")

# 四种SE的图形对比
fig, ax = plt.subplots(figsize=(9, 5))
w = 0.2
xs = np.arange(len(XVARS))
for i, k in enumerate(fits):
    ax.bar(xs + (i - 1.5) * w, tab[f"标准误_{k}"], width=w, label=k)
ax.set_xticks(xs)
ax.set_xticklabels(XVARS, fontsize=9)
ax.set_ylabel("标准误")
ax.set_title("Q017 双向固定效应模型：四种标准误比较")
ax.legend()
plt.tight_layout()
plt.savefig(OUT + r"\四种标准误对比图.png", dpi=150)
plt.close(fig)

# ---------- 手工交叉验证（双向去均值 + 聚类协方差公式） ----------
tmp = df[["股票代码", "月份", "月收益率"] + XVARS].copy()
for c in ["月收益率"] + XVARS:
    tmp[c] = tmp[c].astype(float)
for _ in range(300):     # 交替投影收敛到双向去均值
    for c in ["月收益率"] + XVARS:
        tmp[c] = tmp[c] - tmp.groupby("股票代码")[c].transform("mean")
        tmp[c] = tmp[c] - tmp.groupby("月份")[c].transform("mean")
Xd = tmp[XVARS].values
yd = tmp["月收益率"].values
XtX_inv = np.linalg.inv(Xd.T @ Xd)
beta_m = XtX_inv @ (Xd.T @ yd)
e = yd - Xd @ beta_m
N = len(yd); G = df["股票代码"].nunique(); T = df["月份"].nunique()
K = len(XVARS)
print("\n手工双向去均值 beta:", np.round(beta_m, 6))
print("linearmodels beta:  ", np.round(fits['普通'].params.values, 6))

def cluster_vcov(keys):
    """按 keys（聚类维度）计算聚类稳健协方差，CGM 小样本修正 c=(n-1)/(n-K)*G/(G-1)"""
    dfk = pd.DataFrame(keys, columns=["k"]).reset_index(drop=True)
    xc = pd.DataFrame(Xd * e[:, None]).copy()
    xc["k"] = dfk["k"].values
    meat_parts = xc.groupby("k").sum().values          # 每簇 sum x_i e_i
    n_g = xc.groupby("k").size()
    Gc = len(meat_parts)
    meat = meat_parts.T @ meat_parts
    c = (N - 1) / (N - K) * Gc / (Gc - 1)
    return XtX_inv @ (meat * c) @ XtX_inv

keys_firm = df["股票代码"].values
keys_time = df["月份"].values
keys_int = df["股票代码"].astype(str) + "-" + df["月份"].astype(str)
V_f = cluster_vcov(keys_firm)
V_t = cluster_vcov(keys_time)
V_i = cluster_vcov(keys_int)
V_two = V_f + V_t - V_i
se_m = {"公司聚类": np.sqrt(np.diag(V_f)), "月份聚类": np.sqrt(np.diag(V_t)),
        "双向聚类": np.sqrt(np.diag(V_two))}
print("\n手工聚类SE vs linearmodels:")
for k in se_m:
    print(k, "手工:", np.round(se_m[k], 5), "lm:", np.round(fits[k].std_errors.values, 5))

chk = pd.DataFrame({"变量": XVARS, "系数_手工": beta_m, "系数_lm": fits["普通"].params.values,
                    "SE公司_手工": se_m["公司聚类"], "SE公司_lm": fits["公司聚类"].std_errors.values,
                    "SE月份_手工": se_m["月份聚类"], "SE月份_lm": fits["月份聚类"].std_errors.values,
                    "SE双向_手工": se_m["双向聚类"], "SE双向_lm": fits["双向聚类"].std_errors.values})
chk.to_csv(OUT + r"\手工交叉验证.csv", index=False, encoding="utf-8-sig")

# 推断汇总
sig = {}
for k in fits:
    sig[k] = fits[k].pvalues.values < 0.05
inf_tab = pd.DataFrame({"变量": XVARS})
for k in fits:
    inf_tab[f"5%显著_{k}"] = sig[k]
inf_tab["四种SE下均显著"] = inf_tab[[f"5%显著_{k}" for k in fits]].all(axis=1)
inf_tab["显著性发生变化"] = inf_tab[[f"5%显著_{k}" for k in fits]].nunique(axis=1) > 1
inf_tab.to_csv(OUT + r"\显著性汇总.csv", index=False, encoding="utf-8-sig")
print("\n显著性汇总:\n", inf_tab.to_string(index=False))
print("\nQ017 完成。")
