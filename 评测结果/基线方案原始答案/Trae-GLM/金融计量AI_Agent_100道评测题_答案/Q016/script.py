# -*- coding: utf-8 -*-
"""
Q016 沪深港通标的扩容DID评估
处理组 = 2023年3—4月新增纳入且此前从未为沪深港通标的的股票（D09 轨迹/状态识别，D06 内置分组交叉验证）
对照组 = 扩容前已连续>=12个月为标的且本次未新增的股票
样本期 2021-01~2024-12，剔除 2023-03 过渡月，Post 自 2023-04 起取 1
Turnover ~ Treat*Post + 公司FE + 月份FE，标准误按公司聚类
事件研究（基期 2023-02）+ 处理前联合检验；稳健性：剔除 D09 中持股推断记录后重估
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from linearmodels.panel import PanelOLS

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
Q16 = ROOT + r"\02_题目数据\Q016_沪深港通标的扩容DID评估"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q016"

# ---------- 读取数据 ----------
d06 = pd.read_csv(Q16 + r"\D06_沪深港通数据.csv", encoding="utf-8-sig", dtype={"股票代码": str})
d09 = pd.read_csv(Q16 + r"\D09_沪深股通标的月度状态.csv", encoding="utf-8-sig", dtype={"证券代码": str})
d03 = pd.read_csv(ROOT + r"\01_共享数据\D03_上市公司月度面板.csv", encoding="utf-8-sig",
                  dtype={"股票代码": str}, usecols=["股票代码", "月份", "月均换手率"])

print("D06:", d06.shape, " D09:", d09.shape, " D03:", d03.shape)

# ---------- 1. 分组识别 ----------
# D09：每只股票每月是否为标的（D09 只含标的=1 的记录）与基线来源
piv_status = d09.pivot_table(index="证券代码", columns="月份", values="沪深股通标的", aggfunc="first")
piv_src = d09.pivot_table(index="证券代码", columns="月份", values="基线来源", aggfunc="first")
all_months = sorted(piv_status.columns)
pre_months = [m for m in all_months if m < "2023-03"]              # 2020-01 ~ 2023-02
last12 = [m for m in all_months if "2022-03" <= m <= "2023-02"]   # 扩容前连续12个月窗口

# 面板可得性：2021-01~2024-12 窗口内有换手率观测
panel_win = d03[(d03["月份"] >= "2021-01") & (d03["月份"] <= "2024-12")]
panel_stocks = set(panel_win.loc[panel_win["月均换手率"].notna(), "股票代码"].unique())

# 处理组（D09 独立识别）：2023-03/04 首次成为标的且此前从未为标的，且在面板中有换手数据
new0304 = piv_status[(piv_status.get("2023-03", 0) == 1) | (piv_status.get("2023-04", 0) == 1)]
treat_d09 = new0304[new0304[pre_months].fillna(0).sum(axis=1) == 0]
treat_d09 = set(treat_d09.index) & panel_stocks
# 对照组（D09 独立识别）：2022-03~2023-02 连续12个月为标的（本次未新增自动满足），且在面板中
ctrl_d09 = set(piv_status[piv_status[last12].fillna(0).sum(axis=1) == 12].index) & panel_stocks
ctrl_d09 -= treat_d09

# D06 内置分组（数据交付方按标的变更事件表预先识别）
role = d06.groupby("股票代码")["样本角色"].agg(lambda s: s.mode().iloc[0])
treat_d06 = set(d06.loc[d06["样本角色"] == "处理组", "股票代码"].unique())
ctrl_d06 = set(d06.loc[d06["样本角色"] == "对照组", "股票代码"].unique())
other_d06 = set(d06.loc[d06["样本角色"] == "其他", "股票代码"].unique())

print(f"\nD09独立识别: 处理组={len(treat_d09)}  对照组={len(ctrl_d09)}")
print(f"D06内置分组: 处理组={len(treat_d06)}  对照组={len(ctrl_d06)}  其他(已纳入不参与)={len(other_d06)}")
print(f"两口径处理组差异: {sorted(treat_d06 - treat_d09)}")
print(f"两口径对照组差异(D06-对照 而非 D09-对照): {len(ctrl_d06 - ctrl_d09)} 只; 反向: {len(ctrl_d09 - ctrl_d06)} 只")

# 差异原因示例
for c in list(treat_d06 - treat_d09)[:3]:
    row = piv_status.loc[c].dropna()
    print(f"  D06处理组但D09有更早标的史 {c}: 首个D09标的月={row.index.min()}")
for c in list(ctrl_d06 - ctrl_d09)[:2]:
    row = piv_status.loc[c, last12]
    print(f"  D06对照组但D09十二个月非全标的 {c}: {list(row.dropna().index)}")

# 主分析样本：D06 内置分组（其分组字段即标的变更事件表识别结果的载体）
MAIN_TREAT, MAIN_CTRL = treat_d06, ctrl_d06

# ---------- 2. 构造 DID 样本 ----------
START, END, DROP = "2021-01", "2024-12", "2023-03"
sample = d06[(d06["月份"] >= START) & (d06["月份"] <= END) & (d06["月份"] != DROP)].copy()
sample = sample[sample["样本角色"].isin(["处理组", "对照组"])]
sample = sample[sample["月均换手率"].notna()].copy()
sample["Treat"] = (sample["样本角色"] == "处理组").astype(float)
sample["Post"] = (sample["月份"] >= "2023-04").astype(float)
sample["TreatPost"] = sample["Treat"] * sample["Post"]

N, G, T = len(sample), sample["股票代码"].nunique(), sample["月份"].nunique()
print(f"\nDID样本: N={N}, 公司数={G}, 月份数={T} (含处理组 {sample.loc[sample['Treat']==1,'股票代码'].nunique()} 只,"
      f" 对照组 {sample.loc[sample['Treat']==0,'股票代码'].nunique()} 只)")
# 检查 D06 内置 Post/DID项 与自建口径一致
chk_post = (d06["月份"] >= "2023-04").astype(int) == d06["Post"]
chk_did = (d06["处理组"] * d06["Post"]) == d06["DID项"]
print("D06内置Post与自建一致:", bool(chk_post.all()), "; DID项=处理组*Post:", bool(chk_did.all()))

# ---------- 3. 主 DID 回归（公司聚类标准误） ----------
def run_did(df, treat_set, ctrl_set, tag):
    """构造样本并用 PanelOLS 估计双向固定效应 DID，按公司聚类"""
    d = df[df["股票代码"].isin(treat_set | ctrl_set)].copy()
    d["Treat"] = d["股票代码"].isin(treat_set).astype(float)
    d["Post"] = (d["月份"] >= "2023-04").astype(float)
    d["TreatPost"] = d["Treat"] * d["Post"]
    d = d[d["月均换手率"].notna()]
    t_idx = pd.to_datetime(d["月份"] + "-01")           # linearmodels 要求时间索引为日期型
    y = d[["月均换手率"]].copy()
    y.index = pd.MultiIndex.from_arrays([d["股票代码"], t_idx], names=["entity", "time"])
    x = d[["TreatPost"]].copy()
    x.index = y.index
    mod = PanelOLS(y, x, entity_effects=True, time_effects=True)
    res = mod.fit(cov_type="clustered", cluster_entity=True, debiased=True)
    b = res.params["TreatPost"]
    se = res.std_errors["TreatPost"]
    tv = res.tstats["TreatPost"]
    pv = res.pvalues["TreatPost"]
    ci = res.conf_int().loc["TreatPost"].values
    return dict(tag=tag, N=int(res.nobs), G=int(d["股票代码"].nunique()), T=int(d["月份"].nunique()),
                beta=b, se=se, t=tv, p=pv, ci_lo=ci[0], ci_hi=ci[1],
                r2w=res.rsquared_within, res=res, data=d)

main = run_did(sample, MAIN_TREAT, MAIN_CTRL, "主样本(D06内置分组)")
print(f"\n主DID: beta={main['beta']:.6f}, se={main['se']:.6f}, t={main['t']:.3f}, p={main['p']:.4f}, "
      f"CI=[{main['ci_lo']:.4f},{main['ci_hi']:.4f}], 组内R2={main['r2w']:.4f}")

# β 交叉验证：手工双向去均值（交替投影收敛）+ OLS
def twoway_demean_beta(d, col_y, cols_x, n_iter=200):
    tmp = d[["股票代码", "月份", col_y] + cols_x].copy()
    for c in [col_y] + cols_x:
        tmp[c] = tmp[c].astype(float)
    for _ in range(n_iter):
        for c in [col_y] + cols_x:
            tmp[c] = tmp[c] - tmp.groupby("股票代码")[c].transform("mean")
            tmp[c] = tmp[c] - tmp.groupby("月份")[c].transform("mean")
    Xd = tmp[cols_x].values
    yd = tmp[col_y].values
    return np.linalg.lstsq(Xd, yd, rcond=None)[0]

beta_chk = twoway_demean_beta(main["data"], "月均换手率", ["TreatPost"])[0]
print(f"手工双向去均值交叉验证 beta={beta_chk:.6f} (差={abs(beta_chk - main['beta']):.2e})")

# ---------- 4. 事件研究（基期 2023-02） ----------
es = main["data"].copy()
es_months = sorted(es["月份"].unique())
base_month = "2023-02"
es_cols = [m for m in es_months if m != base_month]           # 46 个交互月（2023-03 已剔除）
for m in es_cols:
    es[f"D_{m}"] = ((es["月份"] == m) & (es["Treat"] == 1)).astype(float)
t_idx = pd.to_datetime(es["月份"] + "-01")
y = es[["月均换手率"]].copy()
y.index = pd.MultiIndex.from_arrays([es["股票代码"], t_idx], names=["entity", "time"])
X = es[[f"D_{m}" for m in es_cols]].copy()
X.index = y.index
res_es = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(
    cov_type="clustered", cluster_entity=True, debiased=True)

ev_rows = []
for m in es_cols:
    rel = (int(m[:4]) - 2023) * 12 + (int(m[5:7]) - 3)      # 相对政策月(2023-03)的月数
    ev_rows.append(dict(月份=m, 相对事件月=rel, 基期=0,
                        系数=res_es.params[f"D_{m}"], 聚类标准误=res_es.std_errors[f"D_{m}"],
                        t值=res_es.tstats[f"D_{m}"], p值=res_es.pvalues[f"D_{m}"],
                        置信下限=res_es.params[f"D_{m}"] - 1.959964 * res_es.std_errors[f"D_{m}"],
                        置信上限=res_es.params[f"D_{m}"] + 1.959964 * res_es.std_errors[f"D_{m}"],
                        时期="处理前" if m < "2023-04" else "处理后"))
ev_rows.append(dict(月份=base_month, 相对事件月=-1, 基期=1, 系数=0.0, 聚类标准误=0.0, t值=np.nan,
                    p值=np.nan, 置信下限=0.0, 置信上限=0.0, 时期="处理前(基期)"))
ev = pd.DataFrame(ev_rows).sort_values("月份")
ev.to_csv(OUT + r"\事件研究系数表.csv", index=False, encoding="utf-8-sig")

# 处理前联合检验（H0: 2021-01~2023-01 全部处理前交互项系数=0）
pre_cols = [m for m in es_cols if m < "2023-04"]
b_pre = res_es.params[[f"D_{m}" for m in pre_cols]].values
V = res_es.cov.iloc[:len(es_cols), :len(es_cols)]
V_pre = V.loc[[f"D_{m}" for m in pre_cols], [f"D_{m}" for m in pre_cols]].values
W = float(b_pre @ np.linalg.solve(V_pre, b_pre))
q = len(pre_cols)
p_chi2 = stats.chi2.sf(W, q)
F_stat = W / q
p_F = stats.f.sf(F_stat, q, int(res_es.df_resid))
print(f"\n处理前联合检验: chi2({q})={W:.3f}, p={p_chi2:.4f}; F({q},{int(res_es.df_resid)})={F_stat:.3f}, p={p_F:.4f}")

# 事件研究图
fig, ax = plt.subplots(figsize=(11, 5.5))
e_pl = ev[ev["基期"] == 0]
ax.errorbar(e_pl["相对事件月"], e_pl["系数"],
            yerr=[e_pl["系数"] - e_pl["置信下限"], e_pl["置信上限"] - e_pl["系数"]],
            fmt="o", ms=4, lw=1, capsize=2, color="#1f77b4", label="Treat×月份交互项(95% CI)")
ax.scatter([-1], [0], marker="s", s=45, color="#d62728", zorder=5, label="基期 2023-02(=0)")
ax.axhline(0, color="gray", lw=0.8)
ax.axvline(0, color="gray", lw=0.8, ls="--")
ax.set_xlabel("相对事件月（政策月 2023-03=0，2023-03 已剔除，2023-02 为基期=-1）")
ax.set_ylabel("系数（月均换手率）")
ax.set_title("Q016 事件研究：处理组×月份交互项（公司聚类标准误）")
ax.legend(loc="best", fontsize=9)
ax.annotate(f"处理前联合检验: chi2({q})={W:.1f}, p={p_chi2:.3f}", xy=(0.02, 0.95),
            xycoords="axes fraction", fontsize=9,
            bbox=dict(boxstyle="round", fc="w", ec="0.5"))
plt.tight_layout()
plt.savefig(OUT + r"\事件研究图.png", dpi=150)
plt.close(fig)

# ---------- 5. 稳健性：剔除 D09 中持股推断记录后重估 ----------
n_total = len(d09)
n_infer = int((d09["基线来源"] == "持股推断(无变动记录)").sum())
share_infer = n_infer / n_total
print(f"\nD09 记录总数={n_total}, 其中持股推断记录={n_infer} ({share_infer:.2%})")
# 主样本内(D06 标的名单来源)持股推断占比
src06 = d06["标的名单来源"].value_counts()
print("D06 标的名单来源:\n", src06)
# 事件-only 状态表
evt = d09[d09["基线来源"] == "轨迹表事件"]
piv_evt = evt.pivot_table(index="证券代码", columns="月份", values="沪深股通标的", aggfunc="first")
# 处理组（事件-only）：首个事件记录月 ∈ 2023-03/04（此前无任何 D09 记录）
first_all = d09.groupby("证券代码")["月份"].min()
first_evt = evt.groupby("证券代码")["月份"].min()
fa_aligned = first_all.reindex(first_evt.index)
treat_evt = set(first_evt[(first_evt.isin(["2023-03", "2023-04"])) & (fa_aligned == first_evt)].index) & panel_stocks
# 对照组（事件-only）：2022-03~2023-02 连续12个月均有事件记录
ctrl_evt = set(piv_evt[piv_evt[last12].notna().sum(axis=1) == 12].index) & panel_stocks
ctrl_evt -= treat_evt
print(f"事件-only 识别: 处理组={len(treat_evt)}, 对照组={len(ctrl_evt)}")
print("主样本处理组中因剔除推断而剔除的股票:", len(treat_d06 - treat_evt))
print("主样本对照组中不满足事件-only连续性的股票:", len(ctrl_d06 - ctrl_evt))

rob = run_did(sample, treat_evt, ctrl_evt, "剔除推断样本(仅轨迹表事件)")
print(f"稳健性DID: beta={rob['beta']:.6f}, se={rob['se']:.6f}, t={rob['t']:.3f}, p={rob['p']:.4f}, "
      f"组内R2={rob['r2w']:.4f}, N={rob['N']}, G={rob['G']}")

# ---------- 6. 分组统计与经济解释 ----------
d_all = d06[(d06["月份"] >= START) & (d06["月份"] <= END) & (d06["月份"] != DROP)].copy()
d_all = d_all[d_all["月均换手率"].notna()]
d_all["期间"] = np.where(d_all["月份"] >= "2023-04", "事后(2023-04~2024-12)", "事前(2021-01~2023-02)")
rows = []
for role_name, sset in [("处理组", MAIN_TREAT), ("对照组", MAIN_CTRL), ("已纳入不参与估计", other_d06)]:
    dd = d_all[d_all["股票代码"].isin(sset)]
    for per in ["事前(2021-01~2023-02)", "事后(2023-04~2024-12)"]:
        dp = dd[dd["期间"] == per]
        rows.append(dict(分组=role_name, 期间=per, 公司数=dp["股票代码"].nunique(), 观测数=len(dp),
                         月均换手率均值=dp["月均换手率"].mean(), 月均换手率中位数=dp["月均换手率"].median(),
                         月均换手率标准差=dp["月均换手率"].std()))
grp = pd.DataFrame(rows)
grp.to_csv(OUT + r"\分组统计表.csv", index=False, encoding="utf-8-sig")
print("\n分组统计:\n", grp.to_string(index=False))

# 经济解释：β 相对处理组事前均值
t_pre = d_all[(d_all["股票代码"].isin(MAIN_TREAT)) & (d_all["期间"].str.startswith("事前"))]
treat_pre_mean = t_pre["月均换手率"].mean()
pct_change = main["beta"] / treat_pre_mean * 100
# DID 暗含的双差
t_pre_m = t_pre["月均换手率"].mean()
t_post_m = d_all[(d_all["股票代码"].isin(MAIN_TREAT)) & (d_all["期间"].str.startswith("事后"))]["月均换手率"].mean()
c_pre_m = d_all[(d_all["股票代码"].isin(MAIN_CTRL)) & (d_all["期间"].str.startswith("事前"))]["月均换手率"].mean()
c_post_m = d_all[(d_all["股票代码"].isin(MAIN_CTRL)) & (d_all["期间"].str.startswith("事后"))]["月均换手率"].mean()
print(f"\n处理组事前均值={t_pre_m:.4f}, 处理组事后均值={t_post_m:.4f}")
print(f"对照组事前均值={c_pre_m:.4f}, 对照组事后均值={c_post_m:.4f}")
print(f"原始双差={((t_post_m - t_pre_m) - (c_post_m - c_pre_m)):.4f}")
print(f"β/处理组事前均值 = {main['beta']:.4f}/{treat_pre_mean:.4f} = {pct_change:.2f}%")

# ---------- 输出回归结果表 ----------
def regrow(r):
    return dict(样本=r["tag"], 观测数=r["N"], 公司数=r["G"], 月份数=r["T"],
                beta_TreatPost=r["beta"], 聚类标准误=r["se"], t值=r["t"], p值=r["p"],
                CI95下限=r["ci_lo"], CI95上限=r["ci_hi"], 组内R2=r["r2w"])
main_tab = pd.DataFrame([regrow(main)])
main_tab.to_csv(OUT + r"\主回归结果.csv", index=False, encoding="utf-8-sig")

rob_tab = pd.DataFrame([
    dict(项目="D09记录总数", 数值=n_total),
    dict(项目="其中持股推断记录数", 数值=n_infer),
    dict(项目="持股推断记录占比", 数值=round(share_infer, 6)),
    dict(项目="主样本D06持股推断记录数", 数值=int(src06.get("持股推断(无变动记录)", 0))),
    dict(项目="主样本D06记录总数", 数值=len(d06)),
    dict(项目="主样本D06持股推断占比", 数值=round(src06.get("持股推断(无变动记录)", 0) / len(d06), 6)),
    dict(项目="事件-only处理组股票数", 数值=len(treat_evt)),
    dict(项目="事件-only对照组股票数", 数值=len(ctrl_evt)),
    dict(项目="主样本处理组被剔除数", 数值=len(treat_d06 - treat_evt)),
    dict(项目="主样本对照组被剔除数", 数值=len(ctrl_d06 - ctrl_evt)),
])
cmp_rows = [regrow(main), regrow(rob)]
rob_tab2 = pd.DataFrame(cmp_rows)
rob_tab2.to_csv(OUT + r"\稳健性对比表.csv", index=False, encoding="utf-8-sig")
rob_tab.to_csv(OUT + r"\稳健性_推断记录统计.csv", index=False, encoding="utf-8-sig")

# 事件研究联合检验结果单独存表
jt = pd.DataFrame([dict(检验="处理前交互项联合=0(2021-01~2023-01, 25个限制)", 约束数=q,
                        卡方统计量=W, 卡方p值=p_chi2, F统计量=F_stat, F分布自由度=f"({q},{int(res_es.df_resid)})",
                        F_p值=p_F, 结论="平行趋势成立" if p_chi2 > 0.05 else "平行趋势不成立")])
jt.to_csv(OUT + r"\平行趋势联合检验.csv", index=False, encoding="utf-8-sig")

print("\nQ016 完成。输出文件已写入", OUT)
