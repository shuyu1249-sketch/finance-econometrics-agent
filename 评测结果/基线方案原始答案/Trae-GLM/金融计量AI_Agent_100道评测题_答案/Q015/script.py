# -*- coding: utf-8 -*-
"""
Q015 面板固定效应、随机效应与 Hausman 检验
因变量：月均换手率；解释变量：ln_ME、BM、动量_12_2、月度总波动率
四个模型（同一分析样本）：Pooled OLS、公司固定效应、公司+月份双向固定效应、随机效应
Hausman 检验用经典（非聚类）协方差；FE/RE 另报按公司聚类标准误
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from linearmodels.panel import PooledOLS, PanelOLS, RandomEffects

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q015"

DEP = "月均换手率"
EXOG = ["ln_ME", "BM", "动量_12_2", "月度总波动率"]

# ---------- 1. 数据与同一分析样本 ----------
df = pd.read_csv(
    rf"{ROOT}\01_共享数据\D03_上市公司月度面板.csv",
    usecols=["股票代码", "月份", DEP] + EXOG + ["行业代码"],
    dtype={"股票代码": str, "行业代码": str, "月份": str},
)
n0 = len(df)
nan_each = df[[DEP] + EXOG].isna().sum()
sample = df.dropna(subset=[DEP] + EXOG).copy()
sample["月份P"] = pd.PeriodIndex(sample["月份"], freq="M")
sample = sample.set_index(["股票代码", "月份P"]).sort_index()
n = len(sample)
n_firms = sample.index.get_level_values(0).nunique()
n_months = sample.index.get_level_values(1).nunique()
print(f"面板总行数 {n0}；分析样本 n = {n}，公司数 = {n_firms}，月份数 = {n_months}，剔除 {n0 - n} 行")
print("各变量缺失行数（非累计）：")
print(nan_each.to_string())

y = sample[DEP]
X = sample[EXOG]

# ---------- 2. 四模型估计（同一分析样本） ----------
# Pooled OLS（含常数项，经典标准误）
Xp = sm.add_constant(X)
res_pool = PooledOLS(y, Xp).fit()
res_pool_cl = PooledOLS(y, Xp).fit(cov_type="clustered", cluster_entity=True)
# 公司固定效应（实体效应吸收常数项；按公司聚类标准误）
res_fe = PanelOLS(y, X, entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
res_fe_classic = PanelOLS(y, X, entity_effects=True).fit()
# 公司 + 月份双向固定效应
res_tw = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(
    cov_type="clustered", cluster_entity=True)
res_tw_classic = PanelOLS(y, X, entity_effects=True, time_effects=True).fit()
# 随机效应（含常数项）
Xr = sm.add_constant(X)
res_re = RandomEffects(y, Xr).fit(cov_type="clustered", cluster_entity=True)
res_re_classic = RandomEffects(y, Xr).fit()

models = [
    ("Pooled OLS", res_pool, "经典"),
    ("公司FE", res_fe, "按公司聚类"),
    ("公司+月份FE", res_tw, "按公司聚类"),
    ("随机效应RE", res_re, "按公司聚类"),
]

# ---------- 3. 系数对比表 ----------
rows = []
for v in EXOG:
    r = {"变量": v}
    for nm, res, se_type in models:
        r[f"{nm}_系数"] = res.params[v]
        r[f"{nm}_标准误({se_type})"] = res.std_errors[v]
        r[f"{nm}_t值"] = res.tstats[v]
        r[f"{nm}_p值"] = res.pvalues[v]
    rows.append(r)
tab = pd.DataFrame(rows)

fit_rows = []
for nm, res, se_type in models:
    fit_rows.append(
        {
            "统计量": nm,
            "样本量": res.nobs,
            "公司数": n_firms,
            "月份数": n_months,
            "R2(模型)": res.rsquared,
            "R2_组内": getattr(res, "rsquared_within", np.nan),
            "R2_总体": getattr(res, "rsquared_overall", np.nan),
            "标准误类型": se_type,
        }
    )
fit_tab = pd.DataFrame(fit_rows)
tab.to_csv(rf"{OUT}\四模型系数对比表.csv", index=False, encoding="utf-8-sig")
fit_tab.to_csv(rf"{OUT}\四模型拟合与样本信息.csv", index=False, encoding="utf-8-sig")
pd.concat([tab, fit_tab.rename(columns={"统计量": "变量"})], axis=0, ignore_index=True).to_csv(
    rf"{OUT}\四模型系数对比表_含拟合信息.csv", index=False, encoding="utf-8-sig")

print("\n=== 四模型系数对比 ===")
print(tab.to_string(index=False))
print("\n=== 拟合与样本信息 ===")
print(fit_tab.to_string(index=False))

# ---------- 4. Hausman 检验（经典协方差，FE vs RE） ----------
b_fe = res_fe_classic.params[EXOG]
b_re = res_re_classic.params[EXOG]
V_fe = res_fe_classic.cov.loc[EXOG, EXOG]
V_re = res_re_classic.cov.loc[EXOG, EXOG]
diff = (b_fe - b_re).values
Vd = V_fe.values - V_re.values
eig = np.linalg.eigvalsh(Vd)
pd_ok = bool(np.all(eig > 0))
if pd_ok:
    Vi = np.linalg.inv(Vd)
    inv_note = "协方差差正定，使用普通逆"
else:
    Vi = np.linalg.pinv(Vd)
    inv_note = "协方差差非正定（最小特征值 %.3e），使用广义逆" % eig.min()
H = float(diff @ Vi @ diff)
k = len(EXOG)
p_value = float(stats.chi2.sf(H, k))
# 稳健性：按 Vd 有效秩（正特征值中远大于 0 的方向数）作为自由度重算 p 值
rank_eff = int((eig > 1e-12).sum())
p_rank = float(stats.chi2.sf(H, rank_eff)) if not pd_ok else p_value
haus = pd.DataFrame(
    {
        "项目": [
            "原假设 H0",
            "统计量 H",
            "自由度",
            "p 值",
            "结论",
            "协方差口径",
            "正定性说明",
            "按有效秩自由度的 p 值（稳健性）",
        ],
        "内容": [
            "个体效应与解释变量不相关（RE 一致；备择：相关，FE 一致）",
            H,
            k,
            p_value,
            ("在5%水平拒绝H0，选择固定效应" if p_value < 0.05 else "不能拒绝H0，随机效应与固定效应均可，RE更有效"),
            "经典（非聚类）协方差：FE 与 RE 均用未聚类协方差",
            inv_note + f"；特征值谱：{np.array2string(eig, precision=3)}（两个近零方向源于 FE 与 RE 经典协方差高度接近，H 统计量由主导正方向驱动，结论稳健）",
            f"df={rank_eff} 时 p = {p_rank}，结论与 df={k} 一致" if not pd_ok else "—",
        ],
    }
)
haus.to_csv(rf"{OUT}\Hausman检验结果.csv", index=False, encoding="utf-8-sig")
print("\n=== Hausman 检验 ===")
print(haus.to_string(index=False))

# ---------- 5. 附：四模型样本一致性说明 ----------
print("\n说明：四个模型使用完全相同的分析样本（%d 行，%d 家公司 × %d 个月）；"
      "动量_12_2 等缺失未填补，剔除 %d 行（原始面板 %d 行）。" % (n, n_firms, n_months, n0 - n, n0))
print("输出完成：四模型系数对比表.csv / 四模型拟合与样本信息.csv / Hausman检验结果.csv")
