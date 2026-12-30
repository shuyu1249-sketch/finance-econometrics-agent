# -*- coding: utf-8 -*-
"""
Q002 上市公司面板描述统计与1%双侧缩尾
输入：01_共享数据/D03_上市公司月度面板.csv（184458 行 × 23 列）
缩尾口径：仅 6 个连续变量（月收益率、月末流通市值_亿元、BM、月均换手率、ROA、资产负债率），
        在每个月的横截面内独立计算 1% 与 99% 分位数并做截断替换（缩尾而非删除）；
        缺失值不参与分位数计算、不被替换、不填 0；分类变量不做任何变换。
输出：缩尾前后描述统计表（Excel+CSV）、缩尾后数据文件（CSV）、答案.md 所需数值
"""
import pandas as pd
import numpy as np
import os

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D03_上市公司月度面板.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q002"
os.makedirs(OUT, exist_ok=True)

CONT_VARS = ["月收益率", "月末流通市值_亿元", "BM", "月均换手率", "ROA", "资产负债率"]

df = pd.read_csv(DATA, dtype={"股票代码": str, "行业代码": str}, encoding="utf-8-sig")
n_rows = len(df)
print(f"读取 D03：{df.shape}")

# ---------- 1. 面板结构 ----------
N = df["股票代码"].nunique()
T = df["月份"].nunique()
n = len(df)
theory = N * T
cover = n / theory
dup_key = int(df.duplicated(subset=["股票代码", "月份"]).sum())
dup_key_rows = int(df.duplicated(subset=["股票代码", "月份"], keep=False).sum())
balanced = (n == theory)
print(f"个体数 N={N}，时间期数 T={T}（{df['月份'].min()}~{df['月份'].max()}），观测数 n={n}")
print(f"理论平衡行数={theory}，覆盖率={cover:.6f}，面板{'平衡' if balanced else '非平衡'}")
print(f"（股票代码,月份）重复键数={dup_key}（涉及行 {dup_key_rows}）")

# ---------- 3. 缺失数（缩尾前） ----------
miss_before = {v: int(df[v].isna().sum()) for v in CONT_VARS}
print("缩尾前缺失数：", miss_before)

# ---------- 2. 按月横截面 1%/99% 双侧缩尾（截断替换） ----------
dfw = df.copy()
for v in CONT_VARS:
    dfw[v] = df.groupby("月份")[v].transform(lambda x: x.clip(x.quantile(0.01), x.quantile(0.99)))
miss_after = {v: int(dfw[v].isna().sum()) for v in CONT_VARS}
assert miss_before == miss_after, "缩尾前后缺失数不一致！"
print("缩尾后缺失数：", miss_after, "（与缩尾前一致）")

# ---------- 4. 描述统计对比与被改动观测数 ----------
def desc(s):
    return {"样本量": int(s.notna().sum()), "均值": s.mean(), "标准差": s.std(ddof=1),
            "最小值": s.min(), "P25": s.quantile(0.25), "中位数": s.quantile(0.5),
            "P75": s.quantile(0.75), "最大值": s.max()}

rows = []
changed_total = {}
for v in CONT_VARS:
    d0, d1 = desc(df[v]), desc(dfw[v])
    chg = (dfw[v] != df[v]) & df[v].notna()
    up = int(((dfw[v] > df[v]) & df[v].notna()).sum())    # 低侧抬升（<1%分位被替换）
    dn = int(((dfw[v] < df[v]) & df[v].notna()).sum())    # 高侧压低（>99%分位被替换）
    changed_total[v] = (up, dn, up + dn)
    rows.append({"变量": v, "口径": "缩尾前", **d0, "缺失数": miss_before[v],
                 "被改动观测数": 0})
    rows.append({"变量": v, "口径": "缩尾后", **d1, "缺失数": miss_after[v],
                 "被改动观测数": up + dn})
desc_tbl = pd.DataFrame(rows)
desc_tbl.to_csv(os.path.join(OUT, "缩尾前后描述统计表.csv"), index=False, encoding="utf-8-sig")
print("\n缩尾前后描述统计：")
print(desc_tbl.to_string(index=False))
print("\n各变量被改动观测数（低侧抬升, 高侧压低, 合计）：", changed_total)
tot_valid = {v: int(df[v].notna().sum()) for v in CONT_VARS}
for v in CONT_VARS:
    up, dn, tot = changed_total[v]
    print(f"{v}: 有效观测 {tot_valid[v]}，被改动 {tot}，占比 {tot/tot_valid[v]*100:.3f}%（理论约 2%）")

# ---------- 5. 按月缩尾 vs 全样本缩尾对比（分析用） ----------
dfg = df.copy()
for v in CONT_VARS:
    dfg[v] = df[v].clip(df[v].quantile(0.01), df[v].quantile(0.99))
cmp_rows = []
for v in CONT_VARS:
    cmp_rows.append({
        "变量": v,
        "按月缩尾均值": dfw[v].mean(), "全样本缩尾均值": dfg[v].mean(), "原均值": df[v].mean(),
        "按月缩尾标准差": dfw[v].std(ddof=1), "全样本缩尾标准差": dfg[v].std(ddof=1), "原标准差": df[v].std(ddof=1),
        "按月被改动数": changed_total[v][2],
        "全样本被改动数": int(((dfg[v] != df[v]) & df[v].notna()).sum()),
    })
cmp_tbl = pd.DataFrame(cmp_rows)
cmp_tbl.to_csv(os.path.join(OUT, "按月缩尾与全样本缩尾对比.csv"), index=False, encoding="utf-8-sig")
print("\n按月缩尾 vs 全样本缩尾：")
print(cmp_tbl.to_string(index=False))

# 举例：全样本缩尾在哪几个月最集中（说明与按月缩尾的差别）
for v in ["月末流通市值_亿元"]:
    chg_g = df[(dfg[v] != df[v]) & df[v].notna()]
    print(f"\n全样本缩尾对 {v} 被改动观测的月份分布（前5个月）：")
    print(chg_g["月份"].value_counts().head(5).to_dict())
    chg_m = df[(dfw[v] != df[v]) & df[v].notna()]
    print(f"按月缩尾对 {v} 被改动观测数最多的5个月：")
    print(chg_m["月份"].value_counts().head(5).to_dict())

# ---------- 输出文件 ----------
xlsx = os.path.join(OUT, "缩尾前后描述统计表.xlsx")
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    desc_tbl.to_excel(w, sheet_name="缩尾前后描述统计", index=False)
    pd.DataFrame([{"个体数N": N, "时间期数T": T, "观测数n": n, "理论平衡行数": theory,
                   "覆盖率": cover, "面板平衡": "是" if balanced else "否（非平衡）",
                   "重复键数": dup_key}]).to_excel(w, sheet_name="面板结构", index=False)
    cmp_tbl.to_excel(w, sheet_name="按月与全样本缩尾对比", index=False)

dfw.to_csv(os.path.join(OUT, "缩尾后数据.csv"), index=False, encoding="utf-8-sig")
print(f"\n缩尾后数据输出：{dfw.shape}（完整 23 列：6 个连续变量按月缩尾，其余列原样保留）")

# 验证分类变量未变
for c in ["股票代码", "月份", "行业名称"]:
    assert (df[c] == dfw[c]).all(), f"{c} 被意外修改！"
print("分类变量（股票代码、月份、行业名称）未做任何变换，校验通过。")
