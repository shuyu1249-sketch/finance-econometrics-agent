# -*- coding: utf-8 -*-
"""
Q014 上市公司月度面板结构识别与完整性检查
以股票代码为个体维度、月份为时间维度：
1) N、T、n、N×T；2) 重复键与月份轴连续性；3) 覆盖率与平衡性；
4) 缺失结构（区间内缺月 vs 上市前/退市后结构性空档）；
5) 每股观测月数分布与每月覆盖数，及对估计的影响
"""
import numpy as np
import pandas as pd

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q014"

df = pd.read_csv(
    rf"{ROOT}\01_共享数据\D03_上市公司月度面板.csv",
    dtype={"股票代码": str, "行业代码": str, "月份": str},
)
print("原始行数 × 列数：", df.shape)

# ---------- 1. 维度与基本结构 ----------
codes = df["股票代码"].unique()
months = np.sort(df["月份"].unique())
N, T, n = len(codes), len(months), len(df)
NT = N * T
rows = [("N（股票数）", N, "以股票代码为个体维度"),
        ("T（月份数）", T, f"月份轴 {months.min()} ~ {months.max()}"),
        ("n（实际观测行数）", n, "面板行数（股票-月份组合出现数）"),
        ("N×T（理论平衡行数）", NT, f"{N} × {T}")]

# ---------- 2. 重复键与时间轴 ----------
dup = int(df.duplicated(["股票代码", "月份"]).sum())
rows.append(("（股票代码,月份）重复键数", dup, "重复键=0 时无需去重" if dup == 0 else "需去重"))
# 月份轴连续性：按 Period 序数检查逐月相邻、无断档
per = pd.PeriodIndex(months, freq="M")
contiguous = bool((np.diff(per.asi8) == 1).all())
rows.append(("月份轴连续性", "连续无断档" if contiguous else "存在断档",
             f"{months.min()}~{months.max()} 共 {T} 个月，相邻月份序数差均为 1"))
rows.append(("月份轴起止", f"{months.min()} ~ {months.max()}", "—"))

# ---------- 3. 平衡性与覆盖率 ----------
missing_total = NT - n
cov = n / NT
rows.append(("覆盖率 n/(N×T)", round(cov, 6), f"{n}/{NT}"))
rows.append(("相对平衡面板缺失的股票-月数", missing_total, "N×T − n"))
rows.append(("面板是否平衡", "否（非平衡面板）", "个体进入/退出时间不同，呈逐月扩容的长方形缺角形状"))

# ---------- 4. 缺失结构 ----------
first = df.groupby("股票代码")["月份"].min()
last = df.groupby("股票代码")["月份"].max()
present = pd.MultiIndex.from_frame(df[["股票代码", "月份"]].drop_duplicates())
full = pd.MultiIndex.from_product([codes, months], names=["股票代码", "月份"])
missing_idx = full.difference(present)
miss = pd.DataFrame({"股票代码": missing_idx.get_level_values(0),
                     "月份": missing_idx.get_level_values(1)})
miss["股票名称"] = miss["股票代码"].map(df.groupby("股票代码")["股票名称"].first())
miss["该股首观测月"] = miss["股票代码"].map(first)
miss["该股末观测月"] = miss["股票代码"].map(last)
miss["缺失类型"] = np.where(
    miss["月份"] < miss["该股首观测月"], "上市前结构性空档",
    np.where(miss["月份"] > miss["该股末观测月"], "退市后结构性空档", "区间内缺月"))
type_cnt = miss["缺失类型"].value_counts()
n_gap_in = int(type_cnt.get("区间内缺月", 0))
n_gap_pre = int(type_cnt.get("上市前结构性空档", 0))
n_gap_post = int(type_cnt.get("退市后结构性空档", 0))
rows.append(("区间内缺月（首末月之间缺失）", n_gap_in,
             f"涉及股票数 {miss.loc[miss['缺失类型']=='区间内缺月','股票代码'].nunique()}；成因多为长期停牌、退市整理期数据缺失或数据源断档"))
rows.append(("上市前结构性空档（早于首观测月）", n_gap_pre,
             "样本期(2010-01起)晚于股票上市的空档：IPO 晚于 2010-01 的股票在上市前无观测"))
rows.append(("退市后结构性空档（晚于末观测月）", n_gap_post,
             "股票在 2025-12 前退市/摘牌后不再有观测"))
# 首观测月晚于 2010-01 的股票（IPO 或数据自中段才有）与 末观测月早于 2025-12 的股票
n_late_entry = int((first > months.min()).sum())
n_early_exit = int((last < months.max()).sum())
rows.append(("首观测月晚于 2010-01 的股票数", n_late_entry, "晚进入样本（IPO 扩容或数据自中段开始）"))
rows.append(("末观测月早于 2025-12 的股票数", n_early_exit, "提前退出样本（退市/摘牌）"))

# 行存在但关键变量缺失（补充质量信息）
naninfo = df[["月收益率", "ln_ME", "BM", "动量_12_2", "月均换手率", "月度总波动率"]].isna().sum()
for c in naninfo.index:
    rows.append((f"行存在但 {c} 为空的行数", int(naninfo[c]), "缺失值未做填补"))

# ---------- 5. 覆盖结构 ----------
per_stock = df.groupby("股票代码").size()
d = per_stock.describe()
dist_rows = [f"min={d['min']:.0f}, P25={d['25%']:.1f}, 中位数={d['50%']:.1f}, "
             f"均值={d['mean']:.2f}, P75={d['75%']:.1f}, max={d['max']:.0f}"]
rows.append(("每股观测月数分布", dist_rows[0], "个体观测长度差异大"))
per_month = df.groupby("月份").size()
rows.append(("每月覆盖股票数（min~max）", f"{per_month.min()} ~ {per_month.max()}",
             f"期初 {months.min()} 为 {int(per_month.iloc[0])} 只，期末 {months.max()} 为 {int(per_month.iloc[-1])} 只；"
             f"2018-12 为 {int(per_month['2018-12'])} 只，2019-01 跳升至 {int(per_month['2019-01'])} 只（覆盖面大幅扩容），此后逐月上升"))
per_month.rename("覆盖股票数").to_csv(rf"{OUT}\每月覆盖数.csv", encoding="utf-8-sig")
per_stock.rename("观测月数").to_csv(rf"{OUT}\每股观测月数.csv", encoding="utf-8-sig")

report = pd.DataFrame(rows, columns=["指标", "数值", "说明"])
report.to_csv(rf"{OUT}\面板质量报告.csv", index=False, encoding="utf-8-sig")
miss.to_csv(rf"{OUT}\问题记录_缺失股票月份明细.csv", index=False, encoding="utf-8-sig")

print(report.to_string(index=False))
print(f"\n每年年初覆盖数：")
pm = per_month.copy()
pm.index = pd.PeriodIndex(pm.index, freq="M")
print(pm.groupby(pm.index.year).first().to_string())
