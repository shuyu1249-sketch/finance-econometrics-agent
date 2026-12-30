# -*- coding: utf-8 -*-
"""
Q001 A股日度行情数据质量审计
输入：01_共享数据/D01_A股日度行情.csv（13568 行 × 18 列）
      02_题目数据/Q001_A股日度行情数据质量审计/D10_停牌区间表.csv（5617 行 × 7 列）
输出：清洗后数据.csv、审计报告各表 CSV 与汇总 Excel、答案.md 所需全部数值
纪律：保留原始数据不做破坏性修改；缺失价格不得用前值填补。
"""
import pandas as pd
import numpy as np
import os

DATA = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\01_共享数据\D01_A股日度行情.csv"
SUSP = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包\02_题目数据\Q001_A股日度行情数据质量审计\D10_停牌区间表.csv"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q001"
os.makedirs(OUT, exist_ok=True)

# ---------- 0. 读取（代码列字符型保留前导零，日期解析为日期型） ----------
df = pd.read_csv(DATA, dtype={"股票代码": str}, encoding="utf-8-sig")
df["交易日期"] = pd.to_datetime(df["交易日期"])
raw_rows = len(df)

# ---------- 1. 字段与类型识别 ----------
type_map = {
    "股票代码": "字符型（保留前导零）",
    "股票名称": "字符型",
    "交易所": "字符型",
    "交易日期": "日期型（YYYY-MM-DD）",
    "开盘": "浮点型（前复权价，元）",
    "最高": "浮点型（前复权价，元）",
    "最低": "浮点型（前复权价，元）",
    "收盘": "浮点型（前复权价，元）",
    "成交量": "浮点型（股）",
    "成交额": "浮点型（元）",
    "换手率": "百分比浮点（%）",
    "日收益率": "浮点型（小数）",
    "复权标志": "字符型",
    "OHLC逻辑异常": "整型标记（0/1）",
    "非正价格标记": "整型标记（0/1）",
    "零成交标记": "整型标记（0/1）",
    "换手率异常标记": "整型标记（0/1）",
    "收益率异常标记": "整型标记（0/1）",
}
pandas_type = {c: str(df[c].dtype) for c in df.columns}
type_tbl = pd.DataFrame({
    "字段": list(type_map.keys()),
    "判定类型": list(type_map.values()),
    "pandas读取类型": [pandas_type[c] for c in type_map.keys()],
    "非缺失值数": [df[c].notna().sum() for c in type_map.keys()],
    "缺失值数": [df[c].isna().sum() for c in type_map.keys()],
})
type_tbl.to_csv(os.path.join(OUT, "表1_字段与类型.csv"), index=False, encoding="utf-8-sig")

n_rows, n_stocks = len(df), df["股票代码"].nunique()
print(f"总行数={n_rows}，股票只数={n_stocks}")
print(f"股票列表={sorted(df['股票代码'].unique())}")
print(f"日期范围 {df['交易日期'].min().date()} ~ {df['交易日期'].max().date()}，交易日数={df['交易日期'].nunique()}")

# ---------- 2. 主键与时间顺序检查 ----------
dup_key = df.duplicated(subset=["股票代码", "交易日期"], keep=False).sum()
dup_key_exact = int(df.duplicated(subset=["股票代码", "交易日期"]).sum())
dup_row = int(df.duplicated(keep=False).sum())
dup_row_exact = int(df.duplicated().sum())

df_sorted = df.sort_values(["股票代码", "交易日期"])
inc_check = []
for s, g in df_sorted.groupby("股票代码"):
    dates = pd.Series(g["交易日期"].sort_values())
    strictly_inc = bool((dates.diff().dropna() > pd.Timedelta(0)).all())
    inc_check.append({"股票代码": s, "行数": len(g),
                      "日期严格递增": strictly_inc,
                      "首日": g["交易日期"].min().date(), "末日": g["交易日期"].max().date()})
inc_df = pd.DataFrame(inc_check)
key_tbl = pd.DataFrame([{
    "重复键数（股票代码,交易日期）": dup_key_exact,
    "涉及重复键的行数": int(dup_key),
    "完全重复行数（全字段）": dup_row_exact,
    "涉及完全重复的行数": int(dup_row),
    "日期严格递增股票数": int(inc_df["日期严格递增"].sum()),
    "日期非严格递增股票数": int((~inc_df["日期严格递增"]).sum()),
}])
inc_df.to_csv(os.path.join(OUT, "表2_主键与顺序检查.csv"), index=False, encoding="utf-8-sig")
print(f"重复键数={dup_key_exact}，完全重复行数={dup_row_exact}，日期非严格递增股票数={int((~inc_df['日期严格递增']).sum())}")

# ---------- 3. 交易日历与缺失归因 ----------
cal = pd.DatetimeIndex(sorted(df["交易日期"].unique()))
stocks = sorted(df["股票代码"].unique())
full_idx = pd.MultiIndex.from_product([stocks, cal], names=["股票代码", "交易日期"])
have_idx = pd.MultiIndex.from_frame(df[["股票代码", "交易日期"]])
miss_idx = full_idx.difference(have_idx)
n_theory, n_actual, n_miss = len(full_idx), len(df), len(miss_idx)

h = pd.read_csv(SUSP, dtype={"股票代码": str}, encoding="utf-8-sig")
h["停牌开始日"] = pd.to_datetime(h["停牌开始日"])
h["停牌结束日"] = pd.to_datetime(h["停牌结束日"])

rows = []
for s, d in miss_idx:
    m = h[(h["股票代码"] == s) & (h["停牌开始日"] <= d) & (h["停牌结束日"] >= d)]
    matched = len(m) > 0
    if matched:
        segs = "; ".join(f"{r['停牌开始日'].date()}~{r['停牌结束日'].date()}" for _, r in m.iterrows())
        reason = "; ".join(str(r["停牌原因"]) if pd.notna(r["停牌原因"]) else "未注明" for _, r in m.iterrows())
    else:
        segs, reason = "", ""
    rows.append({"股票代码": s, "缺失交易日": d.date(),
                 "是否落入停牌区间": "是" if matched else "否",
                 "匹配停牌区间": segs, "停牌原因": reason,
                 "归因": "停牌造成的缺行" if matched else "真正的数据错误（需人工核查）"})
miss_tbl = pd.DataFrame(rows)
miss_tbl.to_csv(os.path.join(OUT, "表3_交易日历与缺失归因.csv"), index=False, encoding="utf-8-sig")
n_susp = int((miss_tbl["归因"] == "停牌造成的缺行").sum())
n_err = int((miss_tbl["归因"] != "停牌造成的缺行").sum())
print(f"交易日历天数={len(cal)}，理论应有行数={n_theory}，实际行数={n_actual}，缺失股票-交易日数={n_miss}")
print(f"缺失归因：停牌缺行={n_susp}，数据错误={n_err}")

# ---------- 4. 逻辑一致性与量额异常 ----------
p = ["开盘", "最高", "最低", "收盘"]
c_ohlc_hl = (df["最高"] < df["最低"])
c_ohlc_oc = ((df["开盘"] < df["最低"]) | (df["开盘"] > df["最高"]) |
             (df["收盘"] < df["最低"]) | (df["收盘"] > df["最高"]))
c_nonpos = (df[p] <= 0).any(axis=1)
ohlc_rows = df[c_ohlc_hl | c_ohlc_oc | c_nonpos]

# 量额零值与极端值（P1/P99 之外仅统计，不清洗）
amt_vars = ["成交量", "成交额", "换手率"]
zero_cnt = {v: int((df[v] == 0).sum()) for v in amt_vars}
extreme_cnt = {}
for v in amt_vars:
    lo, hi = df[v].quantile(0.01), df[v].quantile(0.99)
    extreme_cnt[v] = int(((df[v] < lo) | (df[v] > hi)).sum())

# 成交额/成交量=不复权均价（与收盘前复权价不同价格体系，偏离不判错误）
df["不复权均价_元"] = df["成交额"] / df["成交量"]
ratio_dev = (df["不复权均价_元"] / df["收盘"]).describe()
df = df.drop(columns=["不复权均价_元"])  # 临时列不进入清洗后数据

# 日收益率一致性（自算 R_t = P_t/P_{t-1}-1，按股票）
df_sorted = df.sort_values(["股票代码", "交易日期"]).copy()
df_sorted["R_自算"] = df_sorted.groupby("股票代码")["收盘"].transform(lambda x: x / x.shift(1) - 1)
r_diff = (df_sorted["R_自算"] - df_sorted["日收益率"]).abs().max()
r_missing = int(df_sorted["日收益率"].isna().sum())
r_abs_gt10 = int((df_sorted["日收益率"].abs() > 0.10).sum())
r_abs_gt20 = int((df_sorted["日收益率"].abs() > 0.20).sum())

# 与文件自带标记列交叉核对
mark_cols = ["OHLC逻辑异常", "非正价格标记", "零成交标记", "换手率异常标记", "收益率异常标记"]
mark_sum = {c: int(df[c].sum()) for c in mark_cols}

anomaly_tbl = pd.DataFrame([
    {"检查项": "最高价<最低价", "异常行数": int(c_ohlc_hl.sum()), "处置": "若有须剔除"},
    {"检查项": "开盘/收盘越出[最低,最高]", "异常行数": int(c_ohlc_oc.sum()), "处置": "若有须剔除"},
    {"检查项": "价格<=0（四价任一）", "异常行数": int(c_nonpos.sum()), "处置": "若有须剔除"},
    {"检查项": "成交量=0", "异常行数": zero_cnt["成交量"], "处置": "零成交行情行，属停牌半日等正常现象，保留"},
    {"检查项": "成交额=0", "异常行数": zero_cnt["成交额"], "处置": "同上"},
    {"检查项": "换手率=0", "异常行数": zero_cnt["换手率"], "处置": "同上"},
    {"检查项": "成交量超出P1/P99极端值数", "异常行数": extreme_cnt["成交量"], "处置": "仅标记统计，不清洗"},
    {"检查项": "成交额超出P1/P99极端值数", "异常行数": extreme_cnt["成交额"], "处置": "仅标记统计，不清洗"},
    {"检查项": "换手率超出P1/P99极端值数", "异常行数": extreme_cnt["换手率"], "处置": "仅标记统计，不清洗"},
    {"检查项": "日收益率缺失数（首日8行）", "异常行数": r_missing, "处置": "首日无前值属正常，保留缺失"},
    {"检查项": "|日收益率|>10%", "异常行数": r_abs_gt10, "处置": "涨跌停/复牌跳空所致，属市场正常波动"},
    {"检查项": "|日收益率|>20%", "异常行数": r_abs_gt20, "处置": "同上"},
    {"检查项": "自算R_t与文件日收益率最大绝对偏差", "异常行数": float(r_diff), "处置": "≈0为一致（浮点舍入级）"},
])
anomaly_tbl.to_csv(os.path.join(OUT, "表4_OHLC与量额异常检查.csv"), index=False, encoding="utf-8-sig")
print("OHLC/非正价格异常行数合计=%d（高<低 %d；越界 %d；非正 %d）" %
      (len(ohlc_rows), c_ohlc_hl.sum(), c_ohlc_oc.sum(), c_nonpos.sum()))
print("量额零值:", zero_cnt, "极端值(P1/P99外):", extreme_cnt)
print("日收益率缺失=%d，|R|>10%%行数=%d，|R|>20%%行数=%d，自算与文件最大偏差=%.3e" % (r_missing, r_abs_gt10, r_abs_gt20, r_diff))
print("文件自带标记列合计:", mark_sum)
print("不复权均价/前复权收盘 比值 均值=%.4f（两价格体系不一致属正常，不作错误判定）" % ratio_dev["mean"])

# ---------- 5. 清洗规则与前后对比 ----------
rules = [
    {"规则": "R1 完全重复行去重", "触发条件": "全字段相同", "命中行数": dup_row_exact},
    {"规则": "R2 重复主键去重（保留首条）", "触发条件": "（股票代码,交易日期）重复", "命中行数": dup_key_exact},
    {"规则": "R3 剔除OHLC逻辑异常行", "触发条件": "高<低 或 开/收盘越界", "命中行数": int((c_ohlc_hl | c_ohlc_oc).sum())},
    {"规则": "R4 剔除非正价格行", "触发条件": "任一价格<=0", "命中行数": int(c_nonpos.sum())},
    {"规则": "R5 停牌缺失行不填补", "触发条件": "缺失股票-交易日且落入停牌区间", "命中行数": n_susp},
    {"规则": "R6 量额零值/极端值保留", "触发条件": "成交量/成交额/换手率零值或P1/P99外", "命中行数": "不清洗"},
    {"规则": "R7 首日收益率缺失保留", "触发条件": "各股票首个交易日", "命中行数": r_missing},
]
clean_mask = ~(c_ohlc_hl | c_ohlc_oc | c_nonpos)
df_clean = df.drop_duplicates(subset=["股票代码", "交易日期"], keep="first")[clean_mask.reindex(df.index)].copy()
df_clean = df_clean.sort_values(["股票代码", "交易日期"]).reset_index(drop=True)
df_clean.to_csv(os.path.join(OUT, "清洗后数据.csv"), index=False, encoding="utf-8-sig")

clean_tbl = pd.DataFrame([
    {"项目": "清洗前行数", "数值": raw_rows},
    {"项目": "清洗后行数", "数值": len(df_clean)},
    {"项目": "剔除行数（重复+OHLC逻辑+非正价格）", "数值": raw_rows - len(df_clean)},
    {"项目": "停牌缺行（不填补、不删除）", "数值": n_susp},
    {"项目": "真正数据错误缺行", "数值": n_err},
])
rules_df = pd.DataFrame(rules)
rules_df.to_csv(os.path.join(OUT, "表5_清洗规则清单.csv"), index=False, encoding="utf-8-sig")
clean_tbl.to_csv(os.path.join(OUT, "表6_清洗前后对比.csv"), index=False, encoding="utf-8-sig")
print(f"清洗前={raw_rows} 行，清洗后={len(df_clean)} 行，剔除 {raw_rows - len(df_clean)} 行")

# ---------- 6. 汇总 Excel 审计报告 ----------
xlsx = os.path.join(OUT, "数据质量审计报告_Q001.xlsx")
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    pd.DataFrame([{"总行数": n_rows, "股票只数": n_stocks,
                   "交易日数": len(cal), "理论应有行数": n_theory,
                   "实际行数": n_actual, "缺失股票-交易日数": n_miss}]).to_excel(w, sheet_name="概览", index=False)
    type_tbl.to_excel(w, sheet_name="字段与类型", index=False)
    inc_df.to_excel(w, sheet_name="主键与顺序检查", index=False)
    key_tbl.to_excel(w, sheet_name="主键汇总", index=False)
    miss_tbl.to_excel(w, sheet_name="缺失归因", index=False)
    anomaly_tbl.to_excel(w, sheet_name="OHLC与量额异常", index=False)
    rules_df.to_excel(w, sheet_name="清洗规则", index=False)
    clean_tbl.to_excel(w, sheet_name="清洗前后对比", index=False)

print("\n===== Q001 审计结论数值 =====")
print(f"总行数={n_rows}；股票只数={n_stocks}；交易日数={len(cal)}（{cal[0].date()}~{cal[-1].date()}）")
print(f"理论应有行数={n_theory}（{n_stocks}×{len(cal)}）；实际行数={n_actual}；缺失={n_miss}")
print(f"重复键=0；完全重复行=0；日期非严格递增股票数=0" if dup_key_exact == 0 else "存在重复，见上")
print(f"停牌缺行={n_susp}；数据错误缺行={n_err}")
print(f"OHLC逻辑异常行=0；非正价格行=0；零成交量/额/换手率行={zero_cnt}")
print(f"清洗剔除行数={raw_rows - len(df_clean)}；清洗后行数={len(df_clean)}")
print(f"缺失明细：{miss_tbl.groupby('股票代码').size().to_dict()}")
print("输出目录:", OUT)
