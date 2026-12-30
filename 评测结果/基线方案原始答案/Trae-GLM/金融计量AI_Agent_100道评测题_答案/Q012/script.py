# -*- coding: utf-8 -*-
"""
Q012 特质波动率与未来收益的二次项 OLS（A股"特质波动率之谜"检验）
1) IVOL：股票-月份内，日收益对市场日收益回归（每月≥15个共同交易日），
   IVOL = 残差标准差（自由度 n-2）× √21
2) 回归：下一月收益率 ~ IVOL + IVOL² + ln_ME + BM + 行业虚拟变量；标准误按月份聚类
3) 转折点 −γ1/(2γ2) 与样本内 IVOL 范围比较
4) IVOL 十分位组合收益佐证
市场日收益：D02_ETF及指数日度收益.csv 中沪深300指数（代码 000300）
口径：
  基准口径 = 复权收盘价逐日 pct_change 的日收益（未过滤停牌跳空，长期停牌复牌首日的
            跨期收益会被计入单日，产生极端 IVOL 伪值）；
  稳健口径 = 剔除"相邻交易日间隔>10个自然日"的跳空日收益（停牌复牌跨期收益并非日收益）
            后重算 IVOL；另做阈值 10/14/21/35 的敏感性检验。
两口径均如实报告，不做缩尾/删样本人为调整。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = r"D:\文档\Trae-CN\default\fin_eval\金融计量AI_Agent_100道评测题_数据交付包"
OUT = r"D:\文档\Trae-CN\default\fin_eval\answers\Q012"
MIN_DAYS = 15
MAX_GAP = 10       # 稳健口径：相邻交易日日历间隔>10天视为停牌跳空
SENS_THRS = [10, 14, 21, 35]  # 敏感性检验阈值

# ---------- 0. 市场日收益（沪深300，000300） ----------
d02 = pd.read_csv(
    rf"{ROOT}\01_共享数据\D02_ETF及指数日度收益.csv",
    usecols=["日期", "代码", "日收益率"], dtype={"日期": str, "代码": str},
)
mkt = d02[d02["代码"] == "000300"].dropna(subset=["日收益率"])
mkt_dict = dict(zip(mkt["日期"], mkt["日收益率"]))
print(f"市场(沪深300)有效日收益数：{len(mkt_dict)}（{min(mkt_dict)} ~ {max(mkt_dict)}）")

# ---------- 1. 读取日度行情，构造日收益 ----------
print("读取 D01_A股全样本日度行情（仅 股票代码/交易日期/收盘 三列）……")
d01 = pd.read_csv(
    rf"{ROOT}\02_题目数据\Q012_特质波动率与未来收益的二次项OLS\D01_A股全样本日度行情原始数据.csv",
    usecols=["股票代码", "交易日期", "收盘"], dtype={"股票代码": str, "交易日期": str},
)
print(f"D01 原始行数：{len(d01)}；股票数：{d01['股票代码'].nunique()}")
dup01 = int(d01.duplicated(["股票代码", "交易日期"]).sum())
if dup01:
    d01 = d01.drop_duplicates(["股票代码", "交易日期"])
print(f"D01（股票代码,交易日期）重复键 {dup01} 行（已去除）")

d01 = d01.dropna(subset=["收盘"]).sort_values(["股票代码", "交易日期"]).reset_index(drop=True)
d01["r"] = d01.groupby("股票代码")["收盘"].pct_change()
gap = (pd.to_datetime(d01["交易日期"])
       - pd.to_datetime(d01.groupby("股票代码")["交易日期"].shift(1))).dt.days
d01["r_filt"] = d01["r"].where(gap <= MAX_GAP)
print(f"被稳健口径剔除的跳空日收益（相邻交易日间隔>{MAX_GAP}天，即停牌复牌跨期收益）：{int((gap > MAX_GAP).sum())} 个")
d01["mkt"] = d01["交易日期"].map(mkt_dict)
d01["月份"] = d01["交易日期"].str[:7]
d01 = d01.drop(columns=["交易日期", "收盘"])

# ---------- 2. IVOL 构造（充分统计量向量化，df = n-2） ----------
def build_ivol(r_col, label):
    d = d01.dropna(subset=[r_col, "mkt"])[["股票代码", "月份", r_col, "mkt"]].copy()
    d["r2"] = d[r_col] ** 2
    d["m2"] = d["mkt"] ** 2
    d["rm"] = d[r_col] * d["mkt"]
    g = d.groupby(["股票代码", "月份"], sort=False)
    a = g.agg(n=(r_col, "size"), sy=(r_col, "sum"), sx=("mkt", "sum"),
              syy=("r2", "sum"), sxx=("m2", "sum"), srm=("rm", "sum")).reset_index()
    n_all_ = len(a)
    a = a[a["n"] >= MIN_DAYS].copy()
    n_ = a["n"].astype(float)
    Sxx = a["sxx"] - a["sx"] ** 2 / n_
    Syy = a["syy"] - a["sy"] ** 2 / n_
    Sxy = a["srm"] - a["sx"] * a["sy"] / n_
    beta = np.where(Sxx > 0, Sxy / np.where(Sxx > 0, Sxx, np.nan), 0.0)
    SSE = np.maximum(Syy - beta * Sxy, 0.0)   # 回归残差平方和（含截距与斜率，自由度 n-2）
    a["IVOL"] = np.sqrt(SSE / (n_ - 2)) * np.sqrt(21.0)
    a = a.dropna(subset=["IVOL"])
    print(f"[{label}] 股票-月总数（有≥1共同交易日）{n_all_}；剔除共同交易日<{MIN_DAYS}：{n_all_ - len(a)}；"
          f"有效 IVOL 股票-月 {len(a)}")
    return a[["股票代码", "月份", "n", "IVOL"]].copy()


ivol_raw = build_ivol("r", "基准口径")
ivol_flt = build_ivol("r_filt", "稳健口径(剔除停牌跳空)")
ivol_raw.to_csv(rf"{OUT}\IVOL_股票月_基准.csv", index=False, encoding="utf-8-sig")
ivol_flt.to_csv(rf"{OUT}\IVOL_股票月_剔除停牌跳空.csv", index=False, encoding="utf-8-sig")
print(f"D01 实际覆盖 {ivol_raw['股票代码'].nunique()} 只股票（数据包说明称'全样本'，实际仅 795 只，"
      f"占 D03 面板 1786 只的 44.5%，已在答案中如实说明）")

# ---------- 3. 与月度面板合并（下一月收益为因变量） ----------
panel = pd.read_csv(
    rf"{ROOT}\01_共享数据\D03_上市公司月度面板.csv",
    usecols=["股票代码", "月份", "月收益率", "ln_ME", "BM", "行业代码", "行业名称"],
    dtype={"股票代码": str, "月份": str, "行业代码": str},
)
pn = panel[["股票代码", "月份", "月收益率"]].dropna(subset=["月收益率"]).copy()
pn["形成月份"] = (pd.PeriodIndex(pn["月份"], freq="M") - 1).astype(str)
pn = pn.rename(columns={"月份": "下一月月份", "月收益率": "ret_next"})
pn = pn[pn["形成月份"] >= "2010-01"]
ctrl = panel[["股票代码", "月份", "ln_ME", "BM", "行业代码", "行业名称"]]


def build_sample(ivol):
    dat = ivol.merge(ctrl, on=["股票代码", "月份"], how="inner")
    dat = dat.merge(pn[["股票代码", "形成月份", "下一月月份", "ret_next"]],
                    left_on=["股票代码", "月份"], right_on=["股票代码", "形成月份"],
                    how="inner").drop(columns=["形成月份"])
    n_matched = len(dat)
    dat = dat.dropna(subset=["IVOL", "ln_ME", "BM", "行业代码", "ret_next"]).copy()
    dat["IVOL_2"] = dat["IVOL"] ** 2
    return dat, n_matched


data_raw, n_match_raw = build_sample(ivol_raw)
data_flt, n_match_flt = build_sample(ivol_flt)
print(f"基准口径：匹配下一月收益 {n_match_raw}，回归样本 {len(data_raw)}，"
      f"股票 {data_raw['股票代码'].nunique()}，行业 {data_raw['行业代码'].nunique()}，"
      f"形成月 {data_raw['月份'].min()}~{data_raw['月份'].max()}")
print(f"稳健口径：匹配下一月收益 {n_match_flt}，回归样本 {len(data_flt)}，"
      f"股票 {data_flt['股票代码'].nunique()}")

# ---------- 4. IVOL 描述统计 ----------
rows = []
for label, iv in [("基准口径", ivol_raw), ("稳健口径(剔除停牌跳空)", ivol_flt)]:
    rows += [
        {"口径": label, "指标": "股票-月样本数（共同交易日≥15）", "数值": len(iv)},
        {"口径": label, "指标": "均值", "数值": iv["IVOL"].mean()},
        {"口径": label, "指标": "标准差", "数值": iv["IVOL"].std()},
        {"口径": label, "指标": "最小值", "数值": iv["IVOL"].min()},
        {"口径": label, "指标": "P5", "数值": iv["IVOL"].quantile(0.05)},
        {"口径": label, "指标": "P25", "数值": iv["IVOL"].quantile(0.25)},
        {"口径": label, "指标": "中位数", "数值": iv["IVOL"].quantile(0.50)},
        {"口径": label, "指标": "P75", "数值": iv["IVOL"].quantile(0.75)},
        {"口径": label, "指标": "P95", "数值": iv["IVOL"].quantile(0.95)},
        {"口径": label, "指标": "最大值", "数值": iv["IVOL"].max()},
        {"口径": label, "指标": "月内日共同交易日数均值", "数值": iv["n"].mean()},
    ]
desc = pd.DataFrame(rows)
desc.to_csv(rf"{OUT}\IVOL描述统计.csv", index=False, encoding="utf-8-sig")
print("\n=== IVOL 描述统计 ===")
print(desc.to_string(index=False))

# ---------- 5. 主回归（标准误按月份聚类）与转折点 ----------
def run_reg(dat, label):
    X = pd.get_dummies(dat[["IVOL", "IVOL_2", "ln_ME", "BM", "行业代码"]],
                       columns=["行业代码"], drop_first=True, dtype=float)
    X = sm.add_constant(X)
    y = dat["ret_next"]
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": dat["月份"]})
    tab = pd.DataFrame({"模型": label, "变量": X.columns, "系数": res.params.values,
                        "聚类标准误(按月)": res.bse.values, "t值": res.tvalues.values,
                        "p值": res.pvalues.values})
    fitinfo = {"模型": label, "样本量": int(res.nobs), "R2": res.rsquared,
               "调整R2": res.rsquared_adj, "聚类组数(月份数)": dat["月份"].nunique(),
               "行业虚拟变量数": int(sum("行业代码" in c for c in X.columns))}
    g1, g2 = res.params["IVOL"], res.params["IVOL_2"]
    tp = -g1 / (2 * g2) if g2 != 0 else np.nan
    tp_info = {"模型": label, "γ1": g1, "γ1_p值": res.pvalues["IVOL"], "γ2": g2,
               "γ2_p值": res.pvalues["IVOL_2"], "转折点": tp,
               "样本内IVOL最小": dat["IVOL"].min(), "样本内IVOL最大": dat["IVOL"].max(),
               "转折点在样本内": "是" if dat["IVOL"].min() <= tp <= dat["IVOL"].max() else "否"}
    return res, tab, fitinfo, tp_info


res_r, tab_r, fit_r, tp_r = run_reg(data_raw, "基准口径")
res_f, tab_f, fit_f, tp_f = run_reg(data_flt, "稳健口径(剔除停牌跳空)")
pd.concat([tab_r, tab_f], ignore_index=True).to_csv(
    rf"{OUT}\主回归结果表.csv", index=False, encoding="utf-8-sig")
pd.DataFrame([fit_r, fit_f]).to_csv(rf"{OUT}\主回归拟合信息.csv", index=False, encoding="utf-8-sig")
pd.DataFrame([tp_r, tp_f]).to_csv(rf"{OUT}\转折点分析.csv", index=False, encoding="utf-8-sig")

for label, tab, fit, tp in [("基准口径", tab_r, fit_r, tp_r),
                           ("稳健口径(剔除停牌跳空)", tab_f, fit_f, tp_f)]:
    print(f"\n=== 主回归（{label}）===")
    print(tab[tab["变量"].isin(["const", "IVOL", "IVOL_2", "ln_ME", "BM"])].to_string(index=False))
    print(fit)
    print(tp)

# ---------- 6. 阈值敏感性检验（稳健口径结论是否依赖阈值） ----------
sens_rows = []
for thr in SENS_THRS:
    d01["rr"] = d01["r"].where(gap <= thr)
    d = d01.dropna(subset=["rr", "mkt"])[["股票代码", "月份", "rr", "mkt"]].copy()
    d["r2"] = d["rr"] ** 2
    d["m2"] = d["mkt"] ** 2
    d["rm"] = d["rr"] * d["mkt"]
    a = d.groupby(["股票代码", "月份"], sort=False).agg(
        n=("rr", "size"), sy=("rr", "sum"), sx=("mkt", "sum"),
        syy=("r2", "sum"), sxx=("m2", "sum"), srm=("rm", "sum")).reset_index()
    a = a[a["n"] >= MIN_DAYS].copy()
    n_ = a["n"].astype(float)
    Sxx = a["sxx"] - a["sx"] ** 2 / n_
    Syy = a["syy"] - a["sy"] ** 2 / n_
    Sxy = a["srm"] - a["sx"] * a["sy"] / n_
    beta = np.where(Sxx > 0, Sxy / np.where(Sxx > 0, Sxx, np.nan), 0.0)
    a["IVOL"] = np.sqrt(np.maximum(Syy - beta * Sxy, 0) / (n_ - 2)) * np.sqrt(21.0)
    iv = a.dropna(subset=["IVOL"])[["股票代码", "月份", "IVOL"]]
    dat = iv.merge(ctrl, on=["股票代码", "月份"], how="inner")
    dat = dat.merge(pn[["股票代码", "形成月份", "ret_next"]],
                    left_on=["股票代码", "月份"], right_on=["股票代码", "形成月份"],
                    how="inner").drop(columns=["形成月份"])
    dat = dat.dropna(subset=["IVOL", "ln_ME", "BM", "行业代码", "ret_next"]).copy()
    dat["IVOL_2"] = dat["IVOL"] ** 2
    X = sm.add_constant(pd.get_dummies(dat[["IVOL", "IVOL_2", "ln_ME", "BM", "行业代码"]],
                                       columns=["行业代码"], drop_first=True, dtype=float))
    r = sm.OLS(dat["ret_next"], X).fit(cov_type="cluster", cov_kwds={"groups": dat["月份"]})
    g1, g2 = r.params["IVOL"], r.params["IVOL_2"]
    sens_rows.append({"剔除阈值(相邻交易日间隔>N天)": thr, "回归样本量": int(r.nobs),
                      "γ1": g1, "γ1_p值": r.pvalues["IVOL"], "γ2": g2,
                      "γ2_p值": r.pvalues["IVOL_2"], "转折点": -g1 / (2 * g2),
                      "样本内IVOL最大值": dat["IVOL"].max(), "R2": r.rsquared})
sens_tab = pd.DataFrame(sens_rows)
sens_tab.to_csv(rf"{OUT}\阈值敏感性检验.csv", index=False, encoding="utf-8-sig")
print("\n=== 阈值敏感性检验 ===")
print(sens_tab.to_string(index=False))

# ---------- 7. IVOL 十分位组合（两种口径） ----------
def decile_table(dat, label):
    pct = dat.groupby("月份")["IVOL"].rank(method="first", pct=True)
    dat = dat.assign(dec=np.clip(np.ceil(pct * 10), 1, 10).astype(int))
    port = dat.groupby(["月份", "dec"])["ret_next"].mean().reset_index()
    cnt = dat.groupby(["月份", "dec"]).size().reset_index(name="nstock")
    tab = port.groupby("dec")["ret_next"].agg(月均收益="mean", 标准差="std", 月数="count").reset_index()
    tab["t值"] = tab["月均收益"] / (tab["标准差"] / np.sqrt(tab["月数"]))
    tab["平均股票数"] = cnt.groupby("dec")["nstock"].mean().values
    tab["月均收益(%)"] = tab["月均收益"] * 100
    spr = port.pivot(index="月份", columns="dec", values="ret_next")
    hl = (spr[10] - spr[1]).dropna()
    hl_t = hl.mean() / (hl.std(ddof=1) / np.sqrt(len(hl)))
    tab["口径"] = label
    return tab, {"口径": label, "D10-D1月均收益(%)": hl.mean() * 100, "t值": hl_t, "配对月数": len(hl)}


dec_r, hl_r = decile_table(data_raw.copy(), "基准口径")
dec_f, hl_f = decile_table(data_flt.copy(), "稳健口径(剔除停牌跳空)")
pd.concat([dec_r, dec_f], ignore_index=True).to_csv(
    rf"{OUT}\十分位组合表.csv", index=False, encoding="utf-8-sig")
print("\n=== IVOL 十分位组合（等权，下一月收益） ===")
for t in (dec_r, dec_f):
    print(t["口径"].iloc[0])
    print(t[["dec", "平均股票数", "月数", "月均收益(%)", "标准差", "t值"]].to_string(index=False))
print(pd.DataFrame([hl_r, hl_f]).to_string(index=False))

print("\n输出完成：IVOL_股票月_基准.csv / IVOL_股票月_剔除停牌跳空.csv / IVOL描述统计.csv / "
      "主回归结果表.csv / 主回归拟合信息.csv / 转折点分析.csv / 阈值敏感性检验.csv / 十分位组合表.csv")
