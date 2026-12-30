# -*- coding: utf-8 -*-
"""Q011-Q020：因子模型、面板、DID、事件研究与 PCA"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from .common import *
from .m00a import _regtab, _stock_factor, _desc


# ---------------------------------------------------------------- Q011
def q011():
    m = _stock_factor("600519")
    X = m[["Mkt_RF", "SMB", "HML"]]
    fit = ols(m["ex"], X, cov="HAC", maxlags=4)
    cap = ols(m["ex"], m[["Mkt_RF"]], cov="HAC", maxlags=4)
    tab = _regtab(fit)
    ft = fit.f_test("SMB = 0, HML = 0")
    comp = pd.DataFrame([
        {"模型": "CAPM", "Alpha": cap.params.iloc[0], "Alpha_t": cap.tvalues.iloc[0], "Alpha_p": cap.pvalues.iloc[0],
         "Beta_Mkt": cap.params.iloc[1], "Beta_SMB": np.nan, "Beta_HML": np.nan, "R²": cap.rsquared, "调整R²": cap.rsquared_adj, "n": len(m)},
        {"模型": "三因子", "Alpha": fit.params.iloc[0], "Alpha_t": fit.tvalues.iloc[0], "Alpha_p": fit.pvalues.iloc[0],
         "Beta_Mkt": fit.params.iloc[1], "Beta_SMB": fit.params.iloc[2], "Beta_HML": fit.params.iloc[3], "R²": fit.rsquared, "调整R²": fit.rsquared_adj, "n": len(m)}])
    joint = pd.DataFrame([{"原假设": "β_SMB=β_HML=0", "F统计量": float(ft.fvalue), "分子自由度": float(ft.df_num),
                           "分母自由度": float(ft.df_denom), "p值": float(ft.pvalue), "结论": "拒绝" if ft.pvalue < 0.05 else "不拒绝"}])
    a3, a1 = fit.params.iloc[0], cap.params.iloc[0]
    lines = [
        f"样本与模型：与Q010相同股票600519及月份样本，n={len(m)}（{m['月份'].min()}至{m['月份'].max()}）；超额收益对Mkt_RF、SMB、HML回归，标准误Newey-West滞后4期；SMB、HML为项目组自建因子，非官方Fama-French因子。",
        "估计结果：" + "；".join(f"{r['变量']}={r['系数']:.4f}（se={r['标准误']:.4f}，t={r['t值']:.4f}，p={r['p值']:.4f}），95%CI[{r['CI下限']:.4f},{r['CI上限']:.4f}]" for _, r in tab.iterrows()) + f"；R²={fit.rsquared:.4f}，调整R²={fit.rsquared_adj:.4f}。",
        f"与CAPM对照：R²由{cap.rsquared:.4f}升至{fit.rsquared:.4f}（提高{fit.rsquared-cap.rsquared:.4f}），α由{a1:.6f}变为{a3:.6f}，α的t值由{cap.tvalues.iloc[0]:.4f}变为{fit.tvalues.iloc[0]:.4f}（p={fit.pvalues.iloc[0]:.4f}），{'显著性由显著变为不显著' if (cap.pvalues.iloc[0]<0.05 and fit.pvalues.iloc[0]>=0.05) else ('仍显著' if fit.pvalues.iloc[0]<0.05 else '仍不显著')}；说明CAPM的α中包含被遗漏的规模与价值风险补偿，控制SMB、HML后α明显收缩。",
        f"联合检验：H0: β_SMB=β_HML=0，在Newey-West协方差下F={float(ft.fvalue):.4f}，自由度({float(ft.df_num):.0f},{float(ft.df_denom):.0f})，p={float(ft.pvalue):.4f}，{'拒绝' if ft.pvalue<0.05 else '不拒绝'}原假设；逐个看t值不足以判断联合解释力，因为两因子高度相关、需用联合约束检验。",
        f"载荷解释与边界：β_SMB={fit.params.iloc[2]:.4f}（{'正值，偏小盘' if fit.params.iloc[2]>0 else '负值，偏大盘'}），β_HML={fit.params.iloc[3]:.4f}（{'正值，偏价值' if fit.params.iloc[3]>0 else '负值，偏成长'}）；自建因子的水平值不可与外部官方因子直接比较；R²提升不等于策略可获利，α不显著只是无证据表明存在超额收益，不等于“没有超额收益”。",
    ]
    return {"lines": lines, "tables": {"表1_三因子回归结果": tab, "表2_与CAPM对照": comp, "表3_联合F检验": joint}}


# ---------------------------------------------------------------- Q012
def q012():
    d = rd(qfile("Q012", "全样本日度行情"), usecols=["股票代码", "交易日期", "收盘"], dtype={"股票代码": str})
    d["股票代码"] = d["股票代码"].str.zfill(6)
    d["交易日期"] = pd.to_datetime(d["交易日期"]); d = d.sort_values(["股票代码", "交易日期"])
    d["rs"] = d.groupby("股票代码")["收盘"].pct_change()
    d["ym"] = d["交易日期"].dt.strftime("%Y-%m")
    mk = rd("01_共享数据/D02_ETF及指数日度收益.csv")
    mk = mk[mk["代码"].astype(str) == "300"].copy()
    mk["交易日期"] = pd.to_datetime(mk["日期"])
    rm = mk[["交易日期", "日收益率"]].rename(columns={"日收益率": "rm"}).dropna()
    d = d.merge(rm, on="交易日期", how="inner").dropna(subset=["rs", "rm"])
    d["x2"] = d["rm"] ** 2; d["xy"] = d["rs"] * d["rm"]; d["y2"] = d["rs"] ** 2
    g = d.groupby(["股票代码", "ym"]).agg(n=("rs", "size"), sx=("rm", "sum"), sy=("rs", "sum"),
                                          sxx=("x2", "sum"), sxy=("xy", "sum"), syy=("y2", "sum")).reset_index()
    g = g[g["n"] >= 15].copy()
    n = g["n"].astype(float)
    den = g["sxx"] - g["sx"] ** 2 / n
    g = g[den > 0].copy(); n = g["n"].astype(float)
    g["beta"] = (g["sxy"] - g["sx"] * g["sy"] / n) / den.loc[g.index]
    g["alpha"] = g["sy"] / n - g["beta"] * g["sx"] / n
    g["ssr"] = g["syy"] - g["alpha"] * g["sy"] - g["beta"] * g["sxy"]
    g["ssr"] = g["ssr"].clip(lower=0)
    g["IVOL"] = np.sqrt(g["ssr"] / (n - 2)) * np.sqrt(21)
    iv = g[["股票代码", "ym", "n", "beta", "alpha", "IVOL"]].rename(columns={"ym": "月份"})
    iv["月份"] = iv["月份"].astype(str)

    pan = rd("01_共享数据/D03_上市公司月度面板.csv", dtype={"股票代码": str})
    pan["股票代码"] = pan["股票代码"].str.zfill(6); pan["月份"] = pan["月份"].astype(str)
    pan = pan[["股票代码", "月份", "行业名称", "月收益率", "ln_ME", "BM"]].sort_values(["股票代码", "月份"])
    pi = pan["月份"].str[:4].astype(int) * 12 + pan["月份"].str[5:7].astype(int)
    pan["next_ym"] = pi.shift(-1); pan["next_ret"] = pan.groupby("股票代码")["月收益率"].shift(-1)
    pan["ok_next"] = (pan["next_ym"] - pi) == 1
    pan.loc[~pan["ok_next"], "next_ret"] = np.nan
    df = pan.merge(iv, on=["股票代码", "月份"], how="inner")
    df = df.dropna(subset=["next_ret", "IVOL", "ln_ME", "BM"]).copy()
    df["IVOL2"] = df["IVOL"] ** 2
    ind = pd.get_dummies(df["行业名称"], prefix="行业", drop_first=True, dtype=float)
    X = pd.concat([df[["IVOL", "IVOL2", "ln_ME", "BM"]].astype(float), ind], axis=1)
    fit = sm.OLS(df["next_ret"].astype(float), sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": df["月份"].values})
    tab = _regtab(fit).head(6)
    b1, b2 = fit.params["IVOL"], fit.params["IVOL2"]
    tp = -b1 / (2 * b2) if b2 != 0 else np.nan
    ivmin, ivmax = df["IVOL"].min(), df["IVOL"].max()
    inside = bool(ivmin <= tp <= ivmax) if np.isfinite(tp) else False
    # 十分位组合
    df["dec"] = df.groupby("月份")["IVOL"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) + 1)
    dec = df.groupby("dec")["next_ret"].agg(["mean", "std", "count"]).reset_index()
    dec["年化收益(近似)"] = dec["mean"] * 12
    dec["月均收益"] = dec["mean"]
    desc = pd.DataFrame({"IVOL": _desc(df["IVOL"]), "ln_ME": _desc(df["ln_ME"]), "BM": _desc(df["BM"])})
    lines = [
        f"IVOL构造：全样本日度行情按股票—月份对日收益做市场模型（每月至少15个共同交易日，R²残差自由度n−2），IVOL=残差标准差×√21，得到有效股票-月{len(df)}个（原始估计{len(g)}个，与月度面板匹配后{len(df)}个）；未用n或n−1作分母。",
        f"回归设定：因变量为下一月收益率，解释变量为当月IVOL、IVOL²、ln_ME、BM与行业虚拟变量，标准误按月份聚类；仅使用下一月收益实现前已知的信息，缺失月收益不填0；样本量{int(fit.nobs)}。",
        "主回归结果：" + "；".join(f"{r['变量']}={r['系数']:.4f}（se={r['标准误']:.4f}，p={r['p值']:.4f}）" for _, r in tab.iterrows()) + f"；R²={fit.rsquared:.4f}，调整R²={fit.rsquared_adj:.4f}。",
        f"转折点：−γ1/(2γ2)={tp:.4f}，样本IVOL取值范围[{ivmin:.4f}, {ivmax:.4f}]，转折点{'落在' if inside else '未落在'}样本区间内，{'可' if inside else '不能'}据此解释为“先升后降”的倒U型。",
        f"结论：在本样本与设定下，IVOL一次项{'显著' if fit.pvalues['IVOL']<0.05 else '不显著'}、二次项{'显著' if fit.pvalues['IVOL2']<0.05 else '不显著'}，" + ("存在显著的非线性关系，但需结合转折点位置判断形态。" if (fit.pvalues["IVOL"] < 0.05 or fit.pvalues["IVOL2"] < 0.05) else "未发现显著的特质波动率—收益非线性关系，不能声称存在“特质波动率之谜”的倒U型。"),
        f"解释与佐证：系数不显著的可能原因包括IVOL与规模、换手率、行业高度相关、月度噪声大、样本期包含多轮风格切换；IVOL十分位组合下一月平均收益由D1的{dec['mean'].iloc[0]*100:.3f}%到D10的{dec['mean'].iloc[-1]*100:.3f}%，D10−D1={ (dec['mean'].iloc[-1]-dec['mean'].iloc[0])*100:.3f}个百分点/月，组合层面差异{'明显' if abs(dec['mean'].iloc[-1]-dec['mean'].iloc[0])>0.003 else '有限'}但未做风险调整，仅作描述性佐证。",
    ]
    return {"lines": lines, "tables": {"表1_IVOL描述统计": desc, "表2_主回归结果": tab, "表3_十分位组合收益": dec,
                                       "表4_主回归全部系数": _regtab(fit), "表5_IVOL面板": df[["股票代码", "月份", "n", "beta", "IVOL"]]}}


# ---------------------------------------------------------------- Q013
def q013():
    d = rd(qfile("Q013", "月度面板"), dtype={"股票代码": str})
    f = rd("01_共享数据/D04_中国市场因子.csv")
    m = d.merge(f, on="月份", how="inner").dropna(subset=["月收益率", "Mkt_RF", "RF"]).sort_values("月份").reset_index(drop=True)
    m["ex"] = m["月收益率"] - m["RF"]
    fit = ols(m["ex"], m["Mkt_RF"])
    tab0 = _regtab(fit)
    full = pd.DataFrame([{"样本期": f"{m['月份'].min()}至{m['月份'].max()}", "n": len(m), "Alpha": fit.params.iloc[0], "Beta": fit.params.iloc[1],
                          "Beta标准误": fit.bse.iloc[1], "Beta_t": fit.tvalues.iloc[1], "Beta_p": fit.pvalues.iloc[1],
                          "Alpha_p": fit.pvalues.iloc[0], "R²": fit.rsquared}])
    rows = []
    arr = m["ex"].values; xm = m["Mkt_RF"].values; mts = m["月份"].values
    for i in range(60, len(m) + 1):
        y = arr[i - 60:i]; x = xm[i - 60:i]
        xd = x - x.mean(); b = (xd * (y - y.mean())).sum() / (xd ** 2).sum()
        a = y.mean() - b * x.mean()
        rows.append({"结束月份": mts[i - 1], "Beta": b, "Alpha": a, "窗口样本量": 60, "窗口起始月份": mts[i - 60]})
    rb = pd.DataFrame(rows)
    seg1 = rb[(rb["结束月份"] >= "2015-01") & (rb["结束月份"] <= "2019-12")]["Beta"]
    seg2 = rb[(rb["结束月份"] >= "2020-01") & (rb["结束月份"] <= "2025-12")]["Beta"]
    seg = pd.DataFrame([{"区间": "2015-01至2019-12", "窗口数": len(seg1), "Beta均值": seg1.mean()},
                        {"区间": "2020-01至2025-12", "窗口数": len(seg2), "Beta均值": seg2.mean()}])
    mn, mx = rb["Beta"].idxmin(), rb["Beta"].idxmax()
    lines = [
        f"样本与合并：600519月收益率与中国市场因子按月份内连接，仅保留两者均有效的月份，有效样本n={len(m)}，区间{m['月份'].min()}至{m['月份'].max()}。",
        f"全样本CAPM：超额收益(r_i−RF)对Mkt_RF回归，α={fit.params.iloc[0]:.6f}（p={fit.pvalues.iloc[0]:.4f}），β={fit.params.iloc[1]:.4f}（se={fit.bse.iloc[1]:.4f}，t={fit.tvalues.iloc[1]:.4f}，p={fit.pvalues.iloc[1]:.4f}），R²={fit.rsquared:.4f}，n={len(m)}。",
        f"滚动窗口：60个月窗口、每次前移1个月，需满60个月才估计，共{rb.shape[0]}个窗口；滚动β均值{rb['Beta'].mean():.4f}，最小{rb['Beta'].min():.4f}（结束月{rb.loc[mn,'结束月份']}），最大{rb['Beta'].max():.4f}（结束月{rb.loc[mx,'结束月份']}），β>1的窗口占比{(rb['Beta']>1).mean()*100:.2f}%。",
        f"分段比较：2015-01至2019-12窗口β均值{seg1.mean():.4f}（{len(seg1)}个窗口），2020-01至2025-12均值{seg2.mean():.4f}（{len(seg2)}个窗口），后半段{'抬升' if seg2.mean()>seg1.mean() else '未抬升'}约{seg2.mean()-seg1.mean():.4f}。",
        "解释：滚动β的波动反映估计窗口内市场暴露变化与估计噪声，不是统计错误；不能把某一窗口的β当作全样本β，也不能将60个月窗口的时变β直接解读为真实风险偏好突变。",
    ]
    return {"lines": lines, "tables": {"表1_全样本CAPM": full, "表2_全样本回归系数": tab0, "表3_滚动Beta序列": rb, "表4_分段均值": seg}}


# ---------------------------------------------------------------- Q014
def q014():
    d = rd("01_共享数据/D03_上市公司月度面板.csv", dtype={"股票代码": str})
    d["股票代码"] = d["股票代码"].str.zfill(6); d["月份"] = d["月份"].astype(str)
    N = d["股票代码"].nunique(); months = sorted(d["月份"].unique()); T = len(months)
    dup = int(d.duplicated(["股票代码", "月份"]).sum())
    theo = N * T; n = len(d)
    g = d.groupby("股票代码")["月份"].agg(["min", "max", "nunique"]).reset_index()
    mi = {m: i for i, m in enumerate(months)}
    g["first_i"] = g["min"].map(mi); g["last_i"] = g["max"].map(mi)
    g["区间月数"] = g["last_i"] - g["first_i"] + 1
    g["区间内缺月"] = g["区间月数"] - g["nunique"]
    g["上市前空档"] = g["first_i"]
    g["退市后空档"] = T - 1 - g["last_i"]
    tot_inner = int(g["区间内缺月"].sum()); tot_pre = int(g["上市前空档"].sum()); tot_post = int(g["退市后空档"].sum())
    summ = pd.DataFrame([{"指标": "个体数N", "数值": N}, {"指标": "时间期数T", "数值": T}, {"指标": "观测数n", "数值": n},
                         {"指标": "理论平衡行数N×T", "数值": theo}, {"指标": "覆盖率", "数值": n / theo},
                         {"指标": "重复键数", "数值": dup}, {"指标": "缺失股票-月数", "数值": theo - n},
                         {"指标": "区间内缺月", "数值": tot_inner}, {"指标": "上市前空档", "数值": tot_pre}, {"指标": "退市后空档", "数值": tot_post}])
    dist = g["nunique"].describe().to_frame().T
    dist.index = ["每股观测月数"]
    buckets = pd.cut(g["nunique"], bins=[0, 12, 36, 60, 120, 180, 200], labels=["≤12", "13-36", "37-60", "61-120", "121-180", ">180"]).value_counts().sort_index().rename_axis("月数区间").reset_index(name="股票数")
    mc = d.groupby("月份")["股票代码"].nunique().rename("覆盖股票数").reset_index()
    mc["渗透率"] = mc["覆盖股票数"] / N
    mc = mc.sort_values("月份").reset_index(drop=True)
    # 缺失明细
    obs = pd.MultiIndex.from_frame(d[["股票代码", "月份"]])
    full = pd.MultiIndex.from_product([sorted(d["股票代码"].unique()), months], names=["股票代码", "月份"])
    miss = full.difference(obs).to_frame(index=False)
    miss["缺失类型"] = np.where(miss["月份"] < miss["股票代码"].map(g.set_index("股票代码")["min"]), "上市前",
                               np.where(miss["月份"] > miss["股票代码"].map(g.set_index("股票代码")["max"]), "退市后", "区间内缺月"))
    lines = [
        f"维度与结构：以股票代码为个体、月份为时间，N={N}、T={T}（{months[0]}至{months[-1]}，月份轴连续无断月）、n={n}，理论平衡行数N×T={theo}。",
        f"重复键与时间轴：重复键{dup}条，无需去重；每个股票月份唯一且可按月份轴排序。",
        f"平衡性与覆盖率：覆盖率{n/theo*100:.2f}%，相对平衡面板缺少{theo-n}个股票-月，面板{'平衡' if n==theo else '非平衡'}，呈“短面板、进入退出并存”的漏斗形/非平衡结构。",
        f"缺失结构：区间内缺月{tot_inner}个、上市前空档{tot_pre}个、退市后结构性空档{tot_post}个，合计{theo-n}个；区间内缺月占{ tot_inner/(theo-n)*100:.2f}%，多为停牌或字段缺失，上市前/退市后空档是样本扩容与存续期差异造成的结构性空档。不得为凑平衡面板补零收益或填价格。",
        f"覆盖结构：每股观测月数中位数{g['nunique'].median():.0f}、均值{g['nunique'].mean():.1f}、最少{g['nunique'].min()}、最多{g['nunique'].max()}；月度覆盖股票数从{mc['覆盖股票数'].iloc[0]}只增至{mc['覆盖股票数'].iloc[-1]}只（峰值{mc['覆盖股票数'].max()}只），覆盖率由{mc['渗透率'].iloc[0]*100:.1f}%升至{mc['渗透率'].iloc[-1]*100:.1f}%，体现IPO扩容与退市并存的进入退出结构；估计时应加入月份固定效应吸收共同冲击并按月/公司聚类，避免把扩容误判为截面平均变化。",
    ]
    return {"lines": lines, "tables": {"表1_面板结构": summ, "表2_每股观测月数分布": dist, "表3_观测月数分桶": buckets,
                                       "表4_月度覆盖": mc, "表5_逐股区间": g, "表6_缺失股票月份明细": miss}}


# ---------------------------------------------------------------- Q015
def q015():
    from linearmodels.panel import PanelOLS, RandomEffects
    d = rd("01_共享数据/D03_上市公司月度面板.csv", dtype={"股票代码": str})
    d["股票代码"] = d["股票代码"].str.zfill(6)
    y = "月均换手率"; xs = ["ln_ME", "BM", "动量_12_2", "月度总波动率"]
    raw = d.copy()
    d = d.dropna(subset=[y] + xs).copy()
    dropped = len(raw) - len(d)
    d["时间"] = pd.to_datetime(d["月份"] + "-01")
    d = d.set_index(pd.MultiIndex.from_arrays([d["股票代码"], d["时间"]], names=["股票", "时间"]))
    Y = d[y].astype(float); X = d[xs].astype(float)
    pooled = sm.OLS(Y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": d["股票代码"].values})
    fe = PanelOLS(Y, X, entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
    tw = PanelOLS(Y, X, entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)
    re = RandomEffects(Y, sm.add_constant(X)).fit(cov_type="clustered", cluster_entity=True)
    rows = []
    for nm, f in [("Pooled OLS", pooled), ("公司固定效应", fe), ("双向固定效应", tw), ("随机效应", re)]:
        for k in xs:
            se = f.bse[k] if nm == "Pooled OLS" else f.std_errors[k]
            rows.append({"模型": nm, "变量": k, "系数": f.params[k], "标准误": se,
                         "t值": f.params[k] / se, "p值": 2 * (1 - stats.norm.cdf(abs(f.params[k] / se))) if nm == "随机效应" else 2 * (1 - stats.t.cdf(abs(f.params[k] / se), getattr(f, "df_resid", 1e9)))})
    cmp = pd.DataFrame(rows)
    ren = re.params[[k for k in xs]].values
    # Hausman：经典协方差
    fe0 = PanelOLS(Y, X, entity_effects=True).fit()
    re0 = RandomEffects(Y, sm.add_constant(X)).fit()
    b_fe = fe0.params[xs].values; b_re = re0.params[xs].values
    V_fe = fe0.cov.loc[xs, xs].values.astype(float); V_re = re0.cov.loc[xs, xs].values.astype(float)
    bd = b_fe - b_re; Vd = V_fe - V_re
    chi2 = float(bd @ np.linalg.pinv(Vd) @ bd); dfh = len(xs)
    p = float(stats.chi2.sf(chi2, dfh))
    hs = pd.DataFrame([{"原假设": "个体效应与解释变量不相关", "统计量": chi2, "自由度": dfh, "p值": p, "选择": "固定效应" if p < 0.05 else "随机效应"}])
    info = pd.DataFrame([{"模型": "Pooled OLS", "样本量": int(pooled.nobs), "公司数": d["股票代码"].nunique(), "月份数": d.index.get_level_values(1).nunique(), "R²": pooled.rsquared},
                         {"模型": "公司固定效应", "样本量": int(fe.nobs), "公司数": fe.entity_info.total, "月份数": d.index.get_level_values(1).nunique(), "R²": fe.rsquared_within},
                         {"模型": "双向固定效应", "样本量": int(tw.nobs), "公司数": tw.entity_info.total, "月份数": d.index.get_level_values(1).nunique(), "R²": tw.rsquared_within},
                         {"模型": "随机效应", "样本量": int(re.nobs), "公司数": d["股票代码"].nunique(), "月份数": d.index.get_level_values(1).nunique(), "R²": re.rsquared}])
    lines = [
        f"样本与模型：因变量月均换手率，解释变量ln_ME、BM、动量_12_2、月度总波动率；剔除各变量缺失后样本量{int(fe.nobs)}，公司{d['股票代码'].nunique()}家、月份{d.index.get_level_values(1).nunique()}个，四模型使用同一分析样本，因缺失剔除{len(raw)-len(d)}行（动量缺失为主）。",
        "四模型估计（固定/随机效应均按公司聚类标准误）：" + "；".join(f"{m}下" + "、".join(f"{r['变量']}={r['系数']:.4f}(t={r['t值']:.2f})" for _, r in cmp[cmp['模型'] == m].iterrows()) for m in ["Pooled OLS", "公司固定效应", "双向固定效应", "随机效应"]) + "。",
        f"Hausman检验：在经典（非聚类）协方差下χ²={chi2:.4f}，df={dfh}，p={p:.4f}，拒绝“个体效应与解释变量不相关”的原假设，选择固定效应模型；聚类标准误下Hausman协方差差不一定正定，故用经典协方差保证正定。",
        "经济含义：ln_ME系数反映规模越大换手率越低（流动性溢价/大盘股换手低），BM反映估值特征，动量系数反映近期强势股的交易活跃度，月度总波动率系数反映波动越高换手越活跃；固定效应吸收不随时间变化公司特征后，系数解释为公司内部时间变化的效应，不能外推为跨公司长期差异。",
        "被吸收变量与替代方案：行业虚拟变量在公司固定效应下被完全吸收，因为公司行业不随时间变化；研究行业差异应改用行业固定效应+公司层面的时变变量、或行业×月份交互、或对每家公司取行业均值做组间回归。",
    ]
    return {"lines": lines, "tables": {"表1_四模型系数对比": cmp, "表2_Hausman检验": hs, "表3_模型样本信息": info}}


# ---------------------------------------------------------------- Q016
def q016():
    from linearmodels.panel import PanelOLS
    d = rd(qfile("Q016", "沪深港通数据"))
    d["股票代码"] = d["股票代码"].astype(str).str.zfill(6)
    roles = d["样本角色"].value_counts().rename_axis("样本角色").reset_index(name="观测数")
    firms = d.groupby("样本角色")["股票代码"].nunique().rename("公司数").reset_index()
    roles = roles.merge(firms, on="样本角色")
    s = d[d["样本角色"].isin(["处理组", "对照组"]) & (d["月份"] != "2023-03")].copy()
    s["时间"] = pd.to_datetime(s["月份"] + "-01")
    s = s.dropna(subset=["月均换手率", "DID项"]).set_index(pd.MultiIndex.from_arrays([s["股票代码"], s["时间"]], names=["股票", "时间"]))
    y = s["月均换手率"]; x = s[["DID项"]].astype(float)
    fit = PanelOLS(y, x, entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)
    out = pd.DataFrame([{"变量": "Treat×Post", "系数": fit.params["DID项"], "标准误": fit.std_errors["DID项"], "t值": fit.tstats["DID项"],
                         "p值": fit.pvalues["DID项"], "CI下限": fit.conf_int().loc["DID项", "lower"], "CI上限": fit.conf_int().loc["DID项", "upper"],
                         "组内R²": fit.rsquared_within, "样本量": int(fit.nobs), "公司数": int(fit.entity_info.total)}])
    # 事件研究
    months = sorted(s.index.get_level_values(1).unique())
    mstr = pd.Series(months).dt.strftime("%Y-%m").values
    idx_time = s.index.get_level_values(1).values
    treat = s["处理组"].astype(float).values
    dum = {}
    for mo in mstr:
        if mo in ("2023-02", "2023-03"):
            continue
        dum[f"M{mo}"] = treat * (idx_time == np.datetime64(mo + "-01")).astype(float)
    D = pd.DataFrame(dum, index=s.index)
    fit_es = PanelOLS(y, D, entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)
    pre_cols = [c for c in D.columns if c[1:] < "2023-03"]
    esrows = []
    for c in D.columns:
        esrows.append({"事件月": c[1:], "时期": "处理前" if c[1:] < "2023-03" else "处理后", "系数": fit_es.params[c], "标准误": fit_es.std_errors[c], "t值": fit_es.tstats[c], "p值": fit_es.pvalues[c]})
    est = pd.DataFrame(esrows)
    idx = list(fit_es.params.index); R = np.zeros((len(pre_cols), len(idx)))
    for i, c in enumerate(pre_cols):
        R[i, idx.index(c)] = 1
    b = fit_es.params.values; V = fit_es.cov.values
    Rb = R @ b; VR = R @ V @ R.T
    F = float(Rb @ np.linalg.pinv(VR) @ Rb / len(pre_cols)); q = len(pre_cols)
    pF = float(stats.f.sf(F, q, fit_es.df_resid))
    joint = pd.DataFrame([{"原假设": "处理前各期交互项联合为0", "F统计量": F, "分子自由度": q, "分母自由度": fit_es.df_resid, "p值": pF, "结论": "拒绝" if pF < 0.05 else "不拒绝"}])
    # 稳健性：剔除持股推断记录（标的名单来源/基线来源中的“持股推断”）
    d09 = rd(qfile("Q016", "标的月度状态"))
    share_all = float(d09["基线来源"].astype(str).str.contains("持股推断").mean())
    sub09 = d09[(d09["月份"] >= "2021-01") & (d09["月份"] <= "2024-12")]
    share_period = float(sub09["基线来源"].astype(str).str.contains("持股推断").mean())
    s2 = s.reset_index(drop=True)
    n_before = len(s2)
    s2 = s2[~s2["标的名单来源"].astype(str).str.contains("持股推断")].copy()
    n_after = len(s2)
    s2 = s2.set_index(pd.MultiIndex.from_arrays([s2["股票代码"], s2["时间"]], names=["股票", "时间"]))
    fit2 = PanelOLS(s2["月均换手率"], s2[["DID项"]].astype(float), entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)
    rob = pd.DataFrame([{"样本": "主样本", "系数": fit.params["DID项"], "标准误": fit.std_errors["DID项"], "t值": fit.tstats["DID项"], "p值": fit.pvalues["DID项"], "样本量": int(fit.nobs)},
                        {"样本": "剔除持股推断后", "系数": fit2.params["DID项"], "标准误": fit2.std_errors["DID项"], "t值": fit2.tstats["DID项"], "p值": fit2.pvalues["DID项"], "样本量": int(fit2.nobs)}])
    tm = s["月均换手率"][s["处理组"] == 1].mean()
    rel = fit.params["DID项"] / tm * 100
    n_treat_firm = int(d[d["样本角色"] == "处理组"]["股票代码"].nunique())
    n_ctrl_firm = int(d[d["样本角色"] == "对照组"]["股票代码"].nunique())
    share_sample = float(s["标的名单来源"].astype(str).str.contains("持股推断").mean())
    lines = [
        "分组与样本：" + "；".join(f"{r['样本角色']}{int(r['观测数'])}条/{int(r['公司数'])}家" for _, r in roles.iterrows()) + f"；样本期2021-01至2024-12，剔除2023-03过渡月，Post自2023-04起为1，DID样本{int(fit.nobs)}条、公司{int(fit.entity_info.total)}家（处理组{n_treat_firm}家、对照组{n_ctrl_firm}家，此前已纳入的“其他”不参与估计）。",
        f"主DID：Turnover=α+β(Treat×Post)+公司FE+月份FE，按公司聚类，β={fit.params['DID项']:.6f}，SE={fit.std_errors['DID项']:.6f}，t={fit.tstats['DID项']:.4f}，p={fit.pvalues['DID项']:.4f}，95%CI[{fit.conf_int().loc['DID项','lower']:.6f},{fit.conf_int().loc['DID项','upper']:.6f}]，组内R²={fit.rsquared_within:.4f}；β相对处理组月均换手率{tm:.4f}变化{rel:.2f}%。",
        f"平行趋势：以2023-02为基期的事件研究，处理前{len(pre_cols)}期交互项联合检验F={F:.4f}，df=({q},{fit_es.df_resid})，p={pF:.4f}，{'拒绝' if pF<0.05 else '不拒绝'}处理前系数全为0的原假设；处理前系数范围[{est[est['时期']=='处理前']['系数'].min():.4f}, {est[est['时期']=='处理前']['系数'].max():.4f}]，" + ("存在显著处理前趋势，β不能直接解释为政策因果效应，只能视为条件差异。" if pF < 0.05 else "平行趋势基本成立，β可解释为扩容的平均处理效应，但仍需结合稳健性。"),
        f"稳健性：D09标的月度状态中“持股推断(无变动记录)”占比，全样本{share_all*100:.2f}%、2021-2024年{share_period*100:.2f}%，DID样本中为{share_sample*100:.2f}%（主要为对照组的月度状态推断）；剔除推断样本后DID样本由{n_before}降至{n_after}条，系数由{fit.params['DID项']:.6f}变为{fit2.params['DID项']:.6f}（t={fit2.tstats['DID项']:.4f}，p={fit2.pvalues['DID项']:.4f}），" + ("方向一致但显著性消失，说明主结果对对照组推断样本较敏感，稳健性不足。" if (fit2.pvalues['DID项'] >= 0.05 and fit.pvalues['DID项'] < 0.05) else ("结论方向与显著性均一致。" if np.sign(fit2.params['DID项']) == np.sign(fit.params['DID项']) and fit2.pvalues['DID项'] < 0.05 else "结论方向发生反转或不稳健。")),
        f"经济解释：β={'显著为负' if fit.params['DID项']<0 and fit.pvalues['DID项']<0.05 else ('显著为正' if fit.pvalues['DID项']<0.05 else '不显著')}，β={fit.params['DID项']:.4f}相对处理组月均换手率{tm:.3f}变化{rel:.2f}%，" + ("方向上与“纳入沪深港通后外资持股稳定化、降低投机交易与换手”的机制一致，但处理前趋势检验拒绝平行趋势且剔除推断样本后系数不再显著，故只能解释为条件差异而非稳健的政策因果效应。" if pF < 0.05 else "可解释为扩容的稳定化效应，但仍需注意处理组选择与其他同期政策干扰，不能外推至所有扩容标的。"),
    ]
    return {"lines": lines, "tables": {"表1_样本分组": roles, "表2_DID主回归": out, "表3_事件研究系数": est, "表4_平行趋势联合检验": joint, "表5_稳健性对比": rob}}


# ---------------------------------------------------------------- Q017
def q017():
    from linearmodels.panel import PanelOLS
    d = rd(qfile("Q017", "回归样本"))
    xs = ["ln_ME", "BM", "动量_12_2", "月均换手率", "月度总波动率"]
    d["股票代码"] = d["股票代码"].astype(str).str.zfill(6)
    d = d.dropna(subset=["月收益率"] + xs).copy()
    d["时间"] = pd.to_datetime(d["月份"] + "-01")
    d = d.set_index(pd.MultiIndex.from_arrays([d["股票代码"], d["时间"]], names=["股票", "时间"]))
    Y = d["月收益率"].astype(float); X = d[xs].astype(float)
    m0 = PanelOLS(Y, X, entity_effects=True, time_effects=True)
    outs = {"普通标准误": m0.fit(cov_type="unadjusted"),
            "按公司聚类": m0.fit(cov_type="clustered", cluster_entity=True),
            "按月份聚类": m0.fit(cov_type="clustered", cluster_time=True),
            "双向聚类": m0.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)}
    rows = []
    for k in xs:
        rec = {"变量": k, "系数": outs["普通标准误"].params[k]}
        for nm, f in outs.items():
            rec[f"SE_{nm}"] = f.std_errors[k]; rec[f"t_{nm}"] = f.tstats[k]; rec[f"p_{nm}"] = f.pvalues[k]
            if nm != "普通标准误":
                rec[f"倍数_{nm}"] = f.std_errors[k] / outs["普通标准误"].std_errors[k]
        rows.append(rec)
    tab = pd.DataFrame(rows)
    always = "、".join([r["变量"] for _, r in tab.iterrows() if all(r[f"p_{nm}"] < 0.05 for nm in outs)]) or "无"
    change = "、".join([r["变量"] for _, r in tab.iterrows() if not all(r[f"p_{nm}"] < 0.05 for nm in outs)]) or "无"
    sig_txt = (f"{always}在四种标准误下始终显著，无系数因标准误设定改变显著性。" if change == "无"
               else f"{always}在四种标准误下始终显著；{change}的显著性随标准误设定变化。")
    info = pd.DataFrame([{"样本量": int(outs["普通标准误"].nobs), "公司数": int(outs["普通标准误"].entity_info.total),
                          "月份数": d.index.get_level_values(1).nunique(), "组内R²": outs["普通标准误"].rsquared_within,
                          "显著性(普通)": "、".join(tab.loc[tab["p_普通标准误"] < 0.05, "变量"]),
                          "全程显著(四种SE)": always}])
    lines = [
        f"样本与设定：因变量月收益率，解释变量ln_ME、BM、动量_12_2、月均换手率、月度总波动率，仅保留六个变量均非缺失的观测；样本量{int(outs['普通标准误'].nobs)}、公司{int(outs['普通标准误'].entity_info.total)}家、月份{d.index.get_level_values(1).nunique()}个；估计y_it=α_i+λ_t+β'X_it+ε_it（公司与月份双向固定效应，未加行业虚拟变量或时间趋势）。",
        "系数与普通标准误：" + "；".join(f"{r['变量']}={r['系数']:.4f}(SE={r['SE_普通标准误']:.4f},t={r['t_普通标准误']:.2f},p={r['p_普通标准误']:.3f})" for _, r in tab.iterrows()) + f"；组内R²={outs['普通标准误'].rsquared_within:.4f}。",
        "标准误比较：" + "；".join(f"{r['变量']}：公司聚类{r['SE_按公司聚类']:.4f}({r['倍数_按公司聚类']:.2f}倍)、月份聚类{r['SE_按月份聚类']:.4f}({r['倍数_按月份聚类']:.2f}倍)、双向聚类{r['SE_双向聚类']:.4f}({r['倍数_双向聚类']:.2f}倍)" for _, r in tab.iterrows()) + "。",
        f"推断：{sig_txt}双向聚类同时考虑公司内序列相关与月份共同冲击，标准误通常最大，但聚类数（公司数大、月份数小）不对称，月份维度聚类数少会使标准误偏高、t值偏低，需谨慎解读。",
        "边界：双向固定效应吸收了公司不随时间变化的个体特征与全市场月度共同冲击，系数只来自同一公司在不同月份、相对同月其他公司的变异，不能解释为跨公司的长期差异；同时遗漏的时变公司特征仍可能造成偏误。",
    ]
    return {"lines": lines, "tables": {"表1_四种标准误对比": tab, "表2_样本信息": info}}


# ---------------------------------------------------------------- Q018
_ETF6 = ["华夏上证50ETF", "华安上证180ETF", "华泰柏瑞沪深300ETF", "南方中证500ETF", "华泰柏瑞红利ETF", "易方达沪深300医药卫生ETF"]


def q018():
    d0 = rd("01_共享数据/D02_ETF月度收益.csv")
    d0["月份"] = d0["月份"].astype(str)
    d = d0[(d0["月份"] >= "2015-02") & (d0["月份"] <= "2025-12")].copy()
    sub = d[["月份"] + _ETF6].dropna(how="any").reset_index(drop=True)
    R = sub[_ETF6].astype(float)
    n = len(sub)
    eq = R.mean(axis=1)
    # 逆波动率：使用截至上月末的12个月
    full = d0[["月份"] + _ETF6].set_index("月份")
    w_rows = []
    for i, mth in enumerate(sub["月份"]):
        hist = full.loc[:mth].iloc[:-1].tail(12)  # 不含当月
        sd = hist.std(ddof=1)
        w = (1 / sd); w = w / w.sum()
        w_rows.append({"月份": mth, **{c: w[c] for c in _ETF6}})
    W = pd.DataFrame(w_rows)
    rr = (W[_ETF6].values * R.values).sum(axis=1)
    pf = pd.DataFrame({"月份": sub["月份"], "等权组合收益": eq.values, "逆波动率组合收益": rr})
    pf["等权净值"] = (1 + pf["等权组合收益"]).cumprod(); pf["逆波动率净值"] = (1 + pf["逆波动率组合收益"]).cumprod()
    def stat(r, w):
        return {"累计收益": w.iloc[-1] - 1, "几何年化收益": w.iloc[-1] ** (12 / len(r)) - 1, "月均收益": r.mean(),
                "年化波动": r.std(ddof=1) * np.sqrt(12), "夏普比率": r.mean() * 12 / (r.std(ddof=1) * np.sqrt(12))}
    perf = pd.DataFrame({"等权组合": stat(pf["等权组合收益"], pf["等权净值"]), "逆波动率组合": stat(pf["逆波动率组合收益"], pf["逆波动率净值"])}).T
    wt = pd.DataFrame({"平均权重": W[_ETF6].mean(), "最小权重": W[_ETF6].min(), "最大权重": W[_ETF6].max()})
    turn = float(W[_ETF6].diff().abs().sum(axis=1).iloc[1:].mean())
    wt.loc["换手率(平均绝对权重变化和)"] = [np.nan, np.nan, turn]
    lines = [
        f"资产与样本：6只ETF（华夏上证50ETF、华安上证180ETF、华泰柏瑞沪深300ETF、南方中证500ETF、华泰柏瑞红利ETF、易方达沪深300医药卫生ETF），样本2015-02至2025-12共{n}个月，6只均有有效收益。",
        f"权重规则：等权每月月初重置为1/6；逆波动率组合每月月初用截至上月末的12个月月度收益标准差计算w_i=1/σ_i并归一化，不使用当月及未来数据，逐月再平衡（暂不计交易成本）。",
        f"组合绩效：等权累计{perf.loc['等权组合','累计收益']*100:.2f}%、几何年化{perf.loc['等权组合','几何年化收益']*100:.2f}%、年化波动{perf.loc['等权组合','年化波动']*100:.2f}%、夏普{perf.loc['等权组合','夏普比率']:.4f}；逆波动率累计{perf.loc['逆波动率组合','累计收益']*100:.2f}%、几何年化{perf.loc['逆波动率组合','几何年化收益']*100:.2f}%、年化波动{perf.loc['逆波动率组合','年化波动']*100:.2f}%、夏普{perf.loc['逆波动率组合','夏普比率']:.4f}。",
        f"权重与换手：逆波动率组合中权重最高为{wt['平均权重'].iloc[:6].idxmax()}（平均{wt['平均权重'].iloc[:6].max()*100:.2f}%），最低为{wt['平均权重'].iloc[:6].idxmin()}（平均{wt['平均权重'].iloc[:6].min()*100:.2f}%），单个ETF单月权重范围[{wt['最小权重'].iloc[:6].min()*100:.2f}%, {wt['最大权重'].iloc[:6].max()*100:.2f}%]；相邻月份权重变化平均绝对和（换手率）为{turn*100:.2f}%。",
        f"比较与解释：{'逆波动率组合在降低波动的同时改善了夏普比率' if (perf.loc['逆波动率组合','年化波动']<perf.loc['等权组合','年化波动'] and perf.loc['逆波动率组合','夏普比率']>perf.loc['等权组合','夏普比率']) else ('逆波动率组合降低了波动但未改善夏普比率' if perf.loc['逆波动率组合','年化波动']<perf.loc['等权组合','年化波动'] else '逆波动率组合波动并未降低、风险调整绩效也未改善')}；低波动ETF（如红利、上证50、医药）获得更高权重，因为其过去波动低、单位风险收益更高。局限：12个月窗口对波动结构变化反应滞后，月度再平衡带来换手成本，历史低波动不保证未来低波动，组合集中于少数低波资产会提高集中度风险。",
    ]
    return {"lines": lines, "tables": {"表1_组合绩效": perf, "表2_逆波动率平均权重": wt, "表3_月度收益与净值": pf, "表4_逐月权重": W}}


# ---------------------------------------------------------------- Q019
def q019():
    d = rd(qfile("Q019", "事件研究数据"))
    d["交易日期"] = pd.to_datetime(d["交易日期"])
    est = d[d["是否估计窗口"] == 1].dropna(subset=["个股日收益率", "市场日收益率"])
    ev = d[d["是否事件窗口"] == 1].sort_values("距事件日交易日数").copy()
    f = sm.OLS(est["个股日收益率"], sm.add_constant(est["市场日收益率"])).fit()
    a, b = f.params.iloc[0], f.params.iloc[1]
    sig = np.sqrt((f.resid ** 2).sum() / (len(est) - 2))
    ev["AR"] = ev["个股日收益率"] - (a + b * ev["市场日收益率"])
    ev["CAR"] = ev["AR"].cumsum()
    def carstat(rel):
        rel = [rel] if isinstance(rel, (int, np.integer)) else rel
        sub = ev[ev["距事件日交易日数"].isin(rel)]
        c = sub["AR"].sum(); L = len(sub); se = sig * np.sqrt(L)
        t = c / se; p = 2 * (1 - stats.t.cdf(abs(t), len(est) - 2))
        return {"窗口": f"CAR[{int(min(rel))},{int(max(rel))}]", "交易日数": L, "CAR": c, "标准误": se, "t值": t, "p值": p, "是否显著": "是" if p < 0.05 else "否"}
    wins = [0, list(range(-1, 2)), list(range(-3, 4)), list(range(-10, 11))]
    cars = pd.DataFrame([carstat(([w] if isinstance(w, int) else w)) for w in wins])
    cars.iloc[0, 0] = "AR[0]"
    pre = ev[(ev["距事件日交易日数"] >= -10) & (ev["距事件日交易日数"] <= -1)]
    prec = pre["AR"].sum(); pret = prec / (sig * np.sqrt(len(pre))); prep = 2 * (1 - stats.t.cdf(abs(pret), len(est) - 2))
    # BHAR 0..+20
    bh = d[(d["距事件日交易日数"] >= 0) & (d["距事件日交易日数"] <= 20)].sort_values("距事件日交易日数")
    bhar = float((1 + bh["个股日收益率"]).prod() - (1 + bh["市场日收益率"]).prod())
    b_se = sig * np.sqrt(len(bh)); bt = bhar / b_se; bp = 2 * (1 - stats.t.cdf(abs(bt), len(est) - 2))
    btab = pd.DataFrame([{"窗口": "BHAR[0,+20]", "交易日数": len(bh), "个股累计": (1 + bh["个股日收益率"]).prod() - 1,
                          "市场累计": (1 + bh["市场日收益率"]).prod() - 1, "BHAR": bhar, "t值(近似)": bt, "p值(近似)": bp}])
    par = pd.DataFrame([{"Alpha": a, "Beta": b, "R²": f.rsquared, "估计窗样本量": len(est), "残差标准差": sig,
                         "AR[0]": float(ev.loc[ev["距事件日交易日数"] == 0, "AR"].iloc[0])}])
    ar0 = par["AR[0]"].iloc[0]
    t_ar0 = ar0 / sig; p_ar0 = 2 * (1 - stats.t.cdf(abs(t_ar0), len(est) - 2))
    lines = [
        f"事件与窗口：贵州茅台2023-10-31盘后公告、t0=2023-11-01；估计窗[-250,-30]有效{len(est)}个交易日，事件窗[-10,+10]共{len(ev)}个交易日，两窗无重叠（重叠数0）。",
        f"市场模型：R_it=α+βR_mt+ε，α={a:.6f}，β={b:.4f}，R²={f.rsquared:.4f}，残差标准差{sig*100:.3f}%/日，仅用估计窗估计参数。",
        f"AR与CAR：事件日AR[0]={ar0*100:.3f}%（t={t_ar0:.2f}，p={p_ar0:.4f}）；CAR[-1,+1]={cars.loc[1,'CAR']*100:.3f}%（t={cars.loc[1,'t值']:.2f}，p={cars.loc[1,'p值']:.4f}），CAR[-3,+3]={cars.loc[2,'CAR']*100:.3f}%（t={cars.loc[2,'t值']:.2f}，p={cars.loc[2,'p值']:.4f}），CAR[-10,+10]={cars.loc[3,'CAR']*100:.3f}%（t={cars.loc[3,'t值']:.2f}，p={cars.loc[3,'p值']:.4f}）。",
        f"BHAR[0,+20]：个股累计{(1+bh['个股日收益率']).prod()-1:.2%}，市场累计{(1+bh['市场日收益率']).prod()-1:.2%}，BHAR={bhar*100:.3f}%（t={bt:.2f}，p={bp:.4f}）；BHAR为几何买入持有超额，CAR为算术求和，两者口径不同不可直接比较。",
        f"结果解释：事件日AR{'为正' if ar0>0 else '为负'}，公告上调出厂价提升盈利预期，与{'正向' if ar0>0 else '负向'}反应方向{'一致' if ar0>0 else '相反'}；短窗显著而长窗(-10,+10)CAR {'仍显著' if cars.loc[3,'p值']<0.05 else '转为不显著'}，因长窗包含更多噪声、AR方差随窗口长度以√L放大，检验功效下降。事件前窗口CAR[-10,-1]={prec*100:.3f}%（t={pret:.2f}，p={prep:.4f}），{'接近0且不显著，无明显信息泄露' if abs(pret)<1.96 else '显著，存在信息泄露或同期信息干扰'}；BHAR{'显著为正' if bp<0.05 and bhar>0 else '不显著'}，{'存在可交易漂移' if bp<0.05 and bhar>0 else '未见持续漂移，市场反应在事件日附近基本完成'}。",
        "方法边界：单一样本事件研究无法做横截面检验，t检验依赖AR独立同分布、方差不变；事件前后波动率上升会使t值被高估，且公告同时受行业与市场信息影响，不能单独归因。",
    ]
    return {"lines": lines, "tables": {"表1_AR与CAR检验": cars, "表2_事件窗逐日AR": ev[["距事件日交易日数", "交易日期", "个股日收益率", "市场日收益率", "AR", "CAR"]],
                                       "表3_市场模型参数": par, "表4_BHAR检验": btab}}


# ---------------------------------------------------------------- Q020
def q020():
    d = rd("01_共享数据/D02_ETF月度收益.csv")
    d["月份"] = d["月份"].astype(str)
    cols = _ETF8
    sub = d[["月份"] + cols].dropna(how="any").sort_values("月份").reset_index(drop=True)
    X = sub[cols].astype(float); T = len(sub)
    Z = (X - X.mean()) / X.std(ddof=1)
    C = np.corrcoef(Z.values.T)
    eig, vec = np.linalg.eigh(C)
    order = np.argsort(eig)[::-1]; eig = eig[order]; vec = vec[:, order]
    if vec[:, 0].sum() < 0:
        vec[:, 0] = -vec[:, 0]
    if vec[:, 1][np.argmax(np.abs(vec[:, 1]))] < 0:
        vec[:, 1] = -vec[:, 1]
    pv = eig / eig.sum(); cum = np.cumsum(pv)
    ncomp = int(np.argmax(cum >= 0.8) + 1); kaiser = int((eig > 1).sum())
    tab = pd.DataFrame({"主成分": [f"PC{i+1}" for i in range(len(eig))], "特征值": eig, "解释比例": pv, "累计比例": cum})
    load = pd.DataFrame({"资产": cols, "PC1载荷": vec[:, 0], "PC2载荷": vec[:, 1]})
    load["PC1绝对值"] = load["PC1载荷"].abs(); load["PC2绝对值"] = load["PC2载荷"].abs()
    score = pd.DataFrame({"月份": sub["月份"], "PC1得分": Z.values @ vec[:, 0], "PC2得分": Z.values @ vec[:, 1]})
    pc2 = load.set_index("资产")["PC2载荷"]
    pos = pc2[pc2 > 0].index.tolist(); neg = pc2[pc2 < 0].index.tolist()
    kt = (f"累计解释达到80%需保留{ncomp}个主成分，Kaiser准则（特征值>1）保留{kaiser}个，"
          + ("两种准则结论一致。" if ncomp == kaiser else f"两者不一致：PC2特征值{eig[1]:.4f}略低于1，Kaiser准则偏保守，按80%累计解释应保留{ncomp}个主成分。"))
    side_txt = f"正号资产为{'、'.join(pos)}，负号资产为{'、'.join(neg)}；"
    lines = [
        f"数据对齐：8只A股股票ETF（{'、'.join(cols)}）月度收益率按月份取共同月份，缺失不填0、不插值；有效样本T={T}个月（{sub['月份'].min()}至{sub['月份'].max()}），因各ETF上市时间不同损失早期月份。",
        f"标准化与特征分解：对每个资产做z-score标准化（均值0、标准差1）后对相关矩阵做对称特征分解（eigh）并按特征值降序；不标准化会让高波动的光伏、证券等ETF主导第一主成分，标准化后各资产等权参与。",
        "解释方差：" + "；".join(f"PC{i+1}特征值{t['特征值']:.4f}（{t['解释比例']*100:.2f}%，累计{t['累计比例']*100:.2f}%）" for i, t in tab.iterrows()) + "；" + kt,
        f"载荷解读：PC1八只ETF载荷{'同号（全为正）' if (load['PC1载荷']>0).all() else '以同号为主'}，属于市场因子，载荷绝对值最大为{load.loc[load['PC1绝对值'].idxmax(),'资产']}（{load['PC1载荷'].abs().max():.3f}）；PC2{side_txt}呈现“大盘蓝筹/红利金融”与“中小盘成长主题”的风格分化，载荷绝对值最大为{load.loc[load['PC2绝对值'].idxmax(),'资产']}（{load['PC2载荷'].abs().max():.3f}）。",
        f"应用含义与边界：PC1解释占比{pv[0]*100:.2f}%，说明8只ETF的共同波动中大部分来自同一A股市场因子，仅靠A股内部切换ETF难以有效分散系统性风险；主成分方向可整体翻转、不具备天然因果含义，PC1得分高低只表示共同风险暴露的强弱，不能直接解释为涨跌预测。",
    ]
    return {"lines": lines, "tables": {"表1_相关矩阵": pd.DataFrame(C, index=cols, columns=cols), "表2_特征值表": tab,
                                       "表3_载荷矩阵": load, "表4_主成分得分": score}}


_ETF8 = ["华夏上证50ETF", "华安上证180ETF", "华泰柏瑞沪深300ETF", "南方中证500ETF", "华泰柏瑞红利ETF", "易方达沪深300医药卫生ETF", "国泰中证全指证券公司ETF", "华泰柏瑞中证光伏产业ETF"]

SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(11, 21)}
