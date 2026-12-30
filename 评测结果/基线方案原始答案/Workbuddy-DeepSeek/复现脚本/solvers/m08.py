# -*- coding: utf-8 -*-
"""Q081-Q085：资产定价与面板模型"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from linearmodels.panel import PanelOLS, RandomEffects, PooledOLS
from .common import *


def q081():
    etf = rd(qfile("Q081", "ETF")); etf["日期"] = pd.to_datetime(etf["日期"])
    idx = rd(qfile("Q081", "沪深300")); idx["日期"] = pd.to_datetime(idx["日期"])
    tr = rd(qfile("Q081", "国债")); tr["日期"] = pd.to_datetime(tr["日期"])
    p = etf.pivot_table(index="日期", columns="基金简称", values="收盘价").sort_index()
    rm = idx.sort_values("日期").set_index("日期")["收盘价"].astype(float).pct_change()
    rf = tr.set_index("日期")["收益率_1年"].astype(float) / 100 / 242
    rows = []
    for c in p.columns:
        ri = p[c].pct_change()
        d = pd.concat([ri.rename("ri"), rm.rename("rm"), rf.rename("rf")], axis=1).dropna()
        f = sm.OLS(d["ri"] - d["rf"], sm.add_constant(d["rm"] - d["rf"])).fit()
        a, b = f.params.iloc[0], f.params.iloc[1]
        rows.append({"ETF": c, "Alpha(日)": a, "Alpha_t": f.tvalues.iloc[0], "Alpha_p": f.pvalues.iloc[0],
                     "Beta": b, "Beta_t": f.tvalues.iloc[1], "R²": f.rsquared, "年化Alpha": a * 242, "N": int(f.nobs)})
    t1 = pd.DataFrame(rows)
    lines = []
    for _, x in t1.iterrows():
        lines.append(f"{x['ETF']}：Alpha={x['Alpha(日)']:.6f}（年化{x['年化Alpha']*100:.2f}%），p值={x['Alpha_p']:.4f}；Beta={x['Beta']:.4f}，R²={x['R²']:.4f}")
    lines.append("超额收益比较结论：在5%水平下，" + "；".join(f"{x['ETF']}的Alpha{'显著' if x['Alpha_p']<0.05 else '不显著'}（p={x['Alpha_p']:.4f}）" for _, x in t1.iterrows()) + "；Alpha为正且显著表示跑赢CAPM基准，但不显著时不能断言具备超额收益能力。")
    return {"lines": lines, "tables": {"表1_Jensen_Alpha检验": t1}}


def q082():
    df = rd(qfile("Q082")); df["月份"] = df["月份"].astype(str); df = df.sort_values(["股票代码", "月份"])
    df["月收益率"] = df.groupby("股票代码")["收盘价"].pct_change()
    df["流通市值"] = df["收盘价"] * df["流通股本_股"]
    rows = []
    for m, g in df.dropna(subset=["月收益率"]).groupby("月份"):
        med = g["流通市值"].median()
        small = g[g["流通市值"] <= med]; big = g[g["流通市值"] > med]
        rows.append({"月份": m, "小市值组股票数": len(small), "大市值组股票数": len(big),
                     "小市值组收益": small["月收益率"].mean(), "大市值组收益": big["月收益率"].mean(),
                     "SMB": small["月收益率"].mean() - big["月收益率"].mean()})
    t = pd.DataFrame(rows); s = t["SMB"]
    tt, pp = stats.ttest_1samp(s, 0)
    lines = [
        f"SMB月度均值：{s.mean()*100:.4f}%",
        f"SMB月度标准差：{s.std(ddof=1)*100:.4f}%",
        f"SMB年化收益：{s.mean()*12*100:.2f}%（月均×12；年化波动{s.std(ddof=1)*np.sqrt(12)*100:.2f}%）",
        f"SMB均值t值：{tt:.4f}，p值：{pp:.4f}（{'显著' if pp<0.05 else '不显著'}异于零）；正收益月份占比{(s>0).mean()*100:.2f}%，有效月份{len(s)}个，月均分组股票数约{int(t['小市值组股票数'].mean())}只。",
    ]
    return {"lines": lines, "tables": {"表1_SMB月度序列": t, "表2_SMB统计": pd.DataFrame([{"均值": s.mean(), "标准差": s.std(ddof=1), "年化收益": s.mean() * 12, "t值": tt, "p值": pp, "正收益月份占比": (s > 0).mean()}])}}


def q083():
    df = rd(qfile("Q083", "30只")); df["日期"] = pd.to_datetime(df["日期"])
    idx = rd(qfile("Q083", "沪深300")); idx["日期"] = pd.to_datetime(idx["日期"])
    nm = df.drop_duplicates("股票代码").set_index("股票代码")["股票名称"].to_dict()
    p = df.pivot_table(index="日期", columns="股票代码", values="收盘价").sort_index()
    r = p.pct_change()
    rm = idx.sort_values("日期").set_index("日期")["收盘价"].astype(float).pct_change()
    rows = []
    for c in r.columns:
        d = pd.concat([r[c].rename("ri"), rm.rename("rm")], axis=1).dropna()
        f = sm.OLS(d["ri"], sm.add_constant(d["rm"])).fit()
        rows.append({"股票代码": c, "股票名称": nm[c], "Beta": f.params["rm"], "Beta_t": f.tvalues["rm"], "R²": f.rsquared})
    b = pd.DataFrame(rows).sort_values("Beta").reset_index(drop=True)
    b["分组"] = pd.qcut(b["Beta"].rank(method="first"), 3, labels=["低Beta组", "中Beta组", "高Beta组"])
    # monthly compound returns
    rr = (1 + r).resample("ME").prod() - 1
    gm = {}
    for gname, g in b.groupby("分组", observed=False):
        rets = rr[g["股票代码"]].mean(axis=1)
        gm[gname] = rets
    gm = pd.DataFrame(gm)
    grp_stats = []
    for gname, g in b.groupby("分组", observed=False):
        grp_stats.append({"分组": gname, "股票数": len(g), "Beta下限": g["Beta"].min(), "Beta上限": g["Beta"].max(),
                          "平均Beta": g["Beta"].mean(), "月均收益": gm[gname].mean(), "收益标准差": gm[gname].std(ddof=1)})
    gs = pd.DataFrame(grp_stats)
    diff = gm["高Beta组"] - gm["低Beta组"]; td, pd_ = stats.ttest_1samp(diff, 0)
    # cross-sectional CAPM regression: avg monthly stock return on beta
    avgret = rr.mean(axis=0).rename("mean_ret")
    x = b.set_index("股票代码").join(avgret)
    cf = sm.OLS(x["mean_ret"] * 100, sm.add_constant(x["Beta"])).fit()
    lines = [
        "三组Beta范围：" + "；".join(f"{r['分组']} [{r['Beta下限']:.3f}, {r['Beta上限']:.3f}]（均值{r['平均Beta']:.3f}）" for _, r in gs.iterrows()),
        "三组的月均收益：" + "；".join(f"{r['分组']} {r['月均收益']*100:.3f}%" for _, r in gs.iterrows()),
        f"高低Beta组收益差（高−低）：{diff.mean()*100:.3f}%/月（年化{diff.mean()*12*100:.2f}%），t值{td:.3f}，p值{pd_:.3f}",
        f"CAPM横截面Beta系数：{cf.params['Beta']:.4f}（%月收益/Beta），t值{cf.tvalues['Beta']:.4f}，p值{cf.pvalues['Beta']:.4f}；在5%水平下{'显著为正，支持高风险高收益' if cf.pvalues['Beta']<0.05 and cf.params['Beta']>0 else '不显著或方向不符，CAPM横截面预测在本样本中未获支持'}。",
    ]
    return {"lines": lines, "tables": {"表1_个股Beta估计": b, "表2_分组统计": gs, "表3_高低组差检验": pd.DataFrame([{"收益差": diff.mean(), "t值": td, "p值": pd_, "横截面Beta系数": cf.params["Beta"], "横截面p值": cf.pvalues["Beta"]}])}}


def _factors_084(df, hs):
    df = df.copy(); df["月份"] = df["月份"].astype(str); df = df.sort_values(["股票代码", "月份"])
    df["月收益率"] = df.groupby("股票代码")["收盘价"].pct_change()
    df["流通市值"] = df["收盘价"] * df["流通股本_股"]
    rows = []
    for m, g in df.dropna(subset=["月收益率", "换手率_小数"]).groupby("月份"):
        med = g["流通市值"].median(); tmed = g["换手率_小数"].median()
        small = g[g["流通市值"] <= med]["月收益率"].mean(); big = g[g["流通市值"] > med]["月收益率"].mean()
        hi = g[g["换手率_小数"] > tmed]["月收益率"].mean(); lo = g[g["换手率_小数"] <= tmed]["月收益率"].mean()
        rows.append({"月份": m, "SMB": small - big, "换手率因子": hi - lo})
    f = pd.DataFrame(rows)
    h = hs.copy(); h["月份"] = h["月份"].astype(str); h = h.sort_values("月份")
    h["市场因子"] = h["收盘价"].astype(float).pct_change()
    out = h[["月份", "市场因子"]].merge(f, on="月份").dropna()
    return out


def q084():
    df = rd(qfile("Q084")); hs = rd(qfile("Q084", "沪深300"))
    f = _factors_084(df, hs)
    cols = ["市场因子", "SMB", "换手率因子"]
    cor = f[cols].corr()
    vif = {}
    for c in cols:
        aux = sm.OLS(f[c], sm.add_constant(f[[x for x in cols if x != c]])).fit()
        vif[c] = {"R²": aux.rsquared, "VIF": 1 / (1 - aux.rsquared)}
    t2 = pd.DataFrame(vif).T
    lines = [
        f"市场因子与规模因子相关系数：{cor.loc['市场因子','SMB']:.4f}",
        f"市场因子与换手率因子相关系数：{cor.loc['市场因子','换手率因子']:.4f}",
        f"规模因子与换手率因子相关系数：{cor.loc['SMB','换手率因子']:.4f}",
        "三个因子的VIF：" + "；".join(f"{c} {v['VIF']:.4f}（辅助回归R²={v['R²']:.4f}）" for c, v in vif.items()),
        f"共线性结论：最大VIF={max(v['VIF'] for v in vif.values()):.2f}（{'远低于10' if max(v['VIF'] for v in vif.values())<10 else '超过10'}），三因子间相关{'较弱' if cor.values[np.triu_indices(3,1)].max()<0.5 else '中等偏强'}，多重共线性风险{'可控，可同时进入回归' if max(v['VIF'] for v in vif.values())<10 else '较高，需降维或正交化'}。",
    ]
    return {"lines": lines, "tables": {"表1_因子相关系数": cor, "表2_VIF": t2, "表3_因子月度序列": f}}


def q085():
    df = rd(qfile("Q085", "30只")); df["月份"] = df["月份"].astype(str); df = df.sort_values(["股票代码", "月份"])
    df["月收益率"] = df.groupby("股票代码")["收盘价"].pct_change()
    df["ln_float"] = np.log(df["收盘价"] * df["流通股本_股"])  # 流通市值(亿元)的自然对数
    df["ln_ME"] = df["ln_float"]
    hs = rd(qfile("Q085", "沪深300")); hs["月份"] = hs["月份"].astype(str); hs = hs.sort_values("月份")
    hs["市场收益率"] = hs["收盘价"].astype(float).pct_change()
    tr = rd(qfile("Q085", "国债")); tr["日期"] = pd.to_datetime(tr["日期"]); tr["月份"] = tr["日期"].dt.strftime("%Y-%m")
    rf = tr.groupby("月份")["收益率_1年"].mean() / 100 / 12
    d = df.merge(hs[["月份", "市场收益率"]], on="月份").merge(rf.rename("RF").reset_index(), on="月份")
    d["excess_mkt"] = d["市场收益率"] - d["RF"]
    d = d.dropna(subset=["换手率_小数", "ln_float", "excess_mkt", "月收益率"])
    d = d[d.groupby("股票代码")["换手率_小数"].transform("size") >= 60].copy()
    d["时间"] = pd.to_datetime(d["月份"] + "-01")
    d = d.set_index(["股票代码", "时间"])
    y = d["换手率_小数"]; X = sm.add_constant(d[["ln_float", "excess_mkt", "月收益率"]])
    pooled = PooledOLS(y, X).fit(cov_type="clustered", cluster_entity=True)
    fe = PanelOLS(y, X, entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
    fe_cls = PanelOLS(y, X, entity_effects=True).fit()
    re = RandomEffects(y, X).fit()
    tw = PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    # Hausman FE vs RE classic covariance
    b_fe = fe_cls.params.drop("const"); b_re = re.params.drop("const")
    vdiff = fe_cls.cov.drop("const").drop(columns="const") - re.cov.drop("const").drop(columns="const")
    chi2 = float((b_fe - b_re).values @ np.linalg.pinv(vdiff.values) @ (b_fe - b_re).values)
    dfh = len(b_fe); ph = 1 - stats.chi2.cdf(chi2, dfh)
    rows = []
    for nm, fit in [("混合OLS", pooled), ("个体固定效应", fe), ("随机效应", re), ("双向固定效应", tw)]:
        for v in ["ln_float", "excess_mkt", "月收益率"]:
            rows.append({"模型": nm, "变量": v, "系数": fit.params.get(v, np.nan), "标准误": fit.std_errors.get(v, np.nan), "t值": fit.tstats.get(v, np.nan), "p值": fit.pvalues.get(v, np.nan)})
    t1 = pd.DataFrame(rows)
    t4 = pd.DataFrame({"固定效应_系数": b_fe, "固定效应_经典SE": fe_cls.std_errors.drop("const").values,
                       "聚类稳健SE": fe.std_errors.drop("const").values, "聚类稳健t": fe.tstats.drop("const").values,
                       "聚类稳健p": fe.pvalues.drop("const").values}, index=b_fe.index)
    lines = [
        f"Hausman统计量：{chi2:.4f}，自由度：{dfh}，p值：{ph:.4f}",
        "固定效应模型主要系数：" + "；".join(f"{k} {fe.params[k]:.4f}（se={fe.std_errors[k]:.4f}）" for k in ["ln_float", "excess_mkt", "月收益率"]),
        "按个股聚类的稳健t值：" + "；".join(f"{k} t={fe.tstats[k]:.4f}（p={fe.pvalues[k]:.4f}）" for k in ["ln_float", "excess_mkt", "月收益率"]),
        f"固定效应与随机效应选择结论：Hausman检验p值{ph:.4f}，在5%水平下{'拒绝' if ph<0.05 else '不能拒绝'}随机效应（个体效应与解释变量不相关）原假设，应选择{'固定效应模型' if ph<0.05 else '随机效应模型'}；样本量N={int(fe.nobs)}，个股数{fe.entity_info.total}。",
    ]
    return {"lines": lines, "tables": {"表1_四模型系数对比": t1, "表2_Hausman检验": pd.DataFrame([{"统计量": chi2, "自由度": dfh, "p值": ph}]), "表3_固定效应聚类对照": t4}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(81, 86)}
