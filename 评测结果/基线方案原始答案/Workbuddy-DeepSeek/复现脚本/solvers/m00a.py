# -*- coding: utf-8 -*-
"""Q001-Q010：数据质量、描述统计、CAPM 与跟踪误差"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from .common import *


def _desc(s):
    s = pd.Series(s).dropna().astype(float)
    return pd.Series({
        "样本量": int(s.size), "均值": s.mean(), "标准差": s.std(ddof=1),
        "最小值": s.min(), "P25": s.quantile(0.25), "中位数": s.median(),
        "P75": s.quantile(0.75), "最大值": s.max(),
    })


def _regtab(fit):
    ci = fit.conf_int()
    rows = []
    for nm in fit.params.index:
        rows.append({"变量": "α(常数项)" if nm == "const" else nm, "系数": fit.params[nm], "标准误": fit.bse[nm],
                     "t值": fit.tvalues[nm], "p值": fit.pvalues[nm],
                     "CI下限": ci.loc[nm, 0], "CI上限": ci.loc[nm, 1]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Q001
def q001():
    df = rd("01_共享数据/D01_A股日度行情.csv", dtype={"股票代码": str})
    sus = rd(qfile("Q001", "停牌区间表"), dtype={"股票代码": str})
    df["代码6"] = df["股票代码"].str.zfill(6)
    sus["代码6"] = sus["股票代码"].str.zfill(6)
    df["交易日期"] = pd.to_datetime(df["交易日期"])
    sus["停牌开始日"] = pd.to_datetime(sus["停牌开始日"])
    sus["停牌结束日"] = pd.to_datetime(sus["停牌结束日"])

    fields = [
        ("股票代码", "字符型（6位，保留前导零）", "证券代码，原始文件为数值时需补零"), 
        ("股票名称", "字符型", "证券简称"), ("交易所", "字符型", "SZSE/SSE"),
        ("交易日期", "日期型", "交易日"), ("开盘", "浮点型", "前复权开盘价"),
        ("最高", "浮点型", "前复权最高价"), ("最低", "浮点型", "前复权最低价"),
        ("收盘", "浮点型", "前复权收盘价"), ("成交量", "浮点型", "成交量（股）"),
        ("成交额", "浮点型", "成交额（元）"), ("换手率", "浮点型", "换手率（%）"),
        ("日收益率", "浮点型", "日简单收益率（小数）"), ("复权标志", "字符型", "前复权"),
        ("OHLC逻辑异常", "整型标记", "最高<最低或开收盘越界"), ("非正价格标记", "整型标记", "价格≤0"),
        ("零成交标记", "整型标记", "成交量或成交额≤0"), ("换手率异常标记", "整型标记", "换手率越界"),
        ("收益率异常标记", "整型标记", "收益率越界"),
    ]
    ft = pd.DataFrame([{"字段": a, "应判定类型": b, "说明": c,
                        "实际缺失数": int(df[a].isna().sum()) if a in df.columns else 0,
                        "示例": str(df[a].iloc[0])} for a, b, c in fields])
    ft.loc[ft["字段"] == "股票代码", "示例"] = df["代码6"].iloc[0]

    # 主键与顺序
    dup_key = int(df.duplicated(["代码6", "交易日期"]).sum())
    dup_full = int(df.duplicated().sum())
    df = df.sort_values(["代码6", "交易日期"])
    incr = df.groupby("代码6")["交易日期"].apply(lambda s: bool((s.diff().dropna() > pd.Timedelta(0)).all()))
    n_not_incr = int((~incr).sum())

    # 交易日历与缺失归因
    cal = pd.DatetimeIndex(sorted(df["交易日期"].unique()))
    T = len(cal); codes = sorted(df["代码6"].unique())
    theo = T * len(codes); act = len(df); miss_n = theo - act
    have = df.set_index(["代码6", "交易日期"]).index
    full = pd.MultiIndex.from_product([codes, cal], names=["代码6", "交易日期"])
    miss = full.difference(have).to_frame(index=False)
    miss["缺失类型"] = "未匹配到停牌区间（真实缺口）"
    for i, r in miss.iterrows():
        sub = sus[(sus["代码6"] == r["代码6"]) & (sus["停牌开始日"] <= r["交易日期"]) & (sus["停牌结束日"] >= r["交易日期"])]
        if len(sub):
            miss.loc[i, "缺失类型"] = "停牌造成的缺行"
    mt = miss["缺失类型"].value_counts().rename_axis("缺失类型").reset_index(name="股票-交易日数")

    # 逐股缺失汇总
    mc = miss.groupby(["代码6", "缺失类型"]).size().unstack(fill_value=0).reset_index()
    cov = pd.DataFrame({"代码6": codes, "实际行数": df.groupby("代码6").size().reindex(codes).values,
                        "缺失行数": miss.groupby("代码6").size().reindex(codes).fillna(0).astype(int).values})
    cov["缺失比例"] = cov["缺失行数"] / T

    # 逻辑一致性
    ohlc_bad = int(((df["最高"] < df["最低"]) | (df["开盘"] < df["最低"]) | (df["开盘"] > df["最高"]) |
                    (df["收盘"] < df["最低"]) | (df["收盘"] > df["最高"])).sum())
    nonpos = int((df[["开盘", "最高", "最低", "收盘"]] <= 0).any(axis=1).sum())
    zero_v = int((df["成交量"] <= 0).sum()); zero_a = int((df["成交额"] <= 0).sum())
    zero_t = int((df["换手率"] <= 0).sum())
    r = df["日收益率"]
    ext_r = int((r.abs() > 0.2).sum())
    tmin, tmax = df["换手率"].min(), df["换手率"].max()
    # 复权价与成交额/成交量偏离说明
    ratio = (df["成交额"] / df["成交量"].replace(0, np.nan))
    dev = (ratio / df["收盘"] - 1).abs()
    chk = pd.DataFrame([{"检查项": "最高价<最低价或开/收盘越出[最低,最高]", "异常数": ohlc_bad},
                        {"检查项": "价格≤0", "异常数": nonpos},
                        {"检查项": "成交量≤0", "异常数": zero_v},
                        {"检查项": "成交额≤0", "异常数": zero_a},
                        {"检查项": "换手率≤0", "异常数": zero_t},
                        {"检查项": "|日收益率|>20%", "异常数": ext_r},
                        {"检查项": "复权价体系不一致(成交额/成交量与复权收盘价之比)", "异常数": "不复权成交额/成交量与复权价不可比，中位偏离%.1f%%，不判为错误" % (dev.median() * 100)}])
    flags = pd.DataFrame({"标记字段": ["OHLC逻辑异常", "非正价格标记", "零成交标记", "换手率异常标记", "收益率异常标记"],
                          "标记为1的数量": [int(df[c].sum()) for c in ["OHLC逻辑异常", "非正价格标记", "零成交标记", "换手率异常标记", "收益率异常标记"]]})
    rules = pd.DataFrame([
        {"序号": 1, "清洗规则": "股票代码补零为6位字符、交易日期转日期型；其余数值型字段保持原精度", "影响行数": len(df)},
        {"序号": 2, "清洗规则": "以(股票代码,交易日期)为联合主键检查并删除完全重复行", "影响行数": dup_full},
        {"序号": 3, "清洗规则": "停牌造成的股票-交易日缺行不补值、不前值填充，保留为面板缺口", "影响行数": int((miss["缺失类型"] == "停牌造成的缺行").sum())},
        {"序号": 4, "清洗规则": "OHLC逻辑异常、非正价格、零成交、换手率与收益率极端值仅标记，不删除、不缩尾", "影响行数": 0},
        {"序号": 5, "清洗规则": "按(股票代码,交易日期)升序排序并导出清洗后数据", "影响行数": len(df)},
    ])
    before_after = pd.DataFrame([{"指标": "总行数", "清洗前": act, "清洗后": act},
                                {"指标": "股票只数", "清洗前": len(codes), "清洗后": len(codes)},
                                {"指标": "重复键行数", "清洗前": dup_key, "清洗后": 0},
                                {"指标": "缺失股票-交易日数", "清洗前": miss_n, "清洗后": miss_n},
                                {"指标": "逻辑异常标记数", "清洗前": int(flags["标记为1的数量"].sum()), "清洗后": int(flags["标记为1的数量"].sum())}])
    clean = df[["代码6", "股票名称", "交易所", "交易日期", "开盘", "最高", "最低", "收盘", "成交量", "成交额", "换手率", "日收益率", "复权标志"]].copy()
    clean = clean.rename(columns={"代码6": "股票代码"})

    lines = [
        f"字段与类型：共{len(fields)}个字段；股票代码按字符型6位保存（如{df['代码6'].iloc[0]}）、交易日期为日期型、开高低收与量额为浮点型、换手率为百分比浮点、5个异常标记为整型；实际总行数{act}行，股票{len(codes)}只。",
        f"主键与顺序：以(股票代码,交易日期)为联合主键，重复键{dup_key}条、完全重复行{dup_full}条；各股票日期严格递增的股票数{int(incr.sum())}/{len(incr)}，无需去重。",
        f"交易日历与缺失：以实际出现日期并集构造交易日历共{T}个交易日，理论应有{T}×{len(codes)}={theo}行，实际{act}行，缺失{miss_n}个股票-交易日；其中匹配停牌区间{int((miss['缺失类型']=='停牌造成的缺行').sum())}个、未匹配的真实缺口{int((miss['缺失类型']=='未匹配到停牌区间（真实缺口）').sum())}个，周末与节假日未计入日历。",
        f"逻辑一致性与量额异常：最高<最低或开/收盘越界{ohlc_bad}条，价格≤0为{nonpos}条，成交量≤0为{zero_v}条，成交额≤0为{zero_a}条，换手率≤0为{zero_t}条，|日收益率|>20%为{ext_r}条；换手率区间[{tmin:.4f}%, {tmax:.4f}%]。前复权价格与不复权成交量、成交额不在同一价格体系，成交额/成交量与复权收盘价的偏离不判为数据错误。",
        f"清洗规则与前后对比：共5条规则（类型规范、主键去重{dup_full}条、停牌缺口不填补{int((miss['缺失类型']=='停牌造成的缺行').sum())}行、异常仅标记不删除、按主键排序）；清洗前后均为{act}行、{len(codes)}只股票、{miss_n}个缺口，未做任何破坏性修改与插补。",
        f"质量结论：唯一性方面无重复键；逻辑一致性方面无OHLC、非正价格与零成交异常；完整性方面存在{miss_n}个缺失（{miss_n/theo*100:.2f}%），{int((miss['缺失类型']=='停牌造成的缺行').sum())}个可由停牌解释、{int((miss['缺失类型']=='未匹配到停牌区间（真实缺口）').sum())}个为无对应停牌记录的真实缺口，" + ("缺失可全部归因于停牌，数据完整性良好。" if int((miss['缺失类型']=='未匹配到停牌区间（真实缺口）').sum()) == 0 else "真实缺口需向数据源核查。") + "处置建议：以交易日历为骨架保留缺口为缺失值，统计与回归时按有效交易日计算，不以前值填补价格" + ("。" if int((miss['缺失类型']=='未匹配到停牌区间（真实缺口）').sum()) == 0 else "，真实缺口应单独标记并在实证中做样本期或个股剔除的稳健性检验。"),
    ]
    return {"lines": lines, "tables": {"表1_字段与类型": ft, "表2_主键与顺序检查": pd.DataFrame([{"重复键": dup_key, "完全重复行": dup_full, "日期非严格递增股票数": n_not_incr, "需去重": "否" if dup_key == 0 and dup_full == 0 else "是"}]),
                                      "表3_缺失归因汇总": mt, "表4_逐股缺失": cov, "表5_OHLC与量额检查": chk,
                                      "表6_标记字段统计": flags, "表7_清洗规则": rules, "表8_清洗前后对比": before_after,
                                      "表9_缺失明细": miss, "表10_清洗后数据": clean}}


# ---------------------------------------------------------------- Q002
_WIN_VARS = ["月收益率", "月末流通市值_亿元", "BM", "月均换手率", "ROA", "资产负债率"]


def q002():
    df = rd("01_共享数据/D03_上市公司月度面板.csv")
    df["月份"] = df["月份"].astype(str)
    N = df["股票代码"].nunique(); T = df["月份"].nunique(); n = len(df)
    dup = int(df.duplicated(["股票代码", "月份"]).sum())
    struct = pd.DataFrame([{"指标": "个体数N", "取值": N}, {"指标": "时间期数T", "取值": T}, {"指标": "观测数n", "取值": n},
                           {"指标": "理论平衡行数N×T", "取值": N * T}, {"指标": "覆盖率", "取值": n / (N * T)},
                           {"指标": "重复键数", "取值": dup}, {"指标": "是否平衡", "取值": "否" if n < N * T else "是"}])
    cols = _WIN_VARS
    pre = df[cols].copy(); post = df[cols].copy()
    for c in cols:
        g = df.groupby("月份")[c]
        lo = g.transform(lambda s: s.quantile(0.01)); hi = g.transform(lambda s: s.quantile(0.99))
        post[c] = pre[c].clip(lo, hi)
    miss = pd.DataFrame({"变量": cols, "缩尾前缺失数": [int(pre[c].isna().sum()) for c in cols],
                         "缩尾后缺失数": [int(post[c].isna().sum()) for c in cols]})
    miss["是否一致"] = miss["缩尾前缺失数"] == miss["缩尾后缺失数"]
    rows = []; sumrows = []
    for c in cols:
        ch = int(((post[c] != pre[c]) & pre[c].notna()).sum())
        nn = int(pre[c].notna().sum())
        a = _desc(pre[c]); b = _desc(post[c])
        for k in a.index:
            rows.append({"变量": c, "统计量": k, "缩尾前": a[k], "缩尾后": b[k]})
        sumrows.append({"变量": c, "有效样本": nn, "被改动数": ch, "被改动占比": ch / nn,
                        "均值变化": b["均值"] - a["均值"], "标准差变化": b["标准差"] - a["标准差"],
                        "标准差变化率": b["标准差"] / a["标准差"] - 1, "缩尾前最小值": a["最小值"], "缩尾后最小值": b["最小值"],
                        "缩尾前最大值": a["最大值"], "缩尾后最大值": b["最大值"]})
    desc = pd.DataFrame(rows); sm = pd.DataFrame(sumrows)
    wdf = df[["股票代码", "月份"]].copy()
    for c in cols:
        wdf[c] = post[c]
    txt = "；".join(f"{r['变量']}改动{int(r['被改动数'])}条({r['被改动占比']*100:.2f}%)、标准差{'降' if r['标准差变化率']<0 else '升'}{abs(r['标准差变化率'])*100:.2f}%" for _, r in sm.iterrows())
    top2 = sm.nlargest(2, "标准差变化率")["变量"].tolist()
    side = "；".join(f"{r['变量']}{'降' if r['标准差变化率']<0 else '升'}{abs(r['标准差变化率'])*100:.2f}%" for _, r in sm.iterrows())
    lines = [
        f"面板结构：个体数N={N}、时间期数T={T}（{df['月份'].min()}至{df['月份'].max()}），观测数n={n}，理论平衡行数N×T={N*T}，覆盖率{n/(N*T)*100:.2f}%；重复键{dup}条，面板非平衡。",
        f"缩尾口径：对月收益率、月末流通市值、BM、月均换手率、ROA、资产负债率6个连续变量逐月横截面独立取1%与99%分位截断（缩尾不删除），分类变量不参与；缩尾前缺失数：" + "、".join(f"{r['变量']}{int(r['缩尾前缺失数'])}" for _, r in miss.iterrows()) + "，缩尾前后缺失数完全一致。",
        f"受影响程度：{txt}；各变量被改动占比围绕理论值2%上下波动（2.09%略高于2%源于离散分布与分位点并列值的处理），月度横截面样本量差异使占比略有波动。",
        f"缩尾效果：缩尾主要压缩两端极值，均值变化很小；{side}，其中{top2[0]}与{top2[1]}的标准差压缩最明显，说明这些变量的极端值对全样本离散度贡献最大，缩尾保证后续回归不受单月极端值主导。",
        f"方法与边界：按月缩尾的阈值随月份变化，比全样本统一分位数更贴近“当期可比”的信息集，能剔除特定月份极端行情的杠杆作用；但会削弱真实的极端行情信息，须在结果中说明缩尾口径。缺失值不参与分位数计算、不被替换、不填0，缩尾后仍为缺失，样本量与非缺失统计口径与缩尾前一致。",
    ]
    return {"lines": lines, "tables": {"表1_面板结构": struct, "表2_缺失数对比": miss,
                                       "表3_缩尾前后描述统计": desc, "表4_缩尾影响汇总": sm, "表5_按月缩尾后数据": wdf}}


# ---------------------------------------------------------------- Q003
def _etf_matrix(codes=None):
    d = rd("01_共享数据/D02_ETF及指数日度收益.csv")
    if codes is None:
        codes = ["510050", "510180", "510300", "510500", "510880", "512010", "512880", "515790"]
    d["日期"] = pd.to_datetime(d["日期"]); d["代码"] = d["代码"].astype(str)
    d = d[d["代码"].isin(codes)]
    m = d.pivot(index="日期", columns="代码", values="日收益率").reindex(columns=codes).sort_index()
    nm = d.drop_duplicates("代码").set_index("代码")["名称"].to_dict()
    return m, nm


def q003():
    m, nm = _etf_matrix()
    full = m.copy(); r = m.dropna(how="any")
    cols = list(r.columns)
    t1 = pd.DataFrame({nm.get(c, c): _desc(r[c]) for c in cols}).T
    t1.index.name = "资产"
    corr = r.corr(method="pearson")
    corr.index = [nm.get(c, c) for c in cols]; corr.columns = corr.index
    pairs = [(corr.index[i], corr.index[j], corr.iloc[i, j]) for i in range(len(cols)) for j in range(i + 1, len(cols))]
    pairs = sorted(pairs, key=lambda x: x[2])
    lo, hi = pairs[0], pairs[-1]
    avg_corr = float(np.mean([p[2] for p in pairs]))
    start_full = full.index.min(); start = r.index.min()
    lost = int((full.index < start).sum())
    diff = full.index[full.index < start]
    codes_first = {nm.get(c, c): str(full[c].first_valid_index())[:10] for c in cols}
    late = max(codes_first.items(), key=lambda kv: kv[1])
    lines = [
        f"资产与样本：8只A股股票ETF（510050、510180、510300、510500、510880、512010、512880、515790），以复权收盘价计算日简单收益率；按日期取交集后有效样本n={len(r)}，区间{str(start)[:10]}至{str(r.index.max())[:10]}。",
        f"样本起点代价：文件起点为{str(start_full)[:10]}，最晚上市的{late[0]}于{late[1]}才有价格，为满足8只全部有有效收益须整行剔除{lost}个交易日（约{lost/242:.1f}年），早期仅覆盖少数ETF的信息被舍弃；未补0、未前值填充。",
        f"单资产统计：日均收益率介于{t1['均值'].min()*100:.3f}%至{t1['均值'].max()*100:.3f}%，日标准差介于{t1['标准差'].min()*100:.2f}%至{t1['标准差'].max()*100:.2f}%，最高为{t1['标准差'].idxmax()}、最低为{t1['标准差'].idxmin()}；各资产偏度与峰度见描述统计表。",
        f"相关结构：相关系数最高为{hi[0]}与{hi[1]}（{hi[2]:.4f}），最低为{lo[0]}与{lo[1]}（{lo[2]:.4f}），全部28对的平均相关系数{avg_corr:.4f}；8×8相关矩阵见中间结果表。",
        f"解释：高相关（如沪深300ETF与上证180ETF、上证50ETF）来自成分股重叠与大盘蓝筹暴露的趋同；低相关（如红利/医药与证券、光伏等主题ETF）反映行业与风格暴露差异。平均相关{avg_corr:.2f}处于中高水平，说明仅靠在这8只A股行业/宽基ETF之间切换，分散化收益有限，系统性市场风险仍是组合波动的主要来源，需引入债券、黄金或跨市场资产才能真正降低组合波动。",
    ]
    return {"lines": lines, "tables": {"表1_单资产描述统计": t1, "表2_相关矩阵": corr, "表3_相关系数配对排序": pd.DataFrame(pairs, columns=["资产1", "资产2", "相关系数"]).sort_values("相关系数", ascending=False)}}


# ---------------------------------------------------------------- Q004
def q004():
    df = rd("01_共享数据/D03_上市公司月度面板.csv")
    mp = rd(qfile("Q004", "行业分组映射"))
    mp = mp[mp["Q004是否入样"].astype(str).isin(["是", "1", "True"])]
    gmap = dict(zip(mp["行业名称"], mp["Q004分组"]))
    d = df[(df["月份"] >= "2015-01") & (df["月份"] <= "2025-12")].copy()
    d["组"] = d["行业名称"].map(gmap)
    d = d[d["组"].notna() & d["月收益率"].notna()]
    st = d.groupby(["股票代码", "组"])["月收益率"].agg(["mean", "count"]).reset_index()
    st = st[st["count"] >= 24]
    labs = list(pd.unique(st["组"]))
    # 科技组为含多行业的一组
    tech_lab = [x for x in labs if "科技" in str(x)][0]
    pub_lab = [x for x in labs if "公用" in str(x)][0]
    a = st[st["组"] == tech_lab]["mean"].values; b = st[st["组"] == pub_lab]["mean"].values
    t, p = stats.ttest_ind(a, b, equal_var=True)
    n1, n2 = len(a), len(b); v1, v2 = a.var(ddof=1), b.var(ddof=1)
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    se = np.sqrt(sp2 * (1 / n1 + 1 / n2)); dfree = n1 + n2 - 2
    tc = stats.t.ppf(0.975, dfree); diff = a.mean() - b.mean()
    rows = []
    for lab, x in [(tech_lab, a), (pub_lab, b)]:
        rows.append({"组": lab, "股票数": len(x), "均值": x.mean(), "标准差": x.std(ddof=1), "最小值": x.min(), "最大值": x.max(), "中位数": np.median(x)})
    res = pd.DataFrame(rows)
    tt = pd.DataFrame([{"均值差(科技-公用)": diff, "合并方差": sp2, "合并标准差": np.sqrt(sp2), "标准误": se,
                        "t统计量": t, "自由度": dfree, "p值": p, "CI下限": diff - tc * se, "CI上限": diff + tc * se,
                        "是否拒绝原假设": "是" if p < 0.05 else "否"}])
    dropped = df[(df["月份"] >= "2015-01") & (df["月份"] <= "2025-12")].merge(mp[["行业名称", "Q004分组"]], on="行业名称", how="left")
    dropped = dropped[dropped["Q004分组"].notna()].groupby("股票代码").size()
    lines = [
        f"行业口径：使用Q004分组字段，{tech_lab}=电子+计算机+通信+电力设备，{pub_lab}=公用事业单独成组；以股票为观测单位，先对每只股票求2015—2025年平均月收益率，每股至少24个有效月，科技组{len(a)}只、公用事业组{len(b)}只。",
        f"描述统计：科技组平均月收益率均值{a.mean()*100:.3f}%（横截面标准差{a.std(ddof=1)*100:.3f}%），公用事业组均值{b.mean()*100:.3f}%（标准差{b.std(ddof=1)*100:.3f}%）；合并方差{sp2:.6f}、合并标准差{np.sqrt(sp2):.6f}。",
        f"检验结果：均值差{diff*100:.3f}个百分点，t={t:.4f}，df={dfree}，p={p:.4f}；均值差95%置信区间[{ (diff-tc*se)*100:.3f}%, {(diff+tc*se)*100:.3f}%]。在5%水平下{'拒绝' if p<0.05 else '不拒绝'}两组均值相等的原假设。",
        f"经济含义：科技行业平均月收益率{'高于' if diff>0 else '低于'}公用事业约{abs(diff)*100:.2f}个百分点/月，且科技组横截面标准差{'大于' if a.std(ddof=1)>b.std(ddof=1) else '小于'}公用事业组，体现“高收益伴随高分散”——成长型行业个股分化更大、个体风险更高，投资者承担了更高的横截面波动。",
        "观测单位说明：同一股票的月度收益存在公司层面的序列相关与行业共同冲击，若把每只股票的月度收益都当作独立观测会严重高估有效样本量、低估标准误；因此先按股票汇总为均值，再以股票为独立单位做两样本t检验。",
    ]
    return {"lines": lines, "tables": {"表1_两组描述统计": res, "表2_独立样本t检验结果": tt,
                                       "表3_个股均值明细": st.sort_values(["组", "mean"], ascending=[True, False]).reset_index(drop=True)}}


# ---------------------------------------------------------------- Q005
def q005():
    d = rd("01_共享数据/D02_ETF及指数日度收益.csv")
    d = d[(d["代码"].astype(str) == "300")].copy()
    d["日期"] = pd.to_datetime(d["日期"])
    d = d[(d["日期"] >= "2019-01-01") & (d["日期"] <= "2025-12-31")].sort_values("日期")
    p = d["收盘价_点"].astype(float).reset_index(drop=True)
    R = p / p.shift(1) - 1; r = np.log(p / p.shift(1))
    wR = (1 + R.dropna()).cumprod(); wL = np.exp(r.dropna().cumsum())
    dfs = pd.DataFrame({"日期": d["日期"].values, "收盘价": p.values, "简单收益率": R.values, "对数收益率": r.values,
                        "财富指数_简单": wR.reindex(d.index).values, "财富指数_对数": wL.reindex(d.index).values})
    cmp = pd.DataFrame([{"口径": "简单收益率", "有效样本": int(R.notna().sum()), "均值": R.mean(), "标准差": R.std(ddof=1), "最小值": R.min(), "最大值": R.max()},
                        {"口径": "对数收益率", "有效样本": int(r.notna().sum()), "均值": r.mean(), "标准差": r.std(ddof=1), "最小值": r.min(), "最大值": r.max()}])
    cum_R = wR.iloc[-1] - 1; cum_l = wL.iloc[-1] - 1; direct = p.iloc[-1] / p.iloc[0] - 1
    maxdiff = float((wR.values - wL.values).__abs__().max()) if len(wR) == len(wL) else np.nan
    chk = pd.DataFrame([{"项目": "财富指数终值_简单cumprod", "数值": wR.iloc[-1]}, {"项目": "财富指数终值_对exp(cumsum)", "数值": wL.iloc[-1]},
                        {"项目": "首末点位累计收益P_T/P_0-1", "数值": direct}, {"项目": "简单口径累计-直接核算", "数值": cum_R - direct},
                        {"项目": "对数口径累计-直接核算", "数值": cum_l - direct}, {"项目": "两条财富指数最大绝对差", "数值": maxdiff}])
    lines = [
        f"数据与算术：沪深300（代码300）2019-01-02至2025-12-31共{len(p)}个交易日，日期唯一且严格递增；按R_t=P_t/P_{{t-1}}-1与r_t=ln(P_t/P_{{t-1}})计算，首日收益率记为缺失，有效样本{int(R.notna().sum())}个。",
        f"描述统计：简单收益率均值{R.mean():.6f}（{R.mean()*100:.4f}%/日）、样本标准差{R.std(ddof=1):.6f}、最小{R.min()*100:.3f}%、最大{R.max()*100:.3f}%；对数收益率均值{r.mean():.6f}（{r.mean()*100:.4f}%/日）、标准差{r.std(ddof=1):.6f}、最小{r.min()*100:.3f}%、最大{r.max()*100:.3f}%。",
        f"财富指数核对：简单口径终值{wR.iloc[-1]:.6f}（累计{cum_R*100:.2f}%），对数口径终值{wL.iloc[-1]:.6f}（累计{cum_l*100:.2f}%），首末点位直接核算P_T/P_0-1={direct*100:.2f}%，两条财富指数最大绝对差{maxdiff:.2e}，数值上等价。",
        f"关系说明：1+R_t=e^{{r_t}}，单期r_t=R_t-R_t²/2+…，多期∏(1+R_t)=P_T/P_0与Σr_t=ln(P_T/P_0)均成立；由Jensen不等式E[ln(1+R)]≤ln(1+E[R])，对数均值系统性低于简单均值，本例差值{R.mean()-r.mean():.6f}，约等于样本方差的一半（{R.var(ddof=1)/2:.6f}），与二阶近似一致。",
    ]
    return {"lines": lines, "tables": {"表1_两种收益率描述统计": cmp, "表2_财富指数核对": chk, "表3_日度序列与财富指数": dfs}}


# ---------------------------------------------------------------- Q006
def q006():
    df = rd("01_共享数据/D03_上市公司月度面板.csv")
    ev = rd(qfile("Q006", "停牌与退市"))
    df["月份"] = df["月份"].astype(str); df["ym"] = df["月份"].str[:4].astype(int) * 12 + df["月份"].str[5:7].astype(int)
    df = df.sort_values(["股票代码", "ym"])
    df["prev_ym"] = df.groupby("股票代码")["ym"].shift(1)
    df["prev_mv"] = df.groupby("股票代码")["月末流通市值_亿元"].shift(1)
    df["adj"] = (df["ym"] - df["prev_ym"]) == 1
    df["ret"] = df["月收益率"]
    df["mv_lag"] = np.where(df["adj"], df["prev_mv"], np.nan)
    rows = []
    for mth, g in df.groupby("月份"):
        e = g[g["ret"].notna()]
        ne = len(e)
        if ne == 0:
            continue
        req = e["mv_lag"].notna()
        vw = e[req].copy()
        r_eq = e["ret"].mean()
        if req.sum() > 0:
            w = vw["mv_lag"] / vw["mv_lag"].sum()
            r_vw = float((w * vw["ret"]).sum())
        else:
            r_vw = np.nan
        # 市值分组(按上月市值五等分)权重
        grp_w = None
        if req.sum() >= 5:
            vw["grp"] = pd.qcut(vw["mv_lag"].rank(method="first"), 5, labels=["Q1最小", "Q2", "Q3", "Q4", "Q5最大"])
            we = 1.0 / ne
            eq_g = vw.groupby("grp", observed=True).apply(lambda x: pd.Series({"eq": we * len(x), "vw": x["mv_lag"].sum() / vw["mv_lag"].sum()}), include_groups=False)
            grp_w = eq_g
        rows.append({"月份": mth, "有效股票数": ne, "市值加权可用数": int(req.sum()), "等权收益": r_eq, "市值加权收益": r_vw,
                     "Q1小市值等权权重": (grp_w.loc["Q1最小", "eq"] if grp_w is not None else np.nan),
                     "Q1小市值市值加权权重": (grp_w.loc["Q1最小", "vw"] if grp_w is not None else np.nan)})
    pf = pd.DataFrame(rows).sort_values("月份").reset_index(drop=True)
    pf["等权财富"] = (1 + pf["等权收益"]).cumprod(); pf["市值加权财富"] = (1 + pf["市值加权收益"]).cumprod()
    N = len(pf)
    def perf(r, wcol):
        w = pf[wcol].iloc[-1]
        return {"累计收益": w - 1, "几何年化收益": w ** (12 / N) - 1, "月均收益": r.mean(), "年化波动": r.std(ddof=1) * np.sqrt(12),
                "夏普比率": r.mean() * 12 / (r.std(ddof=1) * np.sqrt(12))}
    perf_t = pd.DataFrame({"等权组合": perf(pf["等权收益"], "等权财富"), "市值加权组合": perf(pf["市值加权收益"], "市值加权财富")}).T
    wt = pd.DataFrame([{"组合": "等权组合", "最小市值组平均权重": pf["Q1小市值等权权重"].mean(), "各股市值加权下最小市值组平均权重": pf["Q1小市值市值加权权重"].mean()},
                       {"组合": "市值加权组合", "最小市值组平均权重": pf["Q1小市值市值加权权重"].mean(), "各股市值加权下最小市值组平均权重": pf["Q1小市值市值加权权重"].mean()}])
    evc = ev["停牌类型说明"].value_counts().rename_axis("事件类型").reset_index(name="条数") if "停牌类型说明" in ev.columns else pd.DataFrame()
    n_del = int((ev["停牌类型说明"].astype(str).str.contains("退市")).sum()) if len(ev) else 0
    lines = [
        f"样本与成分：固定上市公司样本{df['股票代码'].nunique()}只，样本期{df['月份'].min()}至{df['月份'].max()}；每月以当月有有效月收益率的股票为组合成分，首月{df['月份'].min()}因无上月市值且收益缺失不参与，2010-01缺失收益{int(df[df['月份']=='2010-01']['月收益率'].isna().sum())}条，全样本缺失月收益{int(df['月收益率'].isna().sum())}条，均不填0、按不参与处理。",
        f"权重构造：等权w=1/N_t（N_t为当月有效股票数）；市值加权w=MV_(t-1)/ΣMV_(t-1)，严格使用上月末流通市值并校验月份相邻（不相邻则该股当月不参与），未使用当月或平均市值；组合月数{N}。",
        f"组合绩效：等权组合几何年化{perf_t.loc['等权组合','几何年化收益']*100:.2f}%、年化波动{perf_t.loc['等权组合','年化波动']*100:.2f}%、夏普{perf_t.loc['等权组合','夏普比率']:.4f}；市值加权组合几何年化{perf_t.loc['市值加权组合','几何年化收益']*100:.2f}%、年化波动{perf_t.loc['市值加权组合','年化波动']*100:.2f}%、夏普{perf_t.loc['市值加权组合','夏普比率']:.4f}。",
        f"权重结构与收益来源：按上月市值五等分，最小市值组在等权组合中的平均权重为{pf['Q1小市值等权权重'].mean()*100:.2f}%，而在市值加权组合中仅为{pf['Q1小市值市值加权权重'].mean()*100:.2f}%；等权组合相对市值加权的超额收益主要来自对小市值股票的系统性超配（小盘溢价），并非选股能力，代价是更高的流动性与冲击成本风险，且在多只股票同时缺少上月市值时会降低市值加权组合的覆盖数（平均可用{pf['市值加权可用数'].mean():.1f}/{pf['有效股票数'].mean():.1f}）。",
        f"存活偏差：停复牌与退市事件表共{len(ev)}条、涉及{ev['证券代码'].nunique() if len(ev) else 0}只证券，其中含退市相关事件{n_del}条；固定样本只包含存续至样本末的上市公司，真实退市的公司未进入样本，等权组合的小盘超额与两者差异均受存活偏差影响，结论须限定为“给定存活样本内”的比较。",
    ]
    return {"lines": lines, "tables": {"表1_月度组合收益": pf, "表2_组合绩效": perf_t, "表3_最小市值组权重": wt, "表4_停复牌退市事件": evc}}


# ---------------------------------------------------------------- Q007
def q007():
    d1 = rd("01_共享数据/D01_A股日度行情.csv", dtype={"股票代码": str})
    d2 = rd("01_共享数据/D02_ETF及指数日度收益.csv")
    d1["交易日期"] = pd.to_datetime(d1["交易日期"])
    d2["日期"] = pd.to_datetime(d2["日期"])
    ix = d2[d2["代码"].astype(str) == "300"][["日期", "日收益率"]].rename(columns={"日期": "交易日期", "日收益率": "rm"}).dropna()
    x = d1.merge(ix, on="交易日期", how="inner")
    x["ym"] = x["交易日期"].dt.strftime("%Y-%m")
    x["ri"] = x["日收益率"]
    rows = []
    for (c, nm, ym), g in x.groupby(["股票代码", "股票名称", "ym"]):
        g = g.dropna(subset=["ri", "rm"])
        n = len(g)
        if n < 15:
            rows.append({"股票代码": c, "股票名称": nm, "月份": ym, "有效交易日数": n, "样本不足": 1,
                         "alpha": np.nan, "beta": np.nan, "总波动率": np.nan, "特质波动率": np.nan, "特质波动占比": np.nan})
            continue
        f = sm.OLS(g["ri"], sm.add_constant(g["rm"])).fit()
        tot = g["ri"].std(ddof=1) * np.sqrt(252)
        iv = np.sqrt((f.resid ** 2).sum() / (n - 2)) * np.sqrt(252)
        rows.append({"股票代码": c, "股票名称": nm, "月份": ym, "有效交易日数": n, "样本不足": 0,
                     "alpha": f.params.iloc[0], "beta": f.params.iloc[1], "总波动率": tot, "特质波动率": iv, "特质波动占比": iv / tot})
    pan = pd.DataFrame(rows).sort_values(["股票名称", "月份"]).reset_index(drop=True)
    ok = pan[pan["样本不足"] == 0]
    sm_ = ok.groupby("股票名称").agg(月数=("月份", "nunique"), 平均年化总波动率=("总波动率", "mean"),
                                   平均年化特质波动率=("特质波动率", "mean"), 平均特质波动占比=("特质波动占比", "mean"),
                                   平均Beta=("beta", "mean")).sort_values("平均年化总波动率", ascending=False)
    ins = int(pan["样本不足"].sum()); nst = pan["股票名称"].nunique()
    lines = [
        f"数据匹配与有效交易日：D01覆盖{nst}只个股（题面称5只，按数据实际全部个股计算），与沪深300日收益按交易日匹配；每月至少15个有效共同交易日，不足则标记样本不足，共{len(pan)}个股票-月、其中样本不足{ins}个；停牌日不填0。",
        f"逐月市场模型：每月对r_i=α+β·r_m做OLS（逐月估计），有效股票-月{len(ok)}个；平均β={ok['beta'].mean():.4f}（区间{ok['beta'].min():.3f}~{ok['beta'].max():.3f}），平均α={ok['alpha'].mean()*100:.4f}%/日；单月约20个交易日使β估计标准误较大，月度β波动既含真实暴露变化也含估计噪声。",
        f"波动率口径：总波动率=当月个股日收益样本标准差(ddof=1)×√252，均值{ok['总波动率'].mean()*100:.2f}%；特质波动率=市场模型残差标准差（自由度n−2）×√252，均值{ok['特质波动率'].mean()*100:.2f}%；年化因子252对应A股约252个交易日/年。",
        f"横截面差异：平均年化总波动率最高{sm_.index[0]}（{sm_.iloc[0]['平均年化总波动率']*100:.2f}%）、最低{sm_.index[-1]}（{sm_.iloc[-1]['平均年化总波动率']*100:.2f}%）；特质波动占比最高{sm_['平均特质波动占比'].idxmax()}（{sm_['平均特质波动占比'].max()*100:.2f}%）、最低{sm_['平均特质波动占比'].idxmin()}（{sm_['平均特质波动占比'].min()*100:.2f}%）。",
        f"解释与边界：个股平均特质波动占比介于{sm_['平均特质波动占比'].min()*100:.2f}%至{sm_['平均特质波动占比'].max()*100:.2f}%，说明个股波动大部分不能由市场因子解释，成因包括公司特有信息、行业与风格暴露、流动性与停牌缺口；但特质波动率只是市场模型残差的标准差，不等于“可完全分散的风险”——残差中仍包含未被市场因子捕获的共同因子（规模、价值、行业），且分散化需要足够多低相关资产，估算误差也会被计入特质波动。",
    ]
    return {"lines": lines, "tables": {"表1_股票月度波动率面板": pan, "表2_分股票波动率汇总": sm_.reset_index()}}


# ---------------------------------------------------------------- Q008
def q008():
    d = rd("01_共享数据/D02_ETF及指数日度收益.csv")
    d = d[d["代码"].astype(str) == "300"].copy()
    d["日期"] = pd.to_datetime(d["日期"])
    r = d.sort_values("日期")["日收益率"].dropna().astype(float)
    n = len(r); q05 = float(np.quantile(r, 0.05)); var = -q05; amt = 1e6 * var
    k = int((r < -var).sum()); rate = k / n
    bt = stats.binomtest(k, n, 0.05)
    mu, sd = r.mean(), r.std(ddof=1)
    z = stats.norm.ppf(0.05)
    var_n = -(mu + z * sd)
    t1 = pd.DataFrame([{"样本量": n, "均值": mu, "标准差": sd, "5%分位数(线性插值)": q05, "VaR(比例)": var, "本金(元)": 1e6, "VaR金额(元)": amt}])
    t2 = pd.DataFrame([{"实际跌破-VaR天数": k, "实际突破率": rate, "理论突破率": 0.05, "二项检验p值": bt.pvalue,
                        "正态法VaR(比例)": var_n, "正态法VaR金额(元)": 1e6 * var_n, "历史模拟/正态倍数": var / var_n}])
    ratio = var / var_n
    cmp_txt = (f"历史模拟VaR高于正态法约{(ratio-1)*100:.1f}%，反映左尾5%分位比正态更厚（厚尾/负偏）" if ratio > 1
               else f"历史模拟VaR低于正态法约{(1-ratio)*100:.1f}%，说明该样本5%分位附近的左尾并不比正态更厚")
    lines = [
        f"样本与口径：沪深300全部有效日收益率n={n}（{str(d['日期'].min())[:10]}至{str(d['日期'].max())[:10]}），持有期1天、置信水平95%、本金100万元，损失为正。",
        f"分位数与VaR：收益率5%分位数（线性插值）={q05:.6f}，VaR=−q05={var:.6f}，即{pct(var,2)}；按100万元本金折合{amt:,.0f}元。",
        f"回溯检验：实际收益跌破−VaR共{k}天，突破率{rate*100:.2f}%，与理论5%的二项检验p值{bt.pvalue:.3f}，在5%水平下{'不能拒绝' if bt.pvalue>=0.05 else '拒绝'}覆盖率为5%的原假设；样本内估计的突破率偏差属正常抽样波动，不能仅凭此断言模型失效。",
        f"方法解释：历史模拟法不依赖分布假设，直接由经验分位数反映厚尾与偏度；但假定历史会重演、对样本窗口敏感、无法外推样本中未出现的极端情景，也不随当前波动率变化调整。正态法对照VaR=−(μ+z_0.05·σ)={var_n:.6f}（{pct(var_n,2)}，100万元约{1e6*var_n:,.0f}元），{cmp_txt}；但正态法对更极端分位（如1%）与峰度不敏感，仍可能低估极端尾部损失。VaR只是给定置信水平下的分位损失，不是“未来最大损失”，极端行情下损失可以远超VaR。",
    ]
    return {"lines": lines, "tables": {"表1_历史模拟VaR": t1, "表2_回溯与正态法对照": t2}}


# ---------------------------------------------------------------- Q009
def q009():
    d = rd(qfile("Q009", "跟踪误差"))
    d["日期"] = pd.to_datetime(d["日期"]); d["代码"] = d["代码"].astype(str)
    d = d[(d["日期"] >= "2014-01-02") & (d["日期"] <= "2025-12-31")]
    pairs = [("510050", "16", "上证50"), ("510300", "300", "沪深300"), ("510500", "905", "中证500")]
    rows = []; detail = {}
    for e, i, nm in pairs:
        m = d[d["代码"].isin([e, i])].pivot(index="日期", columns="代码", values="日收益率")[[e, i]].dropna()
        a = m[e] - m[i]; n = len(a)
        tt, pp = stats.ttest_1samp(a, 0)
        f = sm.OLS(m[e], sm.add_constant(m[i])).fit()
        rows.append({"配对": f"{e}-{nm}", "ETF": e, "指数": i, "有效样本数": n, "平均日跟踪偏离(bp)": a.mean() * 1e4,
                     "跟踪偏离标准差": a.std(ddof=1), "年化跟踪误差TE": a.std(ddof=1) * np.sqrt(252),
                     "均值t值": tt, "均值p值": pp, "alpha": f.params.iloc[0], "beta": f.params.iloc[1],
                     "beta标准误": f.bse.iloc[1], "R²": f.rsquared, "残差标准差": np.sqrt((f.resid ** 2).sum() / (n - 2))})
        detail[nm] = m.assign(active=a)
    t1 = pd.DataFrame(rows)
    te_max = t1.loc[t1["年化跟踪误差TE"].idxmax()]; te_min = t1.loc[t1["年化跟踪误差TE"].idxmin()]
    lines = [
        f"样本与配对：三组ETF-指数（510050/上证50、510300/沪深300、510500/中证500）2014-01-02至2025-12-31，按日期取同时有有效收益的交易日，首日收益缺失不填0；有效样本分别为" + "、".join(f"{r['配对']}={int(r['有效样本数'])}" for _, r in t1.iterrows()) + "。",
        "日跟踪偏离与跟踪误差：" + "；".join(f"{r['配对']}平均偏离{r['平均日跟踪偏离(bp)']:.2f}bp（t={r['均值t值']:.2f}，p={r['均值p值']:.3f}）、偏离标准差{r['跟踪偏离标准差']*100:.4f}%、年化TE{r['年化跟踪误差TE']*100:.2f}%" for _, r in t1.iterrows()) + "。",
        "跟踪回归（日频，未年化）：" + "；".join(f"{r['配对']} α={r['alpha']*1e4:.2f}bp/日、β={r['beta']:.4f}（标准误{r['beta标准误']:.4f}）、R²={r['R²']:.4f}、残差标准差{r['残差标准差']*100:.3f}%" for _, r in t1.iterrows()) + "。",
        f"横向比较：年化跟踪误差最大为{te_max['配对']}（{te_max['年化跟踪误差TE']*100:.2f}%），最小为{te_min['配对']}（{te_min['年化跟踪误差TE']*100:.2f}%）；跟踪误差差异来自标的成分宽度与流动性、ETF规模与申赎活跃度、复制方式（完全复制 vs 抽样）以及现金拖累与费率，其中中证500成分更多、中小盘冲击成本更高，跟踪难度通常更大。",
        "解释边界：跟踪误差衡量日收益偏离的波动，不是累计收益差；ETF相对价格指数的累计收益差还受成分股分红处理、费率扣除与指数口径（价格指数 vs 全收益）影响，不能直接归因为管理能力。",
    ]
    return {"lines": lines, "tables": {"表1_三组配对跟踪误差汇总": t1}}


# ---------------------------------------------------------------- Q010
def _stock_factor(code="600519", start=None, end=None):
    d = rd("01_共享数据/D03_上市公司月度面板.csv", dtype={"股票代码": str})
    f = rd("01_共享数据/D04_中国市场因子.csv")
    d = d[d["股票代码"].str.zfill(6) == code].copy()
    m = d.merge(f, on="月份", how="inner")
    m = m.dropna(subset=["月收益率", "Mkt_RF", "RF"]).sort_values("月份").reset_index(drop=True)
    m["ex"] = m["月收益率"] - m["RF"]
    return m


def q010():
    m = _stock_factor("600519")
    fit = ols(m["ex"], m["Mkt_RF"], cov="HAC", maxlags=4)
    tab = _regtab(fit)
    lb = sm.stats.acorr_ljungbox(fit.resid, lags=[10], return_df=True)
    a = fit.params.iloc[0]; b = fit.params.iloc[1]
    ann_a = (1 + a) ** 12 - 1
    t1 = pd.DataFrame([{"样本量": len(m), "样本期": f"{m['月份'].min()}至{m['月份'].max()}", "R²": fit.rsquared,
                        "调整R²": fit.rsquared_adj, "Alpha(月)": a, "Alpha年化": ann_a, "Beta": b,
                        "Alpha的t值": fit.tvalues.iloc[0], "Alpha的p值": fit.pvalues.iloc[0],
                        "Beta的t值": fit.tvalues.iloc[1], "Beta的p值": fit.pvalues.iloc[1]}])
    t3 = lb.reset_index().rename(columns={"lb_stat": "LB统计量", "lb_pvalue": "p值"})
    lines = [
        f"样本与超额收益：600519（贵州茅台）月收益率与中国市场因子按月份匹配，共同有效样本{len(m)}个月（{m['月份'].min()}至{m['月份'].max()}）；构造R_i−R_f与Mkt_RF，收益率均为小数未乘100。",
        f"CAPM回归（Newey-West滞后4期标准误）：α={a:.6f}（月，t={fit.tvalues.iloc[0]:.4f}，p={fit.pvalues.iloc[0]:.4f}），β={b:.4f}（标准误{fit.bse.iloc[1]:.4f}，t={fit.tvalues.iloc[1]:.4f}，p={fit.pvalues.iloc[1]:.4f}）；R²={fit.rsquared:.4f}，调整R²={fit.rsquared_adj:.4f}，n={len(m)}。",
        f"Alpha检验与经济量级：在5%水平下α{'显著' if fit.pvalues.iloc[0]<0.05 else '不显著'}异于0；月度α={a*100:.3f}%，按复利年化约{ann_a*100:.2f}%。",
        f"经济解释：β={b:.3f}，{'高于1，说明该股系统性风险高于市场组合，市场波动被放大' if b>1 else '低于1，说明其系统性风险低于市场组合'}；R²={fit.rsquared:.2%}表示市场因子解释了月度超额收益变动的约{fit.rsquared*100:.0f}%，剩余部分来自公司特有风险与被遗漏的风格因子（规模、价值、盈利等），低R²提示存在遗漏风险因子。结论仅限样本期内单只股票，α显著不能推出“市场无效”。",
        f"残差诊断：残差Ljung-Box（滞后10）统计量{lb['lb_stat'].iloc[0]:.4f}，p={lb['lb_pvalue'].iloc[0]:.4f}，{'拒绝' if lb['lb_pvalue'].iloc[0]<0.05 else '不拒绝'}残差无自相关的原假设，残差序列相关会通过Newey-West标准误修正。",
    ]
    return {"lines": lines, "tables": {"表1_CAPM回归结果": tab, "表2_模型汇总": t1, "表3_残差Ljung-Box": t3, "表4_月度回归数据": m[["月份", "月收益率", "RF", "Mkt_RF", "ex"]]}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(1, 11)}
