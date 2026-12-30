# -*- coding: utf-8 -*-
"""Q086-Q088：事件研究"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from .common import *


def _event_data(q):
    st = rd(qfile(q, "贵州茅台日收盘价"))
    ix = rd(qfile(q, "沪深300"))
    st["日期"] = pd.to_datetime(st["日期"]); ix["日期"] = pd.to_datetime(ix["日期"])
    st = st.sort_values("日期").set_index("日期")["收盘价"].astype(float)
    ix = ix.sort_values("日期").set_index("日期")["收盘价"].astype(float)
    cal = ix.index
    rs = st.pct_change(); rm = ix.pct_change()
    d = pd.DataFrame({"rs": rs, "rm": rm}).reindex(cal)
    div = rd(qfile(q, "分红"))
    div["除权除息日"] = pd.to_datetime(div["除权除息日"])
    div = div[(div["除权除息日"] >= cal.min()) & (div["除权除息日"] <= cal.max())].sort_values("除权除息日").reset_index(drop=True)
    return d, div, cal


def _fit_event(d, pos, cal, pre=250, est_end=-11, ev_start=-5, ev_end=10):
    i0 = pos + est_end - pre + 1  # start index of estimation
    i1 = pos + est_end + 1
    if i0 < 0 or pos + ev_end >= len(cal):
        return None
    est = d.iloc[i0:i1].dropna()
    if len(est) < 200:  # 估计窗有效观测不足
        return None
    f = sm.OLS(est["rs"], sm.add_constant(est["rm"])).fit()
    a, b = f.params.iloc[0], f.params.iloc[1]
    ev_idx = range(pos + ev_start, pos + ev_end + 1)
    ev = d.iloc[list(ev_idx)]
    ar = ev["rs"] - (a + b * ev["rm"])
    rel = np.arange(ev_start, ev_end + 1)
    return {"alpha": a, "beta": b, "R2": f.rsquared, "n_est": len(est), "ar": ar.values, "rel": rel, "dates": cal[list(ev_idx)], "navail": int(ar.notna().sum())}


def q086():
    d, div, cal = _event_data("Q086")
    rows = []; car_rows = []
    for k, r in div.iterrows():
        dt = r["除权除息日"]
        pos = int(cal.searchsorted(dt))
        if pos >= len(cal) or cal[pos] != dt:
            pos = min(pos, len(cal) - 1)
        res = _fit_event(d, pos, cal, ev_start=-5, ev_end=10)
        if res is None:
            continue
        car = np.nansum(res["ar"]); rows.append({"事件日": dt.strftime("%Y-%m-%d"), "Alpha": res["alpha"], "Beta": res["beta"], "R²": res["R2"], "CAR(-5,+10)": car})
        car_rows.append({"事件日": dt.strftime("%Y-%m-%d"), **{f"AR({r_})": v for r_, v in zip(res["rel"], res["ar"])}})
    t = pd.DataFrame(rows); cars = t["CAR(-5,+10)"].values
    tt, pp = stats.ttest_1samp(cars, 0); se = cars.std(ddof=1) / np.sqrt(len(cars))
    lines = [
        f"事件日数量：{len(t)}（原始分红记录{len(div)}条，因估计窗不足剔除{len(div)-len(t)}条）",
        f"平均Beta：{t['Beta'].mean():.4f}，平均R²：{t['R²'].mean():.4f}",
        f"事件窗平均CAR：{cars.mean()*100:.3f}%（事件窗(−5,+10)，CAR标准差{cars.std(ddof=1)*100:.2f}%）",
        f"CAR的t值：{tt:.4f}，p值：{pp:.4f}（标准误{se*100:.3f}%）；在5%水平下{'显著异于零' if pp<0.05 else '不显著异于零'}",
        f"结论：除权除息事件窗内平均累计异常收益{'显著为正' if pp<0.05 and cars.mean()>0 else ('显著为负' if pp<0.05 else '不显著')}，16个交易日窗口较长、噪声较大，需结合短期窗口判断。",
    ]
    return {"lines": lines, "tables": {"表1_事件清单与参数": t, "表2_各事件AR序列": pd.DataFrame(car_rows)}}


def q087():
    d, div, cal = _event_data("Q087")
    rows = []
    for k, r in div.iterrows():
        dt = r["除权除息日"]; pos = int(cal.searchsorted(dt))
        if pos >= len(cal) or cal[pos] != dt:
            pos = min(pos, len(cal) - 1)
        res = _fit_event(d, pos, cal, ev_start=-1, ev_end=1)
        if res is None:
            continue
        car = np.nansum(res["ar"]); rows.append({"事件日": dt.strftime("%Y-%m-%d"), "Alpha": res["alpha"], "Beta": res["beta"], "R²": res["R2"],
                                               "AR(-1)": res["ar"][0], "AR(0)": res["ar"][1], "AR(+1)": res["ar"][2], "CAR(-1,+1)": car})
    t = pd.DataFrame(rows); cars = t["CAR(-1,+1)"].values
    tt, pp = stats.ttest_1samp(cars, 0); se = cars.std(ddof=1) / np.sqrt(len(cars))
    lines = [
        f"事件日数量：{len(t)}（剔除估计窗不足{len(div)-len(t)}条）",
        f"事件窗平均CAR：{cars.mean()*100:.3f}%（事件窗(−1,+1)）",
        f"CAR的标准误：{se*100:.3f}%（CAR截面标准差{cars.std(ddof=1)*100:.2f}%，n={len(cars)}）",
        f"CAR的t值：{tt:.4f}，p值：{pp:.4f}",
        f"结论：在5%水平下CAR{'显著异于零' if pp<0.05 else '不显著异于零'}，短期事件窗内除权除息未带来显著异常收益。",
    ]
    return {"lines": lines, "tables": {"表1_事件窗口CAR": t}}


def q088():
    px = rd(qfile("Q088", "30只股票日")); ix = rd(qfile("Q088", "沪深300")); div = rd(qfile("Q088", "分红"))
    px["日期"] = pd.to_datetime(px["日期"]); ix["日期"] = pd.to_datetime(ix["日期"])
    p = px.pivot_table(index="日期", columns="股票代码", values="收盘价").sort_index()
    r = p.pct_change()
    ix = ix.sort_values("日期").set_index("日期")["收盘价"].astype(float); rm = ix.pct_change()
    cal = ix.index; r = r.reindex(cal); rm = rm.reindex(cal)
    div["除权除息日"] = pd.to_datetime(div["除权除息日"]); nm = px.drop_duplicates("股票代码").set_index("股票代码")["股票名称"].to_dict()
    evs = []
    for c, g in div.groupby("股票代码"):
        g = g[(g["除权除息日"] >= cal.min()) & (g["除权除息日"] <= cal.max())].sort_values("除权除息日")
        if len(g) == 0: continue
        evs.append((c, g["除权除息日"].iloc[-1]))
    ars = []; cars = []; evrows = []
    for c, dt in evs:
        pos = int(cal.searchsorted(dt))
        if pos >= len(cal) or cal[pos] != dt:
            pos = min(pos, len(cal) - 1)
        if pos - 250 < 0 or pos + 10 >= len(cal):
            continue
        dd = pd.DataFrame({"rs": r[c].values, "rm": rm.values}, index=cal)
        res = _fit_event(dd, pos, cal, ev_start=-5, ev_end=10)
        if res is None: continue
        ar = res["ar"]; cars.append(np.nansum(ar)); ars.append(ar); evrows.append({"股票代码": c, "股票名称": nm.get(c, c), "除权除息日": dt.strftime("%Y-%m-%d"), "Beta": res["beta"], "CAR(-5,+10)": cars[-1]})
    A = np.array(ars); AAR = np.nanmean(A, axis=0); CAAR = np.nancumsum(AAR)
    cars = np.array(cars); tt = cars.mean() / (cars.std(ddof=1) / np.sqrt(len(cars))); pp = 2 * (1 - stats.t.cdf(abs(tt), len(cars) - 1))
    # time-series t on CAR using daily AR std
    t_ts = cars.mean() / (np.nanstd(A, ddof=1) * np.sqrt(len(A)) / np.sqrt(len(cars))) if False else np.nan
    t3 = pd.DataFrame({"相对日": range(-5, 11), "AAR": AAR, "CAAR": CAAR})
    t2 = pd.DataFrame([{"平均AAR": np.nanmean(A), "CAAR(-5,+10)": CAAR[-1], "CAR均值": cars.mean(), "CAR标准差": cars.std(ddof=1), "CAR_t": tt, "CAR_p": pp, "事件数": len(cars)}])
    m = pd.to_datetime(pd.DataFrame(evrows)["除权除息日"]).dt.strftime("%Y-%m")
    t3m = m.value_counts().sort_index().rename_axis("月份").reset_index(name="事件数")
    lines = [
        f"公司事件数：{len(cars)}（30只股票各取最近一次分红除权日，剔除窗口不足后）",
        f"事件窗平均AAR：{np.nanmean(A)*100:.4f}%（(−5,+10)共16个相对日平均）",
        f"事件窗CAAR：{CAAR[-1]*100:.3f}%（CAR均值{cars.mean()*100:.3f}%）",
        f"CAAR的t值：{tt:.4f}，p值：{pp:.4f}（CAR截面标准误{cars.std(ddof=1)/np.sqrt(len(cars))*100:.3f}%）",
        f"CAAR是否显著：在5%水平下{'显著异于零' if pp<0.05 else '不显著异于零'}；分红除权事件窗内平均累计异常收益{'显著为正，存在正向事件效应' if pp<0.05 and cars.mean()>0 else ('显著为负' if pp<0.05 else '不显著，未发现稳健的平均异常收益')}。",
    ]
    return {"lines": lines, "tables": {"表1_事件清单": pd.DataFrame(evrows), "表2_AAR与CAAR": t3, "表3_事件同月分布": t3m}}


SOLVERS = {f"Q{i:03d}": globals()[f"q{i:03d}"] for i in range(86, 89)}
