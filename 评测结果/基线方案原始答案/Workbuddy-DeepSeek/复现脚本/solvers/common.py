# -*- coding: utf-8 -*-
"""公共工具：路径、读取、统计与导出。"""
import os, sys, json, math
import numpy as np
import pandas as pd
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORK = os.path.dirname(_HERE)
_WS = os.path.dirname(_WORK)
ROOT = os.environ.get("FDATA_DIR") or os.path.join(_WS, "数据交付包", "金融计量AI_Agent_100道评测题_数据交付包")
OUT = os.environ.get("FANSWER_OUT") or os.path.join(_WORK, "out", "作答结果")


def rd(rel, **kw):
    """读取数据包内相对路径的 CSV（utf-8-sig）。"""
    return pd.read_csv(os.path.join(ROOT, rel), encoding="utf-8-sig", **kw)


def qdir(q):
    """返回题目数据目录的相对路径（如 02_题目数据/Q031_...）。"""
    base = os.path.join(ROOT, "02_题目数据")
    for d in os.listdir(base):
        if d.startswith(q + "_"):
            return "02_题目数据/" + d
            break
    raise FileNotFoundError(q)


def qfile(q, keyword=None):
    """按题号和文件名关键字定位题目目录内的 CSV 相对路径。"""
    d = os.path.join(ROOT, qdir(q))
    fs = sorted(f for f in os.listdir(d) if f.endswith(".csv"))
    if keyword is None:
        return qdir(q) + "/" + fs[0]
    for f in fs:
        if keyword in f:
            return qdir(q) + "/" + f
    return qdir(q) + "/" + fs[0]


def sharpe_etc(r, rf=0.0, factor=242):
    r = pd.Series(r).dropna()
    cum = (1 + r).prod() - 1
    n = len(r)
    ann_ret = (1 + cum) ** (factor / n) - 1
    ann_vol = r.std(ddof=1) * math.sqrt(factor)
    return dict(n=n, cum=cum, ann_ret=ann_ret, ann_vol=ann_vol,
                sharpe=(r.mean() * factor - rf) / ann_vol)


def max_drawdown(price):
    p = pd.Series(price).astype(float).reset_index(drop=True)
    nav = p / p.iloc[0]
    peak = nav.cummax()
    dd = nav / peak - 1
    i = dd.idxmin()
    peak_date_idx = nav.iloc[:i + 1].idxmax()
    return dict(mdd=float(dd.min()), trough_i=int(i), peak_i=int(peak_date_idx),
                dd_series=dd, nav=nav)


def ols(y, X, add_const=True, cov="HC0", maxlags=None):
    """statsmodels OLS 封装，返回 fit。"""
    import statsmodels.api as sm
    y = pd.Series(y).astype(float)
    X = pd.DataFrame(X).astype(float)
    if add_const:
        X = sm.add_constant(X)
    m = sm.OLS(y, X, missing="drop")
    if cov == "HAC":
        fit = m.fit(cov_type="HAC", cov_kwds={"maxlags": 4 if maxlags is None else maxlags})
    elif cov == "HC1":
        fit = m.fit(cov_type="HC1")
    elif cov == "HC0":
        fit = m.fit(cov_type="HC0")
    elif cov == "cluster":
        fit = m.fit(cov_type="cluster", cov_kwds={"groups": cov_groups})
    else:
        fit = m.fit()
    return fit


def pct(x, d=4):
    return f"{x*100:.{d}f}%"


def f(x, d=4):
    try:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return "NA"
    except Exception:
        pass
    return f"{x:.{d}f}"
