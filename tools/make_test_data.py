r"""生成 A9 执行器测试用的真实数据文件（CSV / XLSX / DTA）。

运行：
    .\.venv\Scripts\python.exe tools\make_test_data.py

输出到 tests\fixtures\：
    capm_monthly.csv   72 行月度数据（date, stock_ret, mkt_ret, rf）
    factor_data.xlsx   两个工作表（factors：3 因子；panel：10 只股票 12 个月）
    macro_panel.dta    Stata 面板数据（code, year, gdp_growth, invest, cons）

这些文件都是真实落盘的二进制/文本文件，测试直接读，不是内存里造的 DataFrame。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures"


def make_csv() -> Path:
    rng = np.random.default_rng(20261220)
    months = pd.period_range("2019-01", periods=72, freq="M").astype(str)
    mkt = rng.normal(0.006, 0.04, 72)
    rf = np.full(72, 0.002)
    beta = 1.15
    stock = rf + beta * (mkt - rf) + rng.normal(0, 0.02, 72)
    df = pd.DataFrame(
        {
            "date": months,
            "stock_ret": np.round(stock, 6),
            "mkt_ret": np.round(mkt, 6),
            "rf": rf,
        }
    )
    path = OUT / "capm_monthly.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def make_excel() -> Path:
    rng = np.random.default_rng(7)
    factors = pd.DataFrame(
        {
            "date": pd.period_range("2020-01", periods=36, freq="M").astype(str),
            "mkt_excess": np.round(rng.normal(0.005, 0.04, 36), 6),
            "smb": np.round(rng.normal(0.001, 0.02, 36), 6),
            "hml": np.round(rng.normal(0.001, 0.02, 36), 6),
        }
    )
    panel = pd.DataFrame(
        {
            "code": np.repeat([f"S{i:02d}" for i in range(1, 11)], 12),
            "month": np.tile([f"2021-{m:02d}" for m in range(1, 13)], 10),
            "ret": np.round(rng.normal(0.004, 0.05, 120), 6),
        }
    )
    path = OUT / "factor_data.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        factors.to_excel(writer, sheet_name="factors", index=False)
        panel.to_excel(writer, sheet_name="panel", index=False)
    return path


def make_dta() -> Path:
    rng = np.random.default_rng(11)
    codes = [f"P{i:03d}" for i in range(1, 31)]
    df = pd.DataFrame(
        {
            "code": np.repeat(codes, 8),
            "year": np.tile(np.arange(2014, 2022), 30).astype("int16"),
            "gdp_growth": np.round(rng.normal(0.06, 0.02, 240), 4),
            "invest": np.round(rng.normal(0.25, 0.05, 240), 4),
            "cons": np.round(rng.normal(0.5, 0.08, 240), 4),
        }
    )
    path = OUT / "macro_panel.dta"
    df.to_stata(path, write_index=False, version=118)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (make_csv(), make_excel(), make_dta()):
        print(f"已生成 {path.name}：{path.stat().st_size} 字节")


if __name__ == "__main__":
    main()
