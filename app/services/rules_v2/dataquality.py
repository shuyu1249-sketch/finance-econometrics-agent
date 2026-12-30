"""规则 V2.0 · 第五章：数据处理（读取容错 + 六项质量检查 + 三级处理分级 + 变量构造提示）。

这里做的是**真实读数据之后的质量体检**，不是让模型自己说“数据很干净”：
- 六项检查：类型 / 缺失 / 重复 / 异常 / 逻辑 / 时间连续性；
- 每条问题按表5-1 给处理级别：
  auto   = 自动处理并留痕（去重、首行收益率缺失等）
  explain= 处理后必须在结论声明（缩尾、剔除缺失、类型转换）
  stop   = 停止并报告（文件读不出、关键列全缺失、时间轴无法对齐）
- 缩尾只给“计划与计数”，真正截尾由 Python 代码执行，且必须在输出里声明。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from app.services.validation import dataset as dataset_mod

LEVEL_AUTO = "auto"
LEVEL_EXPLAIN = "explain"
LEVEL_STOP = "stop"

MAX_SCHEMA_COLUMNS = 40
MAX_SAMPLE_ROWS = 3

# 数值上必须为正的列名（价格/成交量/市值等）：命中即做逻辑检查，不做“应该在某个区间”的臆断
POSITIVE_HINTS = ("price", "close", "open", "high", "low", "volume", "vol", "mv", "size", "amount", "nav")
# 日期列名提示
DATE_HINTS = ("date", "time", "month", "year", "day", "period", "日期", "时间", "年月")


@dataclass
class QualityIssue:
    file: str
    kind: str            # type / missing / duplicate / outlier / logic / time
    level: str           # auto / explain / stop
    detail: str
    column: str = ""

    def to_dict(self) -> dict:
        return {
            "file": self.file,
            "kind": self.kind,
            "level": self.level,
            "detail": self.detail,
            "column": self.column,
        }


@dataclass
class FileQuality:
    name: str
    staged_name: str = ""
    rows: int = 0
    cols: int = 0
    error: str = ""
    columns: list[dict] = field(default_factory=list)
    sample: list[dict] = field(default_factory=list)
    issues: list[QualityIssue] = field(default_factory=list)
    winsor_plan: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.error

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "staged_name": self.staged_name,
            "rows": self.rows,
            "cols": self.cols,
            "error": self.error,
            "columns": list(self.columns),
            "sample": list(self.sample),
            "issues": [i.to_dict() for i in self.issues],
            "winsor_plan": list(self.winsor_plan),
        }


@dataclass
class DataQualityReport:
    files: list[FileQuality] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def add(self, issue: QualityIssue) -> None:
        for f in self.files:
            if f.name == issue.file:
                f.issues.append(issue)
                return

    @property
    def issues(self) -> list[QualityIssue]:
        return [i for f in self.files for i in f.issues]

    @property
    def stops(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.level == LEVEL_STOP]

    @property
    def explains(self) -> list[QualityIssue]:
        return [i for i in self.issues if i.level == LEVEL_EXPLAIN]

    @property
    def any_ok(self) -> bool:
        return any(f.ok for f in self.files)

    def counts(self) -> dict:
        out = {"auto": 0, "explain": 0, "stop": 0}
        for i in self.issues:
            out[i.level] = out.get(i.level, 0) + 1
        return out

    def summary(self) -> str:
        if not self.files:
            return "没有数据文件，跳过数据质量检查"
        parts = []
        for f in self.files:
            if not f.ok:
                parts.append(f"{f.name}：读取失败（{f.error}）")
                continue
            c = {"auto": 0, "explain": 0, "stop": 0}
            for i in f.issues:
                c[i.level] += 1
            parts.append(
                f"{f.name}：{f.rows}×{f.cols}，问题 自动{c['auto']}/需声明{c['explain']}/需停止{c['stop']}"
            )
        return "；".join(parts)

    def to_dict(self) -> dict:
        return {
            "files": [f.to_dict() for f in self.files],
            "errors": list(self.errors),
            "counts": self.counts(),
            "summary": self.summary(),
        }

    def schema_text(self, limit: int = 6000) -> str:
        """给提示词用的结构摘要（只描述真实存在的列）。"""
        lines: list[str] = []
        for f in self.files:
            if not f.ok:
                lines.append(f"{f.name}：读取失败（{f.error}）")
                continue
            lines.append(f"{f.name}（执行时文件名：{f.staged_name or f.name}，{f.rows} 行 × {f.cols} 列）")
            cols = f.columns[:MAX_SCHEMA_COLUMNS]
            lines.append(
                "  字段：" + "、".join(f"{c['name']}({c['dtype']}，缺失{c['missing']})" for c in cols)
            )
            for issue in f.issues[:8]:
                lines.append(f"  · [{issue.level}] {issue.detail}")
        text = "\n".join(lines)
        return text[:limit]


def _is_date_column(name: str, series: pd.Series) -> bool:
    low = str(name).lower()
    if any(h in low for h in DATE_HINTS):
        return True
    return str(series.dtype).startswith("datetime")


def _check_file(frame: pd.DataFrame, fq: FileQuality) -> None:
    rows, cols = frame.shape
    fq.rows, fq.cols = int(rows), int(cols)

    for col in frame.columns:
        series = frame[col]
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        entry: dict[str, Any] = {
            "name": str(col),
            "dtype": str(series.dtype),
            "missing": missing,
            "missing_ratio": round(missing / rows, 6) if rows else 0.0,
            "unique": int(series.nunique(dropna=True)),
        }
        fq.columns.append(entry)
        if rows and missing / rows >= 0.5:
            fq.issues.append(
                QualityIssue(
                    fq.name, "missing", LEVEL_EXPLAIN,
                    f"列 {col} 缺失 {missing}/{rows}（{missing / rows:.0%}），关键变量缺失过半需说明处理方式",
                    str(col),
                )
            )
        # 类型检查：object 列里数值占比很高 → 疑似数值被读成字符串
        if str(series.dtype) in {"object", "string"} and non_null:
            numeric = pd.to_numeric(series, errors="coerce")
            ratio = float(numeric.notna().sum()) / non_null
            if ratio >= 0.9:
                fq.issues.append(
                    QualityIssue(
                        fq.name, "type", LEVEL_EXPLAIN,
                        f"列 {col} 是文本类型但 {ratio:.0%} 的值可解析为数值，脚本里需显式类型转换",
                        str(col),
                    )
                )
        # 逻辑检查：价格/成交量等不得为负或零
        if pd.api.types.is_numeric_dtype(series) and any(h in str(col).lower() for h in POSITIVE_HINTS):
            neg = int((series < 0).sum())
            zero = int((series == 0).sum())
            if neg:
                fq.issues.append(
                    QualityIssue(fq.name, "logic", LEVEL_EXPLAIN,
                                 f"列 {col} 有 {neg} 个负值（价格/成交量类不应为负），需核对数据源", str(col))
                )
            if zero and zero < rows:
                fq.issues.append(
                    QualityIssue(fq.name, "logic", LEVEL_AUTO,
                                 f"列 {col} 有 {zero} 个零值，建模前需说明是否停牌/缺失", str(col))
                )

    # 缺失：整行全空 / 关键列全空
    fully_empty = int(frame.isna().all(axis=1).sum())
    if fully_empty:
        fq.issues.append(
            QualityIssue(fq.name, "missing", LEVEL_AUTO, f"有 {fully_empty} 行全为空，读取后自动剔除并留痕")
        )
    # 重复：整行重复
    dup = int(frame.duplicated().sum())
    if dup:
        fq.issues.append(
            QualityIssue(fq.name, "duplicate", LEVEL_AUTO, f"整行重复 {dup} 条，按键去重并记录删除条数")
        )
    # 重复：键重复（存在日期/个体类列时）
    key_cols = [str(c) for c in frame.columns if _is_date_column(str(c), frame[c])
                or str(c).lower() in {"code", "ticker", "id", "stkcd", "permno", "firm_id"}]
    if len(key_cols) >= 2:
        key_dup = int(frame.duplicated(subset=key_cols).sum())
        if key_dup:
            fq.issues.append(
                QualityIssue(
                    fq.name, "duplicate", LEVEL_EXPLAIN,
                    f"按 {'+'.join(key_cols[:2])} 组合有 {key_dup} 条重复记录，需说明保留规则", key_cols[0],
                )
            )

    # 异常：连续变量 3σ 之外（只计数，不自动删）
    numeric_cols = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    for col in numeric_cols:
        series = frame[col].dropna()
        if len(series) < 10:
            continue
        mean, std = float(series.mean()), float(series.std(ddof=1))
        if std <= 0:
            continue
        outliers = int(((series - mean).abs() > 3 * std).sum())
        if outliers:
            fq.issues.append(
                QualityIssue(
                    fq.name, "outlier", LEVEL_EXPLAIN,
                    f"列 {col} 有 {outliers} 个观测超出均值±3σ（不自动剔除；如需缩尾按上下 1%）", str(col),
                )
            )

    # 时间连续性
    for col in frame.columns:
        if not _is_date_column(str(col), frame[col]):
            continue
        try:
            dates = pd.to_datetime(frame[col], errors="coerce").dropna().sort_values()
        except Exception:  # pragma: no cover - 极端格式
            continue
        if len(dates) < 3:
            continue
        gaps = dates.diff().dropna()
        if gaps.empty:
            continue
        median = gaps.median()
        if median.total_seconds() <= 0:
            continue
        big = int((gaps > median * 3).sum())
        if big:
            fq.issues.append(
                QualityIssue(
                    fq.name, "time", LEVEL_EXPLAIN,
                    f"时间列 {col} 有 {big} 处间隔明显大于常规频率（停牌/缺月），需说明是否补齐", str(col),
                )
            )

    # 缩尾计划：连续变量、非时间、非虚拟变量
    for col in numeric_cols:
        series = frame[col].dropna()
        if len(series) < 20:
            continue
        if series.nunique() <= 2:
            continue
        lo, hi = series.quantile(0.01), series.quantile(0.99)
        affected = int(((series < lo) | (series > hi)).sum())
        if affected:
            fq.winsor_plan.append(
                {
                    "column": str(col),
                    "lower": round(float(lo), 8),
                    "upper": round(float(hi), 8),
                    "affected": affected,
                    "ratio": "1%/99%",
                }
            )
    fq.sample = [
        {str(k): ("" if pd.isna(v) else str(v)) for k, v in row.items()}
        for row in frame.head(MAX_SAMPLE_ROWS).to_dict(orient="records")
    ]


def inspect(entries: list[dict] | None) -> DataQualityReport:
    """对本次任务的真实数据文件做质量检查（读不出就记 stop，绝不假装通过）。"""
    report = DataQualityReport()
    entries = list(entries or [])
    if not entries:
        return report
    bundle = dataset_mod.load_bundle(entries)
    report.errors.extend(bundle.errors)
    for ds in bundle.datasets:
        fq = FileQuality(name=ds.name, staged_name=ds.staged_name or ds.name)
        report.files.append(fq)
        if not ds.ok or ds.frame is None:
            fq.error = ds.error or "读取失败"
            fq.issues.append(QualityIssue(fq.name, "read", LEVEL_STOP, f"文件无法读取：{fq.error}"))
            continue
        try:
            _check_file(ds.frame, fq)
        except Exception as exc:  # pragma: no cover - 防御
            fq.error = f"质量检查异常：{type(exc).__name__}: {exc}"
            fq.issues.append(QualityIssue(fq.name, "read", LEVEL_STOP, fq.error))
    return report
