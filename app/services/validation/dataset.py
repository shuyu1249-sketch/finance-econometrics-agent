"""A12 数据集装载：只读用户上传的数据文件，供变量检查与独立计算使用。

纪律：
- **不执行任何用户/模型代码**。只调用 pandas 的读文件接口（csv/xlsx/xls/dta/json）；
- 行数与文件大小有上限（配置 `VALIDATION_MAX_ROWS` / `VALIDATION_MAX_FILE_MB`），避免大文件拖死后端；
- 读失败不抛异常，记录原因，后续检查项据此判 unverifiable —— 绝不编造数据。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.config import settings

logger = logging.getLogger(__name__)

TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk")


@dataclass
class ColumnInfo:
    name: str
    dtype: str = ""
    kind: str = "other"          # numeric / datetime / text / other
    non_null: int = 0
    missing: int = 0
    unique: int = 0
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    std: float | None = None
    total: int = 0

    @property
    def missing_ratio(self) -> float:
        return (self.missing / self.total) if self.total else 0.0

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "kind": self.kind,
            "non_null": self.non_null,
            "missing": self.missing,
            "missing_ratio": round(self.missing_ratio, 4),
            "unique": self.unique,
            "min": self.minimum,
            "max": self.maximum,
        }


@dataclass
class Dataset:
    name: str                    # 用户上传时的原始文件名
    path: str = ""
    frame: pd.DataFrame | None = None
    rows: int = 0
    error: str = ""
    staged_name: str = ""        # 执行器工作目录里的真实文件名（代码就是按它读的）

    @property
    def ok(self) -> bool:
        return self.frame is not None


@dataclass
class DatasetBundle:
    datasets: list[Dataset] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    _columns: dict[str, ColumnInfo] = field(default_factory=dict)
    _owners: dict[str, Dataset] = field(default_factory=dict)

    # ---------------- 列访问 ----------------
    def build_index(self) -> None:
        self._columns.clear()
        self._owners.clear()
        for ds in self.datasets:
            if not ds.ok:
                continue
            frame = ds.frame
            assert frame is not None
            for col in frame.columns:
                key = _norm(col)
                if key in self._columns:  # 多文件同名列：保留先读到的
                    continue
                self._columns[key] = _column_info(str(col), frame[col])
                self._owners[key] = ds

    @property
    def column_names(self) -> list[str]:
        return [info.name for info in self._columns.values()]

    @property
    def any_ok(self) -> bool:
        return any(ds.ok for ds in self.datasets)

    @property
    def total_rows(self) -> int:
        return max([ds.rows for ds in self.datasets] or [0])

    def find(self, name: str) -> tuple[Dataset | None, ColumnInfo | None]:
        key = _norm(name)
        if key in self._columns:
            return self._owners[key], self._columns[key]
        # 容错：忽略复数/下划线差异后再找一次
        for alias, info in self._columns.items():
            if alias.replace("_", "") == key.replace("_", ""):
                return self._owners[alias], info
        return None, None

    def series(self, name: str) -> pd.Series | None:
        ds, info = self.find(name)
        if ds is None or info is None or ds.frame is None:
            return None
        return ds.frame[info.name]

    def date_range(self) -> tuple[float, float] | None:
        """时间列的 (最早, 最晚) —— Unix 时间戳（秒），供样本区间核对。"""
        for info in self._columns.values():
            if info.kind != "datetime":
                continue
            if info.minimum is None or info.maximum is None:
                continue
            return float(info.minimum), float(info.maximum)
        return None

    def describe_columns(self, limit: int = 12) -> str:
        names = self.column_names[:limit]
        text = "、".join(names) if names else "（无可用列）"
        if len(self.column_names) > limit:
            text += f" 等 {len(self.column_names)} 列"
        return text


def _norm(name: object) -> str:
    return str(name).strip().lower().replace(" ", "")


def _column_info(name: str, series: pd.Series) -> ColumnInfo:
    total = int(len(series))
    non_null = int(series.notna().sum())
    info = ColumnInfo(
        name=name,
        dtype=str(series.dtype),
        non_null=non_null,
        missing=total - non_null,
        unique=int(series.nunique(dropna=True)),
        total=total,
    )
    if pd.api.types.is_numeric_dtype(series):
        info.kind = "numeric"
        clean = pd.to_numeric(series, errors="coerce").dropna()
        if len(clean):
            info.minimum = float(clean.min())
            info.maximum = float(clean.max())
            info.mean = float(clean.mean())
            info.std = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    elif pd.api.types.is_datetime64_any_dtype(series):
        info.kind = "datetime"
        clean = pd.to_datetime(series, errors="coerce").dropna()
        if len(clean):
            info.minimum = float(clean.min().timestamp())
            info.maximum = float(clean.max().timestamp())
    else:
        sample = series.dropna().astype(str)
        info.kind = "text"
        parsed = pd.to_datetime(sample, errors="coerce") if len(sample) else sample
        if len(sample) and parsed.notna().mean() >= 0.9:
            info.kind = "datetime"
            info.minimum = float(parsed.min().timestamp())
            info.maximum = float(parsed.max().timestamp())
    return info


# --------------------------------------------------------------------------
# 读文件
# --------------------------------------------------------------------------
def _max_rows() -> int:
    try:
        return max(1000, int(settings.validation_max_rows))
    except Exception:  # pragma: no cover - 配置写错时兜底
        return 200000


def read_frame(path: Path, ext: str) -> pd.DataFrame:
    """按扩展名读数据文件（只读，不执行任何脚本）。失败抛异常，由调用方记录。"""
    ext = (ext or "").lower().lstrip(".")
    nrows = _max_rows()
    if ext in {"csv", "txt"}:
        last: Exception | None = None
        for enc in TEXT_ENCODINGS:
            try:
                return pd.read_csv(
                    path, encoding=enc, sep=None, engine="python",
                    nrows=nrows, skip_blank_lines=True,
                )
            except Exception as exc:  # 编码/分隔符不对就换下一种
                last = exc
        raise last or RuntimeError("CSV 读取失败")
    if ext in {"xlsx", "xls"}:
        engine = "openpyxl" if ext == "xlsx" else None
        book = pd.read_excel(path, sheet_name=None, nrows=nrows, engine=engine)
        if isinstance(book, dict):
            name = next(iter(book), "")
            return book[name]
        return book
    if ext == "dta":
        return pd.read_stata(path, convert_categoricals=False)
    if ext == "json":
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(payload, dict):
            for key in ("data", "records", "rows", "items"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        if isinstance(payload, list):
            return pd.DataFrame(payload).head(nrows)
        if isinstance(payload, dict):
            return pd.DataFrame(payload)
        raise ValueError("JSON 结构不是表")
    raise ValueError(f"不支持的文件类型：{ext or '未知'}")


def load_bundle(entries: list[dict]) -> DatasetBundle:
    """entries: [{"name": 原始名, "path": 服务器路径, "ext": 后缀, "staged_name": 执行器里的名字}]"""
    bundle = DatasetBundle()
    limit_bytes = max(1, int(settings.validation_max_file_mb)) * 1024 * 1024
    for item in entries or []:
        name = str(item.get("name") or "")
        ds = Dataset(name=name, path=str(item.get("path") or ""), staged_name=str(item.get("staged_name") or ""))
        bundle.datasets.append(ds)
        path = Path(ds.path) if ds.path else None
        if path is None or not path.exists():
            ds.error = "文件在服务器上不存在"
            bundle.errors.append(f"{name}：{ds.error}")
            continue
        try:
            size = path.stat().st_size
            if size > limit_bytes:
                ds.error = f"文件 {size / 1024 / 1024:.1f} MB 超过独立校验读取上限"
                bundle.errors.append(f"{name}：{ds.error}")
                continue
            frame = read_frame(path, str(item.get("ext") or path.suffix.lstrip(".")))
        except Exception as exc:
            ds.error = f"读取失败：{exc}"
            bundle.errors.append(f"{name}：{ds.error}")
            logger.warning("A12 读取数据文件失败 %s：%s", name, exc)
            continue
        if frame is None or not len(frame.columns):
            ds.error = "文件里没有可识别的列"
            bundle.errors.append(f"{name}：{ds.error}")
            continue
        ds.frame = frame
        ds.rows = int(len(frame))
    bundle.build_index()
    return bundle
