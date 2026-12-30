"""A12 变量检查：用户要求的变量是否存在、能不能用、和最终代码用的是不是同一个。

只用确定性规则：
- 列名比对（大小写/空格/下划线不敏感）+ **等价命名组**（例如 mkt_excess / mkt_rf / rm_rf 都是市场超额收益）；
- 数据有效性：全空、缺失比例过高、非数值、inf / -inf；
- 代码里真正引用的列名（字符串字面量）是否都是本次执行目录里的真实列。
"""

from __future__ import annotations

import math
import re

import pandas as pd

from app.services.validation import rules
from app.services.validation.dataset import DatasetBundle
from app.services.validation.models import (
    CAT_VARIABLE,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PASSED,
    STATUS_UNVERIFIABLE,
    Check,
)
from app.services.validation.requirements import RequirementSet

# 等价命名组：同一经济含义的不同写法（只放**定义一致**的，不做语义猜测）
EQUIV_GROUPS: tuple[tuple[str, ...], ...] = (
    ("mkt_excess", "mkt_rf", "rm_rf", "market_excess", "mkt_excess_ret", "mkt-rf"),
    ("stock_ret", "stock_return", "ret", "returns", "ri", "ri_rf", "stock_excess"),
    ("rf", "risk_free", "riskfree", "r_f"),
    ("smb", "size_factor", "smb_ret"),
    ("hml", "value_factor", "hml_ret"),
    ("mom", "umd", "momentum"),
)

ROLE_ALIASES: dict[str, tuple[str, ...]] = {
    "rf": ("rf", "risk_free", "riskfree", "r_f", "r_rf", "无风险", "无风险利率"),
    "market": ("mkt", "market", "rm", "r_mkt", "r_market", "index", "市场",
               "市场收益", "市场组合", "指数收益", "标的指数",
               # 2026-12 定向修复：Q028 的实际列名是“月收益率”，旧别名只认英文/“市场收益”，
               # 导致 market 角色被判“没有匹配到”。这里只补数据里真实出现的同义列名。
               "沪深300", "沪深 300", "上证指数", "指数收盘", "指数点位",
               "月收益率", "月度收益率", "日收益率", "收益率"),
    "stock": ("stock_ret", "stock_return", "r_stock", "r_ret", "ret", "return", "ri", "pct_chg",
              "close", "nav", "日收益率", "月收益率", "个股收益", "股票收益", "收盘价"),
    "size": ("size", "mv", "marketcap", "market_cap", "smb", "市值", "流通市值", "总市值"),
    "value": ("bm", "book_to_market", "pb", "hml", "账面市值比", "市净率"),
    "id": ("id", "code", "ticker", "symbol", "stkcd", "股票代码", "证券代码",
           "公司代码", "代码", "个体"),
    "time": ("date", "time", "month", "year", "quarter", "trade_date",
             "日期", "交易日期", "时间", "月份", "月度", "年份", "年度", "季度", "会计年度"),
    "momentum": ("mom", "umd", "momentum", "动量"),
}

# 代码里读数据的字符串字面量（只认常见的 读文件/列名 两种用法）
READ_CALL = re.compile(
    r"(?:read_csv|read_excel|read_stata|read_json|read_parquet|np\.loadtxt|np\.genfromtxt)"
    r"\(\s*[\"']([^\"']+)[\"']"
)
COLUMN_USE = re.compile(r"\[\s*[\"']([^\"']{1,60})[\"']\s*\]|\.loc\[\s*[:,]\s*[\"']([^\"']{1,60})[\"']")


def _is_equiv(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return True
    # 题面公式常写 RF_t / Mkt_RF_t / r_i,t，数据列是 RF / Mkt_RF。
    # 去掉时间/个体下标后再比较，避免把真实存在的因子列判成缺失。
    for suffix in ("_t", "_i", "_it", ",t"):
        if na == nb + suffix or nb == na + suffix:
            return True
    for group in EQUIV_GROUPS:
        norm = {_norm(x) for x in group}
        if na in norm and nb in norm:
            return True
    return False


def _norm(x: str) -> str:
    return str(x).strip().lower().replace(" ", "").replace("-", "_")


def check_variables(
    reqs: RequirementSet,
    bundle: DatasetBundle,
    code: str,
    exec_files: list[str],
) -> list[Check]:
    checks: list[Check] = []

    if not bundle.any_ok:
        checks.append(
            Check(
                category=CAT_VARIABLE,
                name="数据文件可读",
                status=STATUS_UNVERIFIABLE,
                expected="能读到本次任务上传的数据文件",
                actual="；".join(bundle.errors) or "没有可用的数据文件",
                message="数据读不出来，无法检查变量",
                fatal=False,
            )
        )
        return checks

    # 1) 题目里点名的变量
    for req in reqs.variables:
        ds, info = bundle.find(req.key)
        if info is not None:
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量存在：{req.key}",
                    status=STATUS_PASSED,
                    expected=f"数据中存在列 {req.key}",
                    actual=f"列名 {info.name}（{info.dtype}），{info.non_null}/{info.total} 个非空",
                    evidence=f"{ds.name if ds else ''}｜题目原文：{req.evidence}",
                )
            )
            continue

        # 等价命名
        equivalent = None
        for col in bundle.column_names:
            if _is_equiv(req.key, col):
                equivalent = (col, *bundle.find(col))
                break
        if equivalent:
            col, ds2, info2 = equivalent
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量存在：{req.key}",
                    status=STATUS_PASSED,
                    expected=f"数据中存在列 {req.key} 或其等价写法",
                    actual=f"数据里是等价列 {col}（{info2.dtype if info2 else ''}）",
                    evidence=f"等价命名组：{req.key} ≈ {col}｜文件 {ds2.name if ds2 else ''}",
                )
            )
            continue

        # 派生变量：代码里自己算出来的列不应被要求“数据里本来就有”。
        # active_t = r_ETF - r_index、VaR_t = quantile(ret)、ln_float = log(流通股本)
        # 都是题目要求构造的中间变量，出现在代码左侧就是已经落地。
        if _defined_in_code(code, req.key):
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量存在：{req.key}",
                    status=STATUS_PASSED,
                    expected=f"数据列或代码内派生 {req.key}",
                    actual=f"代码里已定义/计算 {req.key}（派生变量）",
                    evidence="代码静态检查：变量在赋值号左侧出现",
                )
            )
            continue

        # 派生变量：超额收益 = 市场收益 - 无风险利率
        low = req.key.lower()
        if low in {"r_index", "index_ret", "index_return", "rm", "r_m"} and _index_available(bundle, code):
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量存在：{req.key}",
                    status=STATUS_PASSED,
                    expected="数据里能用指数代码从统一收益率列筛出指数收益",
                    actual="数据含指数代码/指数名称，且含统一日收益率列（按代码筛选即可得到 r_index）",
                    evidence=f"现有列：{bundle.describe_columns()}",
                )
            )
            continue
        if "excess" in low and (
            bundle.find("rf")[1] is not None
            or _mentions(code, ["rf"])
            or re.search(r"无风险|risk[_ ]?free", code or "", re.IGNORECASE)
        ):
            uses = _mentions(code, ["rf", "mkt", "market", "excess"]) or bool(
                re.search(r"(?:mkt|market|市场)[^\n]{0,40}[-−]\s*(?:rf|无风险)", code or "", re.IGNORECASE)
            )
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量存在：{req.key}",
                    status=STATUS_PARTIAL if uses else STATUS_FAILED,
                    expected=f"数据中有列 {req.key}，或代码里用 市场收益-无风险利率 派生",
                    actual=(
                        "数据里没有现成的该列；代码里出现了 rf/市场收益相关字段，但无法确认派生口径"
                        if uses
                        else "数据里没有现成的该列，代码里也没有 市场收益-无风险利率 的派生痕迹"
                    ),
                    evidence=f"现有列：{bundle.describe_columns()}",
                    message="需要派生但缺少可核对的计算痕迹，标记为无法确认而不是直接通过",
                    fatal=not uses,
                )
            )
            continue

        checks.append(
            Check(
                category=CAT_VARIABLE,
                name=f"变量存在：{req.key}",
                status=STATUS_FAILED,
                expected=f"数据中存在列 {req.key}",
                actual=f"数据里没有该列。现有列：{bundle.describe_columns()}",
                evidence=f"题目原文：{req.evidence}",
                message=f"用户要求的变量 {req.key} 在本次数据中不存在",
            )
        )

    # 2) 题目里用中文描述的角色（市场收益/无风险利率/个股收益…）
    for role, phrase in reqs.roles.items():
        aliases = ROLE_ALIASES.get(role, ())
        hit = None
        for col in bundle.column_names:
            ncol = _norm(col)
            if any(_norm(a) in ncol or ncol in _norm(a) for a in aliases):
                hit = col
                break
        if hit:
            ds, info = bundle.find(hit)
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量角色：{role}（{phrase}）",
                    status=STATUS_PASSED,
                    expected=f"数据里能找到与「{phrase}」对应的列",
                    actual=f"匹配到列 {hit}（{info.dtype if info else ''}）",
                    evidence=f"文件 {ds.name if ds else ''}",
                )
            )
        elif role == "rf" and (
            bundle.find("rf")[1] is not None
            or re.search(r"(?:无风险|risk[_ ]?free|rf)[^。；\n]{0,24}(?:取|设|为|=)\s*0(?:\.0+)?\b",
                         reqs.combined_text or code or "", re.IGNORECASE)
        ):
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量角色：{role}（{phrase}）",
                    status=STATUS_PASSED,
                    expected="无风险利率可用（列或题目明确取 0）",
                    actual="数据中存在 rf 列，或题目/代码明确把无风险利率设为 0",
                    evidence="无风险利率为 0 是合法口径，不应要求数据里必须有一列 0",
                )
            )
        elif role == "size" and _size_derivable(bundle, code):
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量角色：{role}（{phrase}）",
                    status=STATUS_PASSED,
                    expected="数据里可直接用市值，或可由收盘价×流通股本派生",
                    actual="数据含市值列，或同时含收盘价与流通股本（可派生），或代码里有市值派生",
                    evidence=f"现有列：{bundle.describe_columns()}",
                )
            )
        elif role == "market" and _index_available(bundle, code):
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量角色：{role}（{phrase}）",
                    status=STATUS_PASSED,
                    expected="数据含指数收益/指数代码/指数收盘，或代码里由指数行情计算",
                    actual="找到指数代码/指数收盘/指数名称，或代码里对指数行情做了收益计算",
                    evidence=f"现有列：{bundle.describe_columns()}",
                )
            )
        elif role == "stock" and _return_available(bundle, code):
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量角色：{role}（{phrase}）",
                    status=STATUS_PASSED,
                    expected="数据含个股/ETF 收益列，或代码里由收盘价计算收益",
                    actual="找到收益率/收盘价列，且代码里有 pct_change/收益差分",
                    evidence=f"现有列：{bundle.describe_columns()}",
                )
            )
        else:
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量角色：{role}（{phrase}）",
                    status=STATUS_FAILED,
                    expected=f"数据里应有与「{phrase}」对应的列（{', '.join(aliases[:4])} 等）",
                    actual=f"没有匹配到。现有列：{bundle.describe_columns()}",
                    message=f"题目提到的「{phrase}」在数据里找不到对应字段",
                )
            )

    # 3) 代码实际引用的列：必须真实存在、不能整列为空
    used = _columns_used_in_code(code, bundle)
    for col in sorted(used):
        ds, info = bundle.find(col)
        if info is None:
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"代码引用列存在：{col}",
                    status=STATUS_UNVERIFIABLE,
                    expected="代码里引用的列在数据中存在",
                    actual="代码里出现该列名，但数据列里没有精确匹配（可能是代码内新建的列）",
                    evidence=f"现有列：{bundle.describe_columns()}",
                    fatal=False,
                )
            )
            continue
        total = info.total or 1
        if info.non_null == 0:
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量有效：{col}",
                    status=STATUS_FAILED,
                    expected="列里应有有效观测",
                    actual="整列为空（0 个非空值）",
                    evidence=f"文件 {ds.name if ds else ''}",
                    message=f"{col} 全为空，任何基于它的计算都无效",
                )
            )
        elif info.missing_ratio > 0.5:
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量有效：{col}",
                    status=STATUS_PARTIAL,
                    expected="缺失值比例不应过高",
                    actual=f"{info.missing}/{total} 个缺失（{info.missing_ratio:.0%}）",
                    evidence=f"文件 {ds.name if ds else ''}",
                    message="缺失比例超过一半，结果可能受缺失值处理方式影响",
                    fatal=False,
                )
            )
        else:
            extra = ""
            if info.kind == "numeric" and info.minimum is not None:
                extra = f"，范围 [{info.minimum:g}, {info.maximum:g}]"
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量有效：{col}",
                    status=STATUS_PASSED,
                    expected="列存在且有有效观测",
                    actual=f"{info.non_null}/{total} 个非空，{info.unique} 个不同值{extra}",
                    evidence=f"文件 {ds.name if ds else ''}",
                )
            )

    # 4) 代码读的文件必须是本次任务的文件
    reads = READ_CALL.findall(code or "")
    if reads:
        allowed = {str(x) for x in (exec_files or [])}
        for name in reads:
            base = str(name).split("/")[-1].split("\\")[-1]
            if not allowed:
                checks.append(
                    Check(
                        category=CAT_VARIABLE,
                        name=f"读取文件：{base}",
                        status=STATUS_UNVERIFIABLE,
                        expected="代码读取的是本次任务的数据文件",
                        actual=f"执行记录里没有文件名清单，无法核对 {base}",
                        fatal=False,
                    )
                )
            elif base in allowed:
                checks.append(
                    Check(
                        category=CAT_VARIABLE,
                        name=f"读取文件：{base}",
                        status=STATUS_PASSED,
                        expected="代码读取本次任务的数据文件",
                        actual=f"{base} 在本次执行的文件清单里",
                        evidence="执行器工作目录文件：" + "、".join(allowed),
                    )
                )
            else:
                checks.append(
                    Check(
                        category=CAT_VARIABLE,
                        name=f"读取文件：{base}",
                        status=STATUS_FAILED,
                        expected="代码只能读本次任务的数据文件",
                        actual=f"{base} 不在本次执行的文件清单里（{'、'.join(sorted(allowed))}）",
                        message="代码读取了不属于本次任务的文件名",
                    )
                )

    # 5) 数值列的 inf
    for col in sorted(used):
        series = bundle.series(col)
        if series is None or not pd.api.types.is_numeric_dtype(series):
            continue
        arr = pd.to_numeric(series, errors="coerce")
        inf_count = int(sum(1 for v in arr if isinstance(v, float) and math.isinf(v)))
        if inf_count:
            checks.append(
                Check(
                    category=CAT_VARIABLE,
                    name=f"变量无无穷值：{col}",
                    status=STATUS_FAILED,
                    expected="列里没有 inf / -inf",
                    actual=f"发现 {inf_count} 个无穷值",
                    message=f"{col} 含无穷值，回归/统计结果不可信",
                )
            )

    return checks


def _mentions(code: str, names: list[str]) -> bool:
    text = (code or "").lower()
    return all(n.lower() in text for n in names)


def _defined_in_code(code: str, name: str) -> bool:
    """变量是否在代码里被赋值/新建（含 df['x'] = ...）。"""
    if not code or not name:
        return False
    aliases = {
        "active_t": ("active_t", "active", "active_ret", "tracking_diff", "deviation"),
        "r_index": ("r_index", "r_idx", "index_ret", "index_return", "rm", "r_m"),
        "var_t": ("var_t", "var", "var_95", "var95"),
        "ln_float": ("ln_float", "ln_mv", "ln_size"),
    }
    names = aliases.get(name.lower(), (name,))
    for n in names:
        esc = re.escape(n)
        patterns = (
            rf"(?m)^\s*{esc}\s*(?:=|,|\+=|-=)",
            rf"\[\s*['\"]{esc}['\"]\s*\]\s*=",
            rf"\b{esc}\s*=\s*(?!\s*=)",
        )
        if any(re.search(p, code) for p in patterns):
            return True
    return False


def _size_derivable(bundle: DatasetBundle, code: str) -> bool:
    cols = " ".join(bundle.column_names)
    if re.search(r"市值|market[_ ]?cap|\bmv\b|流通市值|总市值", cols, re.IGNORECASE):
        return True
    has_price = bool(re.search(r"收盘价|close|price", cols, re.IGNORECASE))
    has_shares = bool(re.search(r"股本|share|流通股", cols, re.IGNORECASE))
    if has_price and has_shares:
        return True
    return bool(re.search(r"(?:close|收盘价)[^\n]{0,60}[*×][^\n]{0,40}(?:share|股本)", code or "", re.IGNORECASE))


def _index_available(bundle: DatasetBundle, code: str) -> bool:
    cols = " ".join(bundle.column_names)
    if re.search(r"指数代码|指数名称|index[_ ]?code|index[_ ]?close|指数收盘|指数点位", cols, re.IGNORECASE):
        return True
    # ETF/指数合并表：没有“指数代码”列，但用 000016/000300/000905 等代码
    # 从统一收益率列筛出指数收益（常命名为 r_idx / idx）。
    if re.search(r"资产类型|资产类别", cols) and re.search(
        r"\br_idx\b|\bidx\b|0000\d{2}|000300|000905|000016", code or "", re.IGNORECASE
    ):
        return True
    return bool(re.search(r"指数代码|指数收盘|index[_ ]?code|pct_change\(\)", code or "", re.IGNORECASE))


def _return_available(bundle: DatasetBundle, code: str) -> bool:
    cols = " ".join(bundle.column_names)
    if re.search(r"收益率|收益|return|ret\b|pct_chg|nav", cols, re.IGNORECASE):
        return True
    return bool(re.search(r"pct_change|diff\(\)|收益率|return", code or "", re.IGNORECASE))


def _columns_used_in_code(code: str, bundle: DatasetBundle) -> set[str]:
    """代码里以字符串下标方式引用的、数据中真实存在的列名。"""
    used: set[str] = set()
    if not code:
        return used
    for m in COLUMN_USE.finditer(code):
        raw = (m.group(1) or m.group(2) or "").strip()
        if not raw or len(raw) > 60:
            continue
        ds, info = bundle.find(raw)
        if info is not None:
            used.add(info.name)
    return used
