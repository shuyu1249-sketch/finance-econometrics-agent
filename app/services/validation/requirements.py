"""A12 任务要求解析：把用户题目（文本 + 题目文件正文）拆成可检查的条目。

**确定性优先**：这里不用大模型，靠关键词与正则把“用户明确提出的要求”抽出来。
- 只认用户写了的东西，题目没提的指标绝不自动加进去；
- 题目有歧义/说得太泛时记 `notes`，后续检查项据此给 partial / unverifiable，而不是硬判对错；
- 本阶段**不接大模型辅助拆解**：需求书允许“必要时用大模型辅助”，但要求模型不可用时确定性校验仍能跑，
  因此这里保持纯规则实现，校验能力不依赖模型可用性。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.services.validation import rules


@dataclass
class Requirement:
    key: str
    label: str
    category: str            # metric / variable / method / sample / output
    evidence: str = ""       # 题目里的原文片段（可核对）
    required: bool = True


@dataclass
class RequirementSet:
    text: str = ""
    doc: str = ""
    families: list = field(default_factory=list)      # list[rules.TaskFamily]
    metrics: list[str] = field(default_factory=list)  # 规范指标名
    variables: list[Requirement] = field(default_factory=list)
    roles: dict[str, str] = field(default_factory=dict)  # rf/market/stock/size/bm/id/time -> 原文说法
    samples: list[tuple[int, int]] = field(default_factory=list)
    wants_conclusion: bool = False
    wants_corr_matrix: bool = False
    std_ddof: int | None = None          # 题目点名的标准差口径：1=样本、0=总体、None=没点名
    # 题目点名的“统计对象”列（如“对 stock_ret 计算描述性统计”）：
    # 多数值列并存时用它定位重算对象，避免把正确结果判成“无法验证”
    focus_variable: str = ""
    notes: list[str] = field(default_factory=list)
    version: str = "req-v1"

    @property
    def combined_text(self) -> str:
        return "\n".join(x for x in (self.text, self.doc) if x).strip()

    @property
    def has_content(self) -> bool:
        return bool(self.combined_text)

    @property
    def family_keys(self) -> list[str]:
        return [f.key for f in self.families]

    @property
    def family_labels(self) -> str:
        return "、".join(f.label for f in self.families) or "未识别出具体方法"

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "families": self.family_keys,
            "metrics": list(self.metrics),
            "variables": [
                {"key": v.key, "label": v.label, "category": v.category, "evidence": v.evidence}
                for v in self.variables
            ],
            "roles": dict(self.roles),
            "samples": [list(s) for s in self.samples],
            "wants_conclusion": self.wants_conclusion,
            "std_ddof": self.std_ddof,
            "focus_variable": self.focus_variable,
            "notes": list(self.notes),
        }


# 中文名 → 变量角色（只是“用户提到了这类变量”，具体列名由数据决定）
ROLE_PATTERNS: dict[str, tuple[str, ...]] = {
    "rf": (r"无风险(利率|收益)", r"\brf\b", r"risk[\s_]*free"),
    "market": (r"市场(超额)?收益", r"市场组合", r"\bmkt\b", r"market[\s_]*return", r"\brm\b"),
    "stock": (r"(个股|股票|基金|组合)的?(超额)?收益", r"\bri\b", r"\bret(urn)?\b"),
    "size": (r"市值", r"规模因子", r"\bsize\b", r"\bsmb\b"),
    "value": (r"账面市值比", r"账面价值", r"\bbm\b", r"\bhml\b"),
    "id": (r"个体\s*(id|编号|代码)", r"股票代码", r"\bcode\b", r"\bticker\b"),
    "time": (r"时间(变量|列)?", r"日期", r"\bdate\b", r"\byear\b", r"\bmonth\b"),
    "momentum": (r"动量", r"\bmom\b", r"\bumd\b"),
}

# 常见金融变量名（题目里直接写英文列名时用；不含 alpha/beta 这类指标）
KNOWN_VARS = {
    "mkt_excess", "mkt_rf", "mkt_return", "market_return", "rm_rf", "excess_return",
    "excess_ret", "stock_ret", "stock_return", "ret", "returns", "ri_rf", "rf",
    "smb", "hml", "mom", "umd", "mv", "bm", "size", "close", "price", "volume",
    "turnover", "nav", "pct_chg", "ticker", "code", "date", "year", "month",
}

# 明显不是“数据变量”的英文词，避免把方法名当成列名
_VAR_STOP = {
    "capm", "ols", "garch", "var", "adf", "grs", "res", "car", "sharpe", "json",
    "csv", "xlsx", "python", "pandas", "numpy", "statsmodels", "linearmodels",
    "result", "result_json", "metrics", "conclusion", "sample", "mean", "std",
    "alpha", "beta", "t", "p", "r2", "ir", "te", "nav", "mdd",
}


def _snippet(text: str, match: re.Match, pad: int = 24) -> str:
    start = max(0, match.start() - pad)
    end = min(len(text), match.end() + pad)
    return text[start:end].replace("\n", " ").strip()


# ---------------------------------------------------------------- 变量候选清洗
# 题目里常把“输出格式”写成行内代码，例如：
#   请计算 stock_ret 的均值与标准差，最后 `print("RESULT_JSON: {...}")`
#   输出格式：`RESULT_JSON: {"mean": ..., "std": ...}`
# 这些片段不是数据列名。修 P1-1 前它们会因为含下划线（RESULT_JSON）被当成变量，
# 进而报“变量不存在”。这里只按“形态”判断，不整体删除反引号内容：
#   - 含 `:` / `{` / `}` 的片段是格式示例/字典片段 → 不是列名；
#   - 纯标识符（`stock_ret`、`mkt_excess`）照旧保留；
#   - 表达式（`df["stock_ret"]`、`stock_ret.mean()`）只取里面的标识符。
_PLAIN_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FORMAT_CHARS = (":", "：", "{", "}")
# 输出格式里的标记词（即使在反引号里出现也不当变量）
_FORMAT_TOKENS = _VAR_STOP | {
    "json", "result_json", "result", "results", "output", "outputs", "print", "dumps",
    "true", "false", "null", "none", "df", "pd", "np", "dataframe", "dict", "str",
}
# 数学记号：r_t / P_t / R_it / P_0 / P_{t-1} 这类单字母带下标不是数据列。
# 30 题实测中 Q003 把题面公式里的 r_t、P_t 当成变量，报“变量不存在”。
_MATH_SUB_RE = re.compile(r"^[A-Za-z]_\{?[A-Za-z0-9]{1,3}\}?$")
# 题面公式里也会写 var_T / var_C / sd_T / cov_xy 这类“统计记号_下标”，
# Q017 曾把 SMD 公式中的 var_T、var_C 当成真实数据列，报“变量不存在”。
_MATH_STAT_RE = re.compile(
    r"^(var|sd|cov|corr|mean|e|u|eps|epsilon|sigma|beta|alpha|gamma)_[A-Za-z]{1,2}$"
)


def _is_format_token(name: str) -> bool:
    low = (name or "").strip().lower()
    if not low:
        return True
    if low in _FORMAT_TOKENS:
        return True
    # RESULT_JSON / RESULT_JSON_STR 这类输出信封键名
    return low.startswith("result_json") or low.startswith("output_json")


_FILE_EXT_RE = re.compile(r"^\.(?:csv|xlsx?|dta|json|parquet|txt|tsv|sav|sas7bdat)\b", re.IGNORECASE)
_FILE_NAME_RE = re.compile(
    r"^[A-Za-z0-9_./\\-]+\.(?:csv|xlsx?|dta|json|parquet|txt|tsv|sav|sas7bdat)$", re.IGNORECASE
)


def _is_filename_at(text: str, end: int) -> bool:
    """候选标识符后面紧跟文件扩展名（capm_monthly.csv）时，它是文件名而不是数据列。"""
    return bool(_FILE_EXT_RE.match(text[end:end + 12]))


def _names_from_code_span(raw: str) -> list[str]:
    """把一段行内代码拆成候选变量名；输出格式示例不产生候选。"""
    text = (raw or "").strip().strip("`").strip()
    if not text:
        return []
    if _FILE_NAME_RE.fullmatch(text):
        return []  # `capm_monthly.csv` 是数据文件名，不是列名
    if any(ch in text for ch in _FORMAT_CHARS):
        return []  # `RESULT_JSON: {...}` / `{"mean": ...}` → 格式示例，不是列名
    if _PLAIN_IDENT_RE.fullmatch(text):
        return [text]
    out: list[str] = []
    for m in _IDENT_RE.finditer(text):
        tok = m.group(0)
        if _is_format_token(tok):
            continue
        if _is_filename_at(text, m.end()):
            continue
        out.append(tok)
    return out


def _scoring_section(text: str) -> str:
    """取题目里的【本题评分点】段落。

    100 题统一题库在题末追加了“本题评分点（最终回答必须逐项给出，评分点优先
    于题面其他描述）”。这一段才是判分口径；题面正文里常出现公式符号、方法
    说明、口径解释（例如“标准差×√12”“α_i 为公司固定效应”），把它们当成
    必须输出的指标会制造大量假失败。这里优先只按评分点识别“必须输出的指标”。
    """
    raw = text or ""
    marks = list(re.finditer(r"【本题评分点】|本题评分点[（(]", raw))
    if not marks:
        return ""
    # 只取本题的第一个评分点段。追加的“被引用题原文”里也会有它自己的
    # 【本题评分点】，取最后一个会把被引用题的要求当成本题要求（Q011 因此
    # 被要求输出年化收益/波动/夏普）。
    start = marks[0].end()
    tail = raw[start:]
    # 评分点到“输出要求”或下一段引用题原文为止。
    cut = re.search(r"\n\s*(?:输出要求\s*[：:]|【被引用题)", tail)
    if cut:
        tail = tail[:cut.start()]
    return tail.strip()


def analyze(text: str, doc: str = "") -> RequirementSet:
    """解析题目，返回可检查的要求集合。"""
    rs = RequirementSet(text=(text or "").strip(), doc=(doc or "").strip())
    if not rs.combined_text:
        rs.notes.append("题目为空：没有文本题目也没有题目文件正文")
        return rs
    # 中文紧贴英文（「计算alpha」「使用mkt_excess」）时补空格，否则 \b 命中不了
    full = rules.normalize(rs.combined_text)

    rs.families = rules.detect_families(full)
    # “能否支持面板计量模型/面板结构完整性检查”只是数据质量审计，不是要跑
    # PanelOLS。题面没有估计/回归/固定效应/Hausman 等动作时，移除面板模型族，
    # 否则会误判“代码里找不到回归调用”。
    if any(getattr(f, "key", "") == "panel" for f in rs.families) and re.search(
        r"结构识别|完整性检查|能否支持|质量报告|覆盖率", full
    ) and not re.search(r"固定效应模型|实体固定效应|双向固定效应|随机效应模型|hausman|panelols|面板回归|聚类标准误|系数估计", full, re.IGNORECASE):
        rs.families = [f for f in rs.families if getattr(f, "key", "") != "panel"]

    # 指标要求优先从评分点抽取：评分点是用户/出题人明确声明“最终回答必须
    # 逐项给出”的清单，优先于题面里的公式与口径说明。
    scoring = _scoring_section(full)
    metric_text = scoring or full
    rs.metrics = rules.detect_metrics(metric_text)

    # AR(1)/自回归题里的“系数 φ”不是 CAPM 的 Beta。
    if (
        "beta" in rs.metrics
        and re.search(r"AR\s*\(?1\)?|自回归|半衰期|φ", metric_text, re.IGNORECASE)
        and not re.search(r"CAPM|市场暴露|因子模型|Beta|β|回归系数", metric_text, re.IGNORECASE)
    ):
        rs.metrics.remove("beta")

    # 相关矩阵题里的“最高相关配对及系数”说的是相关系数，不是回归 Beta。
    # 评分点没有回归/CAPM/因子模型语境时，不能因为“系数”二字要求 Beta。
    if (
        "beta" in rs.metrics
        and re.search(r"相关矩阵|相关系数|correlation", metric_text, re.IGNORECASE)
        and not re.search(r"回归|\bCAPM\b|因子模型|市场暴露|Beta|β", metric_text, re.IGNORECASE)
    ):
        rs.metrics.remove("beta")

    # DID 题面里的 “Turnover = α + β·(Treat×Post)” 只是模型公式，
    # 题目要求报告的是 β、SE、t、p、CI、R²，没有要求单独报告 α。
    # 只有明确说“报告/估计/检验 α”或“α 显著/α 的取值”时才保留 Alpha 要求。
    if "alpha" in rs.metrics:
        explicit_alpha = re.search(
            r"(报告|估计|检验|计算|输出|给出)[^。；\n]{0,12}(alpha|α|截距|超额收益)"
            r"|(alpha|α|截距|超额收益)[^。；\n]{0,8}(显著|为|值|估计|检验|不显著)"
            # 评分点常用“α、β、R²”这种并列清单，没有“报告”动词，也要算显式要求
            r"|(?:^|[、，,；;：:])\s*(?:alpha|α)\s*(?:[、，,；;。]|$)",
            metric_text,
            flags=re.IGNORECASE,
        )
        # α_i / α_t 是面板模型的个体/时间效应记号，不是“要报告的 alpha”。
        formula_only = bool(re.search(r"(?:alpha|α)\s*[_（(]?\s*[it]\b", metric_text, re.IGNORECASE))
        if formula_only and not re.search(r"\balpha\b|阿尔法|超额收益|截距", metric_text, re.IGNORECASE):
            explicit_alpha = None
        if not explicit_alpha:
            rs.metrics.remove("alpha")


    # ---- 变量：英文标识符 ----
    seen: set[str] = set()
    candidates: list[tuple[str, str]] = []
    for m in re.finditer(r"`([^`]{2,40})`", full):
        snippet = _snippet(full, m)
        for name in _names_from_code_span(m.group(1)):
            candidates.append((name, snippet))
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b", full):
        if _is_filename_at(full, m.end()):
            continue  # capm_monthly.csv → 文件名，不是列名
        candidates.append((m.group(1), _snippet(full, m)))
    for m in re.finditer(
        r"(?:变量|字段|列|指标|使用|基于)\s*[：:为]?\s*([A-Za-z][A-Za-z0-9_]{2,})", full
    ):
        if _is_filename_at(full, m.end()):
            continue
        candidates.append((m.group(1), _snippet(full, m)))

    for raw, snippet in candidates:
        name = raw.strip()
        low = name.lower()
        if not name or low in _VAR_STOP or low in seen:
            continue
        if not _PLAIN_IDENT_RE.fullmatch(name) or _is_format_token(name):
            continue  # 残留的格式标记/非标识符（如 RESULT_JSON: {...}）不当列名
        if _MATH_SUB_RE.fullmatch(name):
            continue  # 题面公式里的 r_t / P_t / R_it 等数学记号，不是数据列
        if _MATH_STAT_RE.fullmatch(name):
            continue  # 公式里的 var_T / var_C / sd_T 等统计记号，不是数据列
        if low in {k for k in rules.METRIC_CATALOG} or rules.match_key(low):
            continue  # 是指标而不是列
        if low in KNOWN_VARS or "_" in name:
            seen.add(low)
            rs.variables.append(
                Requirement(key=name, label=f"变量 {name}", category="variable", evidence=snippet)
            )

    # ---- 变量角色：中文说法 ----
    for role, patterns in ROLE_PATTERNS.items():
        for pat in patterns:
            m = re.search(pat, full, flags=re.IGNORECASE)
            if m:
                rs.roles[role] = m.group(0)
                break

    # ---- 样本区间 ----
    for m in re.finditer(r"(\d{4})\s*(?:年)?\s*[-~—至到]\s*(\d{4})\s*(?:年)?", full):
        a, b = int(m.group(1)), int(m.group(2))
        if 1900 <= a <= 2100 and 1900 <= b <= 2100 and a <= b:
            rs.samples.append((a, b))
    if not rs.samples:
        for m in re.finditer(r"(\d{4})\s*年", full):
            y = int(m.group(1))
            if 1900 <= y <= 2100:
                rs.samples.append((y, y))
                break

    # ---- 交付形式 ----
    rs.wants_conclusion = bool(re.search(r"说明|解释|结论|分析结果|解读|评价", full))
    rs.wants_corr_matrix = bool(re.search(r"相关系数矩阵|相关性矩阵", full))

    # ---- 标准差口径：题目点名“样本/总体”时才约束口径（没说就不强求）----
    if re.search(r"总体\s*(的)?\s*标准差|标准差\s*[（(]\s*总体|population\s*std|pstdev", full, flags=re.IGNORECASE):
        rs.std_ddof = 0
    elif re.search(r"样本\s*(的)?\s*标准差|标准差\s*[（(]\s*样本|sample\s*std", full, flags=re.IGNORECASE):
        rs.std_ddof = 1

    # ---- 统计对象：题目点名“对 X 计算描述统计/均值/标准差”时记下 X ----
    # 只记录题目原文点名的列，不猜；是否真的用上由数据列与独立重算决定
    for pat in (
        r"对\s*`?([A-Za-z][A-Za-z0-9_]{2,})`?\s*(?:列|变量|序列)?\s*(?:计算|做|进行|求|统计|给出|输出)",
        r"`?([A-Za-z][A-Za-z0-9_]{2,})`?\s*(?:列|变量)?\s*的?\s*(?:描述性?统计|描述统计|均值|平均值|标准差|中位数)",
        r"(?:统计|汇总|描述)\s*`?([A-Za-z][A-Za-z0-9_]{2,})`?\s*(?:列|变量)?",
    ):
        m = re.search(pat, full)
        if m:
            cand = m.group(1)
            if not _is_format_token(cand) and cand.lower() not in _VAR_STOP:
                rs.focus_variable = cand
                break

    # ---- 歧义提示（只影响状态，不擅自补要求）----
    if not rs.metrics and not rs.families:
        rs.notes.append("题目里没有识别出明确的模型或统计指标，只能做执行/数据一致性检查")
    if re.search(r"年化", full) and not re.search(r"日|周|月|季度|年度|日频|月频", full):
        rs.notes.append("题目要求年化指标但未说明收益频率，年化口径无法唯一确定")
    return rs

