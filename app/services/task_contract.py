"""任务契约：把题目里可确定的样本、期间、代码、单位、必做诊断抽成结构化约束。

为什么需要它
------------
A8 代码生成只把题目原文交给模型，题目里的“与 Q010 相同样本”“样本期
2021-01~2024-12”“5 只股票”“IVOL 乘 √21”等硬约束没有被变成可执行断言。
模型可以写出一段能跑、甚至 A12 内部自洽的代码，但样本、单位、诊断步骤与题目
不是同一个东西。第三轮验收的 Q011/Q012/Q016/Q017/Q023/Q028 都属于这一类。

本模块只做**确定性抽取**，不调用大模型、不读数据库、不猜测题面没有写的信息：
- 题面明确写了什么，就抽什么；
- 抽不到就留空，绝不补默认值；
- 抽出的约束同时用于提示词（让模型看见）和 A12 硬校验（让结果无法蒙混）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# A 股常见代码段 + 指数代码段；只匹配独立 6 位数字，避免把年份、金额当成代码。
STOCK_CODE_RE = re.compile(r"(?<![0-9A-Za-z])((?:60|68|00|30|43|83|87|92|39)\d{4})(?![0-9])")
QUESTION_REF_RE = re.compile(r"\bQ\s*0*(\d{1,3})\b", re.IGNORECASE)
EXCLUDED_CODE_RE = re.compile(
    r"(?:不得|不要|禁止|不能|而非|不是).{0,24}?"
    r"((?:60|68|00|30|43|83|87|92|39)\d{4})"
)

# 2021-01~2024-12 / 2021年1月至2024年12月
PERIOD_EXACT_RE = re.compile(
    r"(\d{4})\s*[-/年]\s*(\d{1,2})\s*月?\s*"
    r"(?:至|到|~|～|—|–)\s*"
    r"(\d{4})\s*[-/年]\s*(\d{1,2})\s*月?"
)
# 2010~2014 / 2010年至2014年
PERIOD_YEAR_RE = re.compile(
    r"(\d{4})\s*年?\s*(?:至|到|~|～|—|–)\s*(\d{4})\s*年?"
)

COUNT_STOCK_RE = re.compile(
    r"(\d[\d,]*)\s*只\s*(?:A\s*股)?\s*(?:股票|个股|标的|公司|ETF)"
)
COUNT_SAMPLE_RE = re.compile(
    r"(?:样本量|样本数|有效样本|观测数|公司-年样本量|股票-月样本数|股票-月样本数)"
    r"[ \t]*(?:为|是|约|共|：|:)?[ \t]*([\d,]+)"
)
MIN_MONTHS_RE = re.compile(r"至少\s*(\d+)\s*个有效月份")
ANNUAL_FACTOR_RE = re.compile(r"(?:√|sqrt\s*\(?\s*)(\d{2,3})", re.IGNORECASE)


@dataclass(frozen=True)
class Period:
    start_year: int
    start_month: int | None
    end_year: int
    end_month: int | None

    def text(self) -> str:
        if self.start_month and self.end_month:
            return f"{self.start_year}-{self.start_month:02d}~{self.end_year}-{self.end_month:02d}"
        return f"{self.start_year}~{self.end_year}"

    def as_dict(self) -> dict:
        return {
            "start_year": self.start_year,
            "start_month": self.start_month,
            "end_year": self.end_year,
            "end_month": self.end_month,
            "text": self.text(),
        }


@dataclass
class TaskContract:
    stock_codes: list[str] = field(default_factory=list)
    excluded_codes: list[str] = field(default_factory=list)
    periods: list[Period] = field(default_factory=list)
    n_stocks: int | None = None
    sample_size: int | None = None
    min_months: int | None = None
    annual_factor: int | None = None
    reference_questions: list[str] = field(default_factory=list)
    requires_reference_sample: bool = False
    required_checks: list[str] = field(default_factory=list)
    unit: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not any(
            [
                self.stock_codes,
                self.excluded_codes,
                self.periods,
                self.n_stocks,
                self.sample_size,
                self.min_months,
                self.annual_factor,
                self.reference_questions,
                self.required_checks,
                self.unit,
            ]
        )

    def as_dict(self) -> dict:
        return {
            "stock_codes": list(self.stock_codes),
            "excluded_codes": list(self.excluded_codes),
            "periods": [p.as_dict() for p in self.periods],
            "n_stocks": self.n_stocks,
            "sample_size": self.sample_size,
            "min_months": self.min_months,
            "annual_factor": self.annual_factor,
            "reference_questions": list(self.reference_questions),
            "requires_reference_sample": self.requires_reference_sample,
            "required_checks": list(self.required_checks),
            "unit": self.unit,
            "notes": list(self.notes),
        }

    def prompt_block(self) -> str:
        """给代码生成/修复提示词用的短文本；没有可抽约束时返回空串。"""
        if self.empty:
            return ""
        lines: list[str] = ["本题的硬约束（后端从题目确定性抽取，必须逐条落实）："]
        if self.stock_codes:
            lines.append(f"- 必须使用且只使用这些代码：{'、'.join(self.stock_codes)}；代码中要有显式筛选。")
        if self.excluded_codes:
            lines.append(f"- 禁止使用这些代码：{'、'.join(self.excluded_codes)}（题面已排除）。")
        if self.periods:
            lines.append(
                "- 样本期必须严格落在："
                + "；".join(p.text() for p in self.periods)
                + "；代码中要有显式日期过滤，不得用全样本替代。"
            )
        if self.n_stocks:
            lines.append(f"- 股票/标的数量必须为 {self.n_stocks} 只；在 RESULT_JSON 输出 n_stocks。")
        if self.sample_size:
            lines.append(f"- 题面给出的样本量为 {self.sample_size}；在 RESULT_JSON 输出 sample_size，必须与之一致。")
        if self.min_months:
            lines.append(f"- 每只股票至少 {self.min_months} 个有效月份；不足的股票必须剔除并报告。")
        if self.annual_factor:
            lines.append(
                f"- 题面指定的年化因子是 √{self.annual_factor}；不得改用 √252 或其它因子，"
                "并在 RESULT_JSON 输出 annual_factor。"
            )
        if self.reference_questions:
            refs = "、".join(self.reference_questions)
            lines.append(
                f"- 本题引用 {refs} 的样本/模型；必须复用同一股票池、同一月份区间、同一样本量，"
                "不得改成全市场 pooled 或另一套样本。代码中显式输出 sample_size、sample_start、sample_end、stock_codes。"
            )
        if self.required_checks:
            labels = {
                "parallel": "平行趋势（事件研究系数 + 处理前联合检验）",
                "var_stability": "VAR 稳定性（特征根模最大值 + 是否稳定）",
                "first_stage": "IV 第一阶段（工具变量系数 + 偏 F）",
                "psm_balance": "PSM 平衡性（匹配后 SMD 最大值）",
                "synthetic": "合成控制（处理前/后 RMSPE、权重和）",
                "tobit": "Tobit（σ、对数似然、LR，LR 不得为负）",
                "garch": "GARCH（ω>0、α≥0、β≥0、α+β<1）",
                "monotonic": "分组单调性（Spearman 秩相关）",
                "adf": "ADF（统计量、p 值、滞后阶数、有效样本）",
                "forecast": "样本外预测（RMSE/MAE/MAPE）",
                "classification": "样本外分类（AUC、混淆矩阵）",
                "fama_macbeth": "Fama–MacBeth（两阶段月份数、最少横截面股票数）",
            }
            lines.append(
                "- 必须真实计算并在 RESULT_JSON 输出："
                + "；".join(labels.get(x, x) for x in self.required_checks)
                + "。缺任何一项，A12 会直接判失败。"
            )
        if self.unit:
            unit_label = "百分数（如 5 表示 5%）" if self.unit == "percent" else "小数（如 0.05 表示 5%）"
            lines.append(f"- 收益率/比率单位按题面统一为{unit_label}；不得两套口径混用。")
        if self.notes:
            lines.append("- 题面未限定、需要你显式说明的口径：" + "；".join(self.notes[:4]))
        return "\n".join(lines) if len(lines) > 1 else ""


def _to_int(text: str) -> int | None:
    try:
        return int(str(text).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _periods(text: str) -> list[Period]:
    found: list[Period] = []
    for m in PERIOD_EXACT_RE.finditer(text):
        p = Period(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
        if (p.start_year, p.start_month or 0) <= (p.end_year, p.end_month or 12):
            found.append(p)
    for m in PERIOD_YEAR_RE.finditer(text):
        p = Period(int(m.group(1)), None, int(m.group(2)), None)
        if p.start_year <= p.end_year:
            found.append(p)
    # 去掉被精确期间包含的同年范围（例如“2021-01~2024-12”又匹配到“2021~2024”）
    out: list[Period] = []
    seen: set[tuple] = set()
    for p in found:
        key = (p.start_year, p.start_month, p.end_year, p.end_month)
        if key in seen:
            continue
        contained = any(
            q is not p
            and q.start_month is not None
            and q.start_year == p.start_year
            and q.end_year == p.end_year
            and p.start_month is None
            for q in found
        )
        if contained:
            continue
        seen.add(key)
        out.append(p)
    return sorted(out, key=lambda x: (x.start_year, x.start_month or 0, x.end_year, x.end_month or 12))


def extract(question_text: str, question_doc: str = "") -> TaskContract:
    """从题目文本 + 附件正文抽任务契约；抽不到就留空。"""
    # 关键：优先只用“本题题干”抽契约。附件正文往往是整份 100 题题库，
    # 从里面抽会把别的题的“30 只股票”“4 个观测”误当成本题契约（Q035 的
    # sample_size=4 就是这样来的）。只有题干为空时才退回用附件正文。
    text = question_text or ""
    if not text.strip():
        text = (question_doc or "")[:8000]
    contract = TaskContract()

    excluded = {m.group(1) for m in EXCLUDED_CODE_RE.finditer(text)}
    contract.excluded_codes = sorted(excluded)
    contract.stock_codes = sorted({m.group(1) for m in STOCK_CODE_RE.finditer(text)} - excluded)

    contract.periods = _periods(text)

    m = COUNT_STOCK_RE.search(text)
    if m:
        contract.n_stocks = _to_int(m.group(1))
    m = COUNT_SAMPLE_RE.search(text)
    if m:
        n = _to_int(m.group(1))
        # “观测数\n4. 标准差...”里的 4 是列表序号，不是样本量；题面真实
        # 样本量不会小于 10。
        if n >= 10:
            contract.sample_size = n
    m = MIN_MONTHS_RE.search(text)
    if m:
        contract.min_months = _to_int(m.group(1))
    m = ANNUAL_FACTOR_RE.search(text)
    if m:
        contract.annual_factor = _to_int(m.group(1))

    refs: list[str] = []
    for m in QUESTION_REF_RE.finditer(text):
        num = int(m.group(1))
        if 1 <= num <= 999:
            refs.append(f"Q{num:03d}")
    contract.reference_questions = sorted(set(refs))
    contract.requires_reference_sample = bool(
        contract.reference_questions
        and re.search(r"相同(?:的)?样本|同一(?:个)?样本|沿用|完全相同的股票与月份", text)
    )

    checks: list[str] = []
    if re.search(r"平行趋势|pre[\s_-]?trend", text, re.IGNORECASE):
        checks.append("parallel")
    if re.search(r"稳定性诊断|特征根模|AR\s*根|VAR", text, re.IGNORECASE) and re.search(
        r"稳定|特征根", text
    ):
        checks.append("var_stability")
    if re.search(r"第一阶段|弱工具|偏\s*F", text, re.IGNORECASE) and re.search(
        r"工具变量|IV|2SLS", text, re.IGNORECASE
    ):
        checks.append("first_stage")
    # “平衡性”也常用于面板平衡性（Q014），不能只凭这个词就要求 PSM 的 SMD。
    if re.search(r"PSM|倾向得分|倾向匹配|匹配", text, re.IGNORECASE) and re.search(
        r"平衡性|SMD|标准化均值差", text, re.IGNORECASE
    ):
        checks.append("psm_balance")
    if re.search(r"RMSPE|合成控制", text, re.IGNORECASE):
        checks.append("synthetic")
    if re.search(r"Tobit", text, re.IGNORECASE):
        checks.append("tobit")
    if re.search(r"GARCH", text, re.IGNORECASE):
        checks.append("garch")
    if re.search(r"Spearman", text, re.IGNORECASE) and "单调" in text:
        checks.append("monotonic")
    if re.search(r"\bADF\b|单位根", text, re.IGNORECASE):
        checks.append("adf")
    if re.search(r"ARIMA|样本外预测", text, re.IGNORECASE) and re.search(r"RMSE|预测误差", text):
        checks.append("forecast")
    if re.search(r"Logit|Probit", text, re.IGNORECASE) and re.search(r"AUC|样本外", text, re.IGNORECASE):
        checks.append("classification")
    if re.search(r"Fama[\s–-]*MacBeth", text, re.IGNORECASE):
        checks.append("fama_macbeth")
    contract.required_checks = checks

    if re.search(r"收益率[^。；\n]{0,12}[（(]\s*%\s*[）)]|以\s*%\s*表示|单位为\s*%|百分点", text):
        contract.unit = "percent"
    elif re.search(r"小数|以小数表示", text):
        contract.unit = "decimal"

    if contract.requires_reference_sample:
        contract.notes.append("引用题未随本任务提供，必须从数据文件和字段反查同一股票池/期间，不得默认全市场")
    if contract.stock_codes and len(contract.stock_codes) == 1 and contract.n_stocks and contract.n_stocks > 1:
        contract.notes.append("题面只给出一个代码但要求多只标的，需说明其余标的如何确定")
    return contract
