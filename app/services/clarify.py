"""模糊需求识别与主动追问（Agent 核心能力优化 · 能力三）。

目标：在**真正调用模型生成代码之前**判断需求是否足够，避免“用户只说一句
『帮我做回归分析』，Agent 就自己猜因变量并跑完整个流程”。

三种结论（对应任务要求的情况 A/B/C）：
    sufficient —— 信息充分，直接进入原有流程；
    defaults   —— 略有缺失但可按规则默认值执行，并在结果中明确声明用了哪些默认值；
    ask        —— 关键信息缺失/重大歧义，暂停执行并向用户提具体问题。

设计原则：
    - 纯确定性判断（不调用模型），因此可测试、可解释、不额外花钱；
    - 只追问真正影响方法与结果的关键条件（因变量、面板键、事件窗口等），
      不因为“没写显著性水平”这种可按默认值处理的小事打断用户；
    - 暂停不是失败：任务状态是 `awaiting_input`，不会被 A14 记成 failed；
    - 用户回答后由调用方把答案并入题目文本，再重新做一次完整性检查。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

ASK = "ask"
DEFAULTS = "defaults"
SUFFICIENT = "sufficient"

LEVEL_LABELS = {SUFFICIENT: "信息充分", DEFAULTS: "可按默认值执行", ASK: "需要用户补充"}

_ROLE_WORDS = ("因变量", "被解释变量", "自变量", "解释变量", "控制变量", "解释变量", "协变量")
_PANEL_WORDS = ("面板", "固定效应", "随机效应", "panel", "fe", "re")
# “数据是面板”不等于“要做面板模型”。只有点名了面板模型/固定效应/随机效应才进入面板键追问。
_PANEL_MODEL_WORDS = ("固定效应", "随机效应", "面板模型", "面板回归", "面板数据模型", "hausman", "panelols")
_REGRESSION_WORDS = (
    "回归", "OLS", "WLS", "2SLS", "工具变量", "Tobit", "Logit", "Probit",
    "固定效应", "随机效应", "面板模型", "面板回归", "PanelOLS",
)
_EVENT_WORDS = ("事件研究", "事件窗口", "CAR", "超额收益", "累计超额")
_ANALYSIS_WORDS = ("回归", "分析", "建模", "估计", "检验", "研究", "测算")
# 只有题目点名了具体方法（或规则引擎已匹配到方法）时，“没说因变量”才算真正歧义：
# 连方法都没有的题目（例如“跑一个分析”）无法构成具体追问，按规则默认口径执行。
_METHOD_WORDS = (
    "回归", "OLS", "WLS", "面板", "固定效应", "随机效应", "GARCH", "协整", "VAR",
    "ARIMA", "事件研究", "因子", "CAPM", "Logit", "Probit", "工具变量", "2SLS",
    "双重差分", "DID", "PSM", "倾向得分", "合成控制", "聚类",
)
# 这些方法本身已经规定了“谁对谁”的变量角色（CAPM 的因变量就是标的超额收益），
# 用户没写“因变量”三个字也不算歧义，不应打断。
_IMPLIED_DV_WORDS = (
    "CAPM", "资本资产定价", "单因子", "三因子", "五因子", "Fama-French", "FF3", "FF5",
    "市场模型", "市场回归", "事件研究", "GARCH", "协整", "VAR模型", "beta", "贝塔",
    "ARIMA", "双重差分", "DID", "PSM", "倾向得分", "合成控制",
)
# 题面已经用“A 对 B 的影响 / B 的决定因素 / 评估 A 对 B 的影响”把结果变量写死，
# 或明确要求“不固定因变量、由分析者说明选择理由”时，不应再追问用户。
_EXPLICIT_DV_CHOICE_WORDS = (
    "不固定因变量", "不指定因变量", "自主选择因变量", "自行选择因变量",
    "须显式说明所选因变量", "说明所选因变量", "说明选择理由",
)
_ID_HINTS = ("id", "code", "ticker", "symbol", "stkcd", "firm", "company", "个体", "股票代码")
_TIME_HINTS = ("date", "time", "year", "month", "quarter", "日期", "年份", "月份", "季度", "交易日期")
_TEXT_ID_WORDS = ("股票代码", "证券代码", "公司代码", "个体标识", "企业代码")
_TEXT_TIME_WORDS = ("交易日期", "日期", "月份", "月度", "年份", "年度", "季度")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _columns(files_profile: list[dict]) -> list[dict]:
    out: list[dict] = []
    for profile in files_profile or []:
        for col in profile.get("columns") or []:
            name = str(col.get("name") or "").strip()
            if name:
                out.append({"name": name, "dtype": str(col.get("dtype") or ""), "file": profile.get("name") or ""})
    return out


def _numeric(cols: list[dict]) -> list[str]:
    numeric_labels = ("整数", "浮点", "float", "int", "number")
    return [c["name"] for c in cols if any(x in c["dtype"].lower() for x in numeric_labels)]


def _mentioned(text: str, names: list[str]) -> list[str]:
    low = (text or "").lower()
    return [n for n in names if re.search(r"(?<![A-Za-z0-9_])" + re.escape(n.lower()) + r"(?![A-Za-z0-9_])", low)]


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    """词级匹配：英文缩写（fe/re/panel/CAR）必须独立成词，不能命中 ret/return 这类普通单词；
    中文关键词仍按包含匹配（中文没有词边界，包含即可）。"""
    low = (text or "").lower()
    for word in words:
        w = word.lower()
        if w.isascii() and w.isalpha():
            if re.search(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])", low):
                return True
        elif w in low:
            return True
    return False


def _has_outcome_structure(text: str) -> bool:
    """题面是否已经用自然语言固定了结果变量。

    30 题实测中，Q007/Q017/Q018/Q025/Q027/Q029 都因为只检查“因变量”三个字
    而被误追问；它们的题面其实写了“市场模型”“A 对 B 的影响”“B 的决定因素”
    “ARIMA/VAR”等，结果变量已经确定。这里用轻量的结构匹配做补充，不替代模型理解。
    """
    source = text or ""
    patterns = (
        r"[\u4e00-\u9fa5A-Za-z0-9_（）()·\-]{1,40}对[\u4e00-\u9fa5A-Za-z0-9_（）()·\-]{1,40}的影响",
        r"[\u4e00-\u9fa5A-Za-z0-9_（）()·\-]{1,40}的决定因素",
        r"影响[\u4e00-\u9fa5A-Za-z0-9_（）()·\-]{1,40}的因素",
        r"评估[\u4e00-\u9fa5A-Za-z0-9_（）()·\-]{1,40}对[\u4e00-\u9fa5A-Za-z0-9_（）()·\-]{1,40}的影响",
    )
    return any(re.search(pattern, source) for pattern in patterns)


@dataclass
class ClarityResult:
    level: str = SUFFICIENT
    questions: list[dict] = field(default_factory=list)
    defaults: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    signals: dict = field(default_factory=dict)
    round_no: int = 0

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "label": LEVEL_LABELS.get(self.level, self.level),
            "questions": list(self.questions),
            "defaults": list(self.defaults),
            "reasons": list(self.reasons),
            "signals": dict(self.signals),
            "round_no": int(self.round_no),
            "checked_at": _now(),
        }


def assess(
    question_text: str,
    *,
    doc: str = "",
    profile=None,
    files_profile: list[dict] | None = None,
    round_no: int = 0,
    max_rounds: int = 2,
) -> ClarityResult:
    """判断需求完整性。profile 是 rules_v2.TaskProfile（可为 None）。"""
    text = (question_text or "").strip()
    # 长文档只取前 6000 字符做“是否提到”的判断，避免把整篇文献当题目
    source_text = (text + "\n" + (doc or "")[:6000]).strip()
    cols = _columns(files_profile or [])
    names = [c["name"] for c in cols]
    numeric = _numeric(cols)
    lowered_names = [n.lower() for n in names]

    mentioned_cols = _mentioned(source_text, names)
    role_words = [w for w in _ROLE_WORDS if w in source_text]
    has_panel_words = _has_word(source_text, _PANEL_WORDS)
    has_panel_model = _has_word(source_text, _PANEL_MODEL_WORDS)
    has_regression = _has_word(source_text, _REGRESSION_WORDS)
    has_outcome = _has_outcome_structure(text)
    explicit_dv_choice = _has_word(text, _EXPLICIT_DV_CHOICE_WORDS)
    has_event_words = _has_word(source_text, _EVENT_WORDS)
    analysis_intent = any(w in source_text for w in _ANALYSIS_WORDS)
    has_id = any(any(h in n for h in _ID_HINTS) for n in lowered_names)
    has_time = any(any(h in n for h in _TIME_HINTS) for n in lowered_names)
    text_has_id = _has_word(source_text, _TEXT_ID_WORDS)
    text_has_time = _has_word(source_text, _TEXT_TIME_WORDS)
    explicit_panel_dims = bool(
        re.search(
            r"(行业|年度|年份|月份|股票|公司|个体|时间|截面)"
            r"[^。；\n]{0,12}"
            r"(行业|年度|年份|月份|股票|公司|个体|时间|截面)",
            source_text,
        )
    )

    signals = {
        "question_chars": len(text),
        "doc_chars": len(doc or ""),
        "columns": names[:40],
        "numeric_columns": numeric[:20],
        "mentioned_columns": mentioned_cols,
        "role_words": role_words,
        "analysis_intent": analysis_intent,
        "panel_words": has_panel_words,
        "event_words": has_event_words,
        "has_id_column": has_id,
        "has_time_column": has_time,
        "task_types": list(getattr(profile, "task_types", []) or []),
        "methods": list(getattr(profile, "methods", []) or []),
        "round_no": round_no,
    }

    result = ClarityResult(round_no=round_no, signals=signals)

    # ---------- 默认值说明（情况 B 的内容，信息充分时也可以作为执行口径声明） ----------
    defaults: list[str] = []
    if not re.search(r"显著(性)?水平|置信(水平|度)|0\.0[15]|1%|5%|10%", source_text):
        defaults.append("显著性水平：未指定，按规则表 3-3 默认 0.05（结果中标注 ***/**/*）")
    if not re.search(r"缺失|空值|nan|填补|插值|删除", source_text, re.I):
        defaults.append("缺失值：按规则第五章分级处理（关键变量缺失需声明，不得静默丢行）")
    if not re.search(r"缩尾|winsor", source_text, re.I):
        defaults.append("极端值：连续变量按上下各 1% 缩尾并声明影响观测数（规则表 3-3）")
    if any(w in source_text for w in ("抽样", "bootstrap", "模拟", "随机")):
        defaults.append("随机性：固定随机种子并在代码中显式写出（规则 7.2）")
    if not re.search(r"聚类|robust|稳健|HAC|异方差", source_text, re.I):
        defaults.append("标准误：题目未要求稳健/聚类标准误，按所选方法的规则默认口径并在结论中说明")
    result.defaults = defaults

    questions: list[dict] = []
    reasons: list[str] = []

    if not cols:
        reasons.append("没有可用的数据文件字段，无法判断变量")
        questions.append(
            {
                "id": "data_file",
                "question": "本次分析要使用哪个数据文件？请先上传包含变量的数据文件。",
                "why": "没有数据文件时无法做任何真实计算，也不能凭空假设字段。",
                "options": [],
            }
        )

    # ---------- 关键条件 1：回归类任务没说清因变量 ----------
    # 方法本身已固定变量角色（CAPM/因子模型/市场模型/ARIMA/VAR/DID/PSM/合成控制等）时不算歧义；
    # 题面已用“A 对 B 的影响 / B 的决定因素”写死结果变量时也不算歧义；
    # Q013 明确要求分析者自选因变量并说明理由，更不应把选择权推回用户。
    implied_roles = _has_word(source_text, _IMPLIED_DV_WORDS)
    has_method = bool(signals["methods"]) or _has_word(source_text, _METHOD_WORDS)
    if (
        analysis_intent
        and has_regression
        and numeric
        and has_method
        and not implied_roles
        and not has_outcome
        and not explicit_dv_choice
    ):
        explicit_role = any(w in source_text for w in ("因变量", "被解释变量"))
        if not explicit_role and not mentioned_cols and len(numeric) >= 2:
            reasons.append(f"题目只表达了分析意图，未指明因变量；数据中有 {len(numeric)} 个数值列")
            questions.append(
                {
                    "id": "dependent_variable",
                    "question": "请指定因变量（被解释变量）是哪一列？",
                    "why": "因变量决定模型设定和全部统计量；猜错会让整条分析路线失效。",
                    "options": numeric[:12],
                }
            )
        elif not explicit_role and len(mentioned_cols) >= 3 and len(numeric) >= 2:
            reasons.append("题目提到多个变量，但没有说明哪个是因变量")
            questions.append(
                {
                    "id": "dependent_variable",
                    "question": "你希望把哪个变量作为因变量？目前数据中有多个可能的解释变量，请确认研究设定。",
                    "why": "同一组变量换一个因变量就是另一条研究问题，不能由系统替你决定。",
                    "options": mentioned_cols[:12],
                }
            )

    # ---------- 关键条件 2：面板/固定效应但缺少个体或时间列 ----------
    # 仅有“面板数据”这个数据描述不触发；必须点名面板模型/固定效应/随机效应；
    # 题面已经写明“行业×年度”“股票×月份”等维度，或列名/题面已有两类标识时也不追问。
    if (
        has_panel_model
        and cols
        and not (has_id and has_time)
        and not (text_has_id and text_has_time)
        and not explicit_panel_dims
    ):
        missing = []
        if not has_id:
            missing.append("个体标识列（如 code / id）")
        if not has_time:
            missing.append("时间列（如 date / year）")
        reasons.append("题目要求面板/固定效应，但数据缺少：" + "、".join(missing))
        questions.append(
            {
                "id": "panel_keys",
                "question": "要做面板/固定效应模型，需要个体标识和时间标识。数据里哪两列分别是"
                          "个体（股票/公司）和时间？",
                "why": "没有面板键就无法构造个体/时间维度，固定效应与聚类标准误都会失去意义。",
                "options": names[:16],
            }
        )

    # ---------- 关键条件 3：事件研究但缺少日期列 ----------
    if has_event_words and cols and not has_time:
        reasons.append("题目是事件研究，但数据缺少日期列，无法确定事件窗口")
        questions.append(
            {
                "id": "event_window",
                "question": "事件研究需要事件日期与窗口。请说明事件日期所在列，以及事件窗口（如 [-5, +5] 个交易日）。",
                "why": "没有事件日期与窗口就无法计算异常收益/CAR。",
                "options": [],
            }
        )

    # ---------- 关键条件 4：题目过短且没有任何变量/字段信息 ----------
    if (text and len(text) <= 24 and analysis_intent and has_method
            and not mentioned_cols and not role_words and not implied_roles
            and not questions):
        if not any(q["id"] == "analysis_goal" for q in questions):
            reasons.append("题目过短，未说明研究对象、变量或希望回答的问题")
            questions.append(
                {
                    "id": "analysis_goal",
                    "question": "请补充：你想研究什么问题？因变量、关键解释变量分别是什么？",
                    "why": "只有分析动作没有研究设定时，任何模型选择都是猜测。",
                    "options": [],
                }
            )

    # 只问最必要的 3 个，并按“因变量 > 面板键 > 事件窗口 > 目标”排序
    order = {"dependent_variable": 0, "panel_keys": 1, "event_window": 2, "analysis_goal": 3, "data_file": 4}
    questions.sort(key=lambda q: order.get(q["id"], 9))
    questions = questions[:3]

    if questions and round_no < max(0, int(max_rounds)):
        result.level = ASK
        result.questions = questions
        result.reasons = reasons
        return result

    if questions and round_no >= max(0, int(max_rounds)):
        # 已经追问到上限：不再无限打断用户，按默认路径执行并把不确定性写进声明
        result.level = DEFAULTS
        result.reasons = reasons + [
            f"已完成 {round_no} 轮追问仍未完全明确，按规则默认口径继续；关键假设会写入结果声明"
        ]
        result.defaults = defaults + [
            "需求完整性：部分信息缺失，已按规则默认口径执行，结论仅适用于当前可确认的设定"
        ]
        return result

    if defaults:
        result.level = DEFAULTS
        result.reasons = ["信息足够执行，但有几项采用了规则默认值"]
        return result

    result.level = SUFFICIENT
    result.reasons = ["关键信息（任务类型、变量、数据文件、方法）足以执行"]
    return result


def merge_answers(question_text: str, answers: list[dict], *, round_no: int = 1) -> str:
    """把用户补充回答并入题目文本（保留原始问题，追加“补充说明”块）。"""
    lines: list[str] = []
    for item in answers or []:
        q = str(item.get("question") or item.get("id") or "").strip()
        a = str(item.get("answer") or "").strip()
        if not a:
            continue
        lines.append(f"- 问题：{q}\n  回答：{a}" if q else f"- {a}")
    if not lines:
        return question_text or ""
    block = f"\n\n【用户补充说明（第 {round_no} 轮）】\n" + "\n".join(lines)
    return (question_text or "").rstrip() + block


def unanswered_questions(clarity: dict | None) -> list[dict]:
    if not clarity:
        return []
    if clarity.get("status") not in {"awaiting_input", "asked"}:
        return []
    return list(clarity.get("questions") or [])
