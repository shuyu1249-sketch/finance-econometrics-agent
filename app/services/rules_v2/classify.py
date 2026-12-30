"""规则 V2.0 · 第三章：任务识别（多标签 + 四项条件判断 + 信息充分性）。

纯规则、纯函数、不调用模型：与 A12 的题目解析一样，识别能力不依赖大模型是否在线。
识别结果只做三件事：
1. 给规划器决定“完整规划”还是“轻量路径”；
2. 给代码生成/判断/修复提示词提供结构化的任务口径；
3. 给检查器决定要跑哪些课程特定检查。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.services.rules_v2 import loader

# 需要真实数据与完整执行的类型（T1/T2 是纯理论/推导，可走轻量路径）
SUBSTANTIVE = {"T3", "T4", "T5", "T6", "T7", "T8", "T9"}

_ASCII_RE = re.compile(r"^[A-Za-z0-9_\-\. ]+$")


def _hit(text: str, trigger: str) -> bool:
    """中文按子串命中；纯英文/数字按词边界命中，避免 var 命中 variable。"""
    trig = (trigger or "").strip()
    if not trig:
        return False
    if _ASCII_RE.match(trig):
        pat = r"(?<![A-Za-z0-9_])" + re.escape(trig) + r"(?![A-Za-z0-9_])"
        return bool(re.search(pat, text, flags=re.IGNORECASE))
    return trig.lower() in text.lower()


def _first_hit(text: str, triggers: list[str]) -> str:
    for trig in triggers:
        if _hit(text, trig):
            return trig
    return ""


@dataclass
class TaskProfile:
    text: str = ""
    doc: str = ""
    task_types: list[str] = field(default_factory=list)          # ["T5","T6"]
    type_labels: list[str] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)        # T5 -> 命中的原词
    data_structure: str = "unknown"                               # panel/timeseries/cross_section/pooled/unknown
    dependent_type: str = "unknown"                               # binary/censored/.../continuous/unknown
    has_event: bool = False
    endogeneity: bool = False
    methods: list[str] = field(default_factory=list)              # 方法族 key（第六章）
    has_data_files: bool = False
    light_path: bool = False
    blocking: list[dict] = field(default_factory=list)            # 阻塞项（必须提问）
    advisories: list[dict] = field(default_factory=list)          # 非阻塞缺失（按默认值处理并声明）
    notes: list[str] = field(default_factory=list)

    @property
    def combined_text(self) -> str:
        return "\n".join(x for x in (self.text, self.doc) if x).strip()

    @property
    def substantive(self) -> bool:
        return bool(set(self.task_types) & SUBSTANTIVE)

    @property
    def labels(self) -> str:
        return "、".join(self.type_labels) or "未识别"

    def to_dict(self) -> dict:
        return {
            "task_types": list(self.task_types),
            "type_labels": list(self.type_labels),
            "evidence": dict(self.evidence),
            "data_structure": self.data_structure,
            "dependent_type": self.dependent_type,
            "has_event": self.has_event,
            "endogeneity": self.endogeneity,
            "methods": list(self.methods),
            "has_data_files": self.has_data_files,
            "light_path": self.light_path,
            "blocking": list(self.blocking),
            "advisories": list(self.advisories),
            "notes": list(self.notes),
        }


def _structure(text: str) -> str:
    cond = loader.load().get("conditions", {}).get("data_structure", {})
    for key in ("panel", "timeseries", "cross_section", "pooled"):
        for trig in cond.get(key, []):
            if _hit(text, trig):
                return key
    return "unknown"


def _dependent_type(text: str) -> str:
    cond = loader.load().get("conditions", {}).get("dependent_type", {})
    for key in ("binary", "censored", "multi", "count", "ordered", "continuous"):
        for trig in cond.get(key, []):
            if _hit(text, trig):
                return key
    return "unknown"


def _methods(text: str) -> list[str]:
    out: list[str] = []
    for item in loader.methods():
        triggers = list(item.get("triggers") or [])
        if any(_hit(text, t) for t in triggers):
            out.append(str(item.get("key")))
    return out


def _blocking(text: str, has_data: bool, substantive: bool, methods: list[str]) -> list[dict]:
    """只把**客观可判定**的缺信息列为阻塞：
    - 明确要做数据分析但一个数据文件都没有（系统能确定的事实）；
    - 其它（因变量/事件日/面板键）需要读数据后才能定的，先作为“需澄清项”交给模型在代码注释与结论里说明，
      不在入口处凭空猜测用户意图（避免误伤本来能跑的任务）。
    """
    items: list[dict] = []
    if substantive and not has_data:
        # 题目自己声明“不需要数据/纯理论/仅推导”时不阻塞
        waiver = re.search(r"无需数据|不用数据|不需要数据|不提供数据|纯理论|仅推导|只解释概念", text)
        if not waiver:
            spec = next(
                (b for b in loader.load().get("conditions", {}).get("blocking", []) if b.get("key") == "no_data"),
                {"key": "no_data", "label": "要求做数据分析但没有任何数据文件", "ask": "请上传数据文件"},
            )
            items.append(dict(spec))
    return items


def _advisories(text: str, structure: str, dependent: str, has_event: bool, methods: list[str]) -> list[dict]:
    out: list[dict] = []
    if "panel" in methods and structure != "panel":
        out.append({"key": "panel_keys", "label": "按面板模型处理，但题目未明确个体/时间标识（运行时按数据实际列识别）"})
    if "iv" in methods:
        out.append({"key": "iv_instrument", "label": "涉及工具变量：若题目未指定工具变量，需在结论中说明识别策略与前提"})
    if "event" in methods and not has_event:
        out.append({"key": "event_window", "label": "未给出事件窗：默认采用 (−5,10)，估计窗约 200 交易日止于 −10"})
    if "limited" in methods and dependent == "unknown":
        out.append({"key": "dependent_type", "label": "未说明因变量类型：按题目与数据实际分布判断，并在结论中声明"})
    if re.search(r"年化", text) and not re.search(r"日频|月频|周频|季度|年度", text):
        out.append({"key": "annualize", "label": "要求年化但未说明收益频率：年化口径需在结论中声明"})
    return out


def classify(text: str, doc: str = "", *, has_data_files: bool = False) -> TaskProfile:
    """识别任务类型与条件，返回 TaskProfile（永不抛异常式失败，最差返回空标签+说明）。"""
    profile = TaskProfile(text=(text or "").strip(), doc=(doc or "").strip(), has_data_files=bool(has_data_files))
    full = profile.combined_text
    if not full:
        profile.notes.append("题目为空：没有文本题目，也没有题目文件正文")
        return profile

    for item in loader.task_types():
        code = str(item.get("code"))
        trig = _first_hit(full, list(item.get("triggers") or []))
        if trig:
            profile.task_types.append(code)
            profile.type_labels.append(f"{code} {item.get('name')}")
            profile.evidence[code] = trig

    # 多步综合：命中 T9 关键词，或实质类型 ≥3 个，也视为综合任务
    substantive_hits = [c for c in profile.task_types if c in SUBSTANTIVE and c != "T9"]
    if "T9" not in profile.task_types and len(substantive_hits) >= 3:
        item = loader.task_type("T9") or {"code": "T9", "name": "综合任务"}
        profile.task_types.append("T9")
        profile.type_labels.append("T9 综合任务")
        profile.evidence["T9"] = f"命中 {len(substantive_hits)} 类子任务"

    profile.data_structure = _structure(full)
    profile.dependent_type = _dependent_type(full)
    profile.has_event = bool(re.search(r"事件研究|事件窗|公告日|累计异常收益|\bCAR\b", full, flags=re.IGNORECASE))
    profile.endogeneity = bool(
        re.search(r"内生|工具变量|两阶段|2SLS|遗漏变量|互为因果|测量误差|IV\b", full, flags=re.IGNORECASE)
    )
    profile.methods = _methods(full)
    if profile.has_event and "event" not in profile.methods:
        profile.methods.append("event")

    # 题目自己声明“不需要数据/纯理论/仅推导”时，按概念题处理：
    # 去掉由“计算/CAPM/回归”等字面触发出来的实质类型，避免把纯概念题误判成建模任务。
    theory_only = bool(
        re.search(r"无需数据|不用数据|不需要数据|不需要计算|不做计算|不提供数据|纯理论|仅推导|只解释概念", full)
    ) and not has_data_files
    if theory_only:
        kept = [c for c in profile.task_types if c in {"T1", "T2"}]
        if "T1" not in kept and (profile.text or profile.doc):
            item = loader.task_type("T1") or {"code": "T1", "name": "概念解释"}
            kept.insert(0, "T1")
            profile.type_labels.append(f"T1 {item.get('name')}")
            profile.evidence.setdefault("T1", "题目声明纯概念/无需数据")
        profile.task_types = kept
        profile.type_labels = [lab for lab in profile.type_labels
                               if str(lab).split()[0] in kept] or profile.type_labels[:1]
        profile.notes.append("题目声明不需要数据计算：按概念题轻量路径处理")

    # 只有 T1/T2（或什么都没识别出）才走轻量路径；T6/T8/T9 必须完整规划
    profile.light_path = bool(profile.task_types) and not profile.substantive
    profile.blocking = _blocking(full, bool(has_data_files), profile.substantive, profile.methods)
    profile.advisories = _advisories(full, profile.data_structure, profile.dependent_type, profile.has_event, profile.methods)

    if not profile.task_types:
        profile.notes.append("未识别出明确任务类型：按通用数据分析流程执行，并在结论中说明任务口径")
    return profile
