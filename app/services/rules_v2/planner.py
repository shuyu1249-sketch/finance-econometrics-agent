"""规则 V2.0 · 第四章：任务规划 + 第六章：方法确定（合并在一处，便于保持“前提→方法→参数”的顺序）。

输出一份**可执行计划**，不是一段散文：
- 路径：light（T1/T2）/ full（T3—T9）；
- 子任务骨架（读取→质量→预处理→描述→建模→检验→输出），每步带“中间结果落盘”要求；
- 方法清单：每个方法族的前提核对状态（met / unmet / unverified）与降级路径；
- 参数清单：来自表3-3 的默认值，逐条写清“来源”，供提示词与最终声明使用；
- 输出要素：按表9-1 汇总本次必须交付的要素；
- 就绪检查：缺什么、是否会阻塞。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.services.rules_v2 import loader
from app.services.rules_v2.classify import TaskProfile


@dataclass
class MethodPlan:
    key: str
    label: str
    chapter: str
    family: str
    preconditions: list[str] = field(default_factory=list)
    prereq_status: str = "unverified"     # met / unmet / unverified
    prereq_note: str = ""
    params: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    libraries: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    common_errors: list[str] = field(default_factory=list)
    degradation: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "chapter": self.chapter,
            "family": self.family,
            "preconditions": list(self.preconditions),
            "prereq_status": self.prereq_status,
            "prereq_note": self.prereq_note,
            "params": list(self.params),
            "steps": list(self.steps),
            "libraries": list(self.libraries),
            "diagnostics": list(self.diagnostics),
            "common_errors": list(self.common_errors),
            "degradation": list(self.degradation),
        }


@dataclass
class Plan:
    path: str = "full"
    subtasks: list[dict] = field(default_factory=list)
    methods: list[MethodPlan] = field(default_factory=list)
    params: list[dict] = field(default_factory=list)          # 默认参数（含来源）
    required_outputs: list[str] = field(default_factory=list)
    optional_outputs: list[str] = field(default_factory=list)
    readiness: list[str] = field(default_factory=list)        # 未就绪项（不阻塞也要写进声明）
    blocking: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "subtasks": list(self.subtasks),
            "methods": [m.to_dict() for m in self.methods],
            "params": list(self.params),
            "required_outputs": list(self.required_outputs),
            "optional_outputs": list(self.optional_outputs),
            "readiness": list(self.readiness),
            "blocking": list(self.blocking),
        }


FULL_SKELETON = [
    (
        "读取与结构摘要",
        "按 5.1 容错读取（utf-8→gbk→gb18030，分隔符/工作表备选），输出表名、行列数、列名与 dtype、前几行样例",
        "结构摘要、数据快照（清洗前）",
    ),
    (
        "数据质量检查",
        "六项检查：类型、缺失、重复、异常、逻辑、时间连续性；按 5.4 分级（自动留痕/说明后处理/停止报告）",
        "质量报告、缺失与重复计数、异常清单",
    ),
    (
        "预处理与变量构造",
        "缺失与重复按分级处理并留痕；连续变量按需缩尾（默认上下 1%）；按 5.5 构造变量（log/虚拟变量/滞后/二次项）",
        "清洗后数据快照、处理动作清单",
    ),
    (
        "描述统计",
        "输出描述统计表（均值/中位数/标准差/最值/偏度/峰度，标注标准差口径）与相关矩阵",
        "描述统计表、相关矩阵",
    ),
    (
        "方法估计",
        "按方法清单估计；参数必须显式写出（阶数、窗口、标准误类型、聚类层级）",
        "回归/模型对象、系数表、样本量",
    ),
    (
        "检验与诊断",
        "按方法族跑诊断与课程特定检查（VIF/ Hausman/ 平行趋势/ ADF/ ARCH-LM/ KMO 等）",
        "检验统计量与 p 值、残差诊断",
    ),
    (
        "结果输出",
        "按第九章组织：先结论后支撑；数值只来自真实执行；写清默认参数、数据处理、前提满足情况与局限",
        "最终答复、RESULT_JSON、声明清单",
    ),
]

LIGHT_SKELETON = [
    ("任务识别", "确认是理论解释/公式推导，不需要真实数据计算", "结构化识别结果"),
    ("组织回答", "概念界定→机制说明→与相近概念的区别（或推导步骤与依据）", "最终答复"),
]


def _select_methods(profile: TaskProfile) -> list[MethodPlan]:
    plans: list[MethodPlan] = []
    keys = list(profile.methods)
    # 没有命中方法但确实要做统计：退到描述统计
    if not keys and profile.substantive:
        keys = ["descriptive"]
    for key in keys:
        spec = loader.method(key)
        if spec is None:
            continue
        plans.append(
            MethodPlan(
                key=key,
                label=str(spec.get("label") or key),
                chapter=str(spec.get("chapter") or ""),
                family=str(spec.get("family") or ""),
                preconditions=list(spec.get("preconditions") or []),
                params=list(spec.get("params") or []),
                steps=list(spec.get("steps") or []),
                libraries=list(spec.get("libraries") or []),
                diagnostics=list(spec.get("diagnostics") or []),
                common_errors=list(spec.get("common_errors") or []),
                degradation=list(spec.get("degradation") or []),
            )
        )
    return plans


def _prereq(plan: MethodPlan, profile: TaskProfile) -> None:
    """前提核对：只做能从题目与文件清单客观判断的部分，其余标 unverified（不假装满足）。"""
    key = plan.key
    if key == "panel" and profile.data_structure != "panel":
        plan.prereq_status = "unmet"
        plan.prereq_note = "题目/数据未被识别为面板结构（缺个体与时间两个维度），需按实际列确认"
    elif key == "event" and not profile.has_event:
        plan.prereq_status = "unverified"
        plan.prereq_note = "未识别到事件日与事件窗，采用默认 (−5,10) 并声明"
    elif key == "iv" and not profile.endogeneity:
        plan.prereq_status = "unverified"
        plan.prereq_note = "题目未明确内生性来源，使用 IV 前必须说明识别策略"
    elif key == "limited" and profile.dependent_type in {"unknown", "continuous"}:
        plan.prereq_status = "unverified"
        plan.prereq_note = "因变量类型未由题目明确，需按数据实际分布判断并说明（不得默认 LPM）"
    elif key == "timeseries" and profile.data_structure not in {"timeseries", "panel", "unknown"}:
        plan.prereq_status = "unverified"
        plan.prereq_note = "数据结构未被识别为时间序列，建模前先确认时间列与频率"
    elif key == "pca":
        plan.prereq_status = "unverified"
        plan.prereq_note = "需先标准化并跑 KMO/Bartlett（KMO<0.5 不得强行降维）"
    else:
        plan.prereq_status = "met" if profile.has_data_files else "unverified"
        plan.prereq_note = "" if profile.has_data_files else "没有数据文件，前提无法核对"


def _params_for(profile: TaskProfile, methods: list[MethodPlan]) -> list[dict]:
    keys = {m.key for m in methods}
    wanted: list[str] = []
    if profile.substantive:
        wanted += ["significance", "missing", "duplicates", "encoding", "winsorize", "seed"]
    if "panel" in keys or "policy" in keys:
        wanted.append("panel_cluster")
    if "event" in keys:
        wanted += ["event_window", "event_model"]
    if "timeseries" in keys:
        wanted += ["adf", "order_selection"]
    if "volatility" in keys:
        wanted += ["garch_order", "arch_lm"]
    if "policy" in keys:
        wanted.append("event_window") if "event_window" not in wanted else None
    defaults = loader.defaults_map()
    out: list[dict] = []
    for key in wanted:
        item = defaults.get(key)
        if item:
            out.append(dict(item))
    return out


def _outputs(profile: TaskProfile) -> tuple[list[str], list[str]]:
    table = loader.outputs()
    must: list[str] = []
    optional: list[str] = []
    for code in profile.task_types:
        item = table.get(code)
        if not item:
            continue
        for text in item.get("must") or []:
            if text not in must:
                must.append(str(text))
        for text in item.get("optional") or []:
            if text not in optional and text not in must:
                optional.append(str(text))
    return must, optional


def _readiness(profile: TaskProfile, methods: list[MethodPlan], has_data: bool) -> list[str]:
    out: list[str] = []
    if profile.substantive and not has_data:
        out.append("没有数据文件：无法执行真实计算")
    for m in methods:
        if m.prereq_status == "unmet":
            out.append(f"{m.label}：前提未满足——{m.prereq_note}")
        elif m.prereq_status == "unverified" and m.prereq_note:
            out.append(f"{m.label}：前提待核对——{m.prereq_note}")
    if profile.advisories:
        for item in profile.advisories:
            out.append(str(item.get("label")))
    return out


def build(profile: TaskProfile) -> Plan:
    """根据识别结果生成执行计划（纯函数，不读库、不调用模型）。"""
    plan = Plan(path="light" if profile.light_path else "full")
    plan.blocking = list(profile.blocking)

    if plan.path == "light":
        plan.subtasks = [{"name": n, "action": a, "intermediate": i} for n, a, i in LIGHT_SKELETON]
        plan.required_outputs, plan.optional_outputs = _outputs(profile)
        return plan

    plan.subtasks = [{"name": n, "action": a, "intermediate": i} for n, a, i in FULL_SKELETON]
    plan.methods = _select_methods(profile)
    for m in plan.methods:
        _prereq(m, profile)
    plan.params = _params_for(profile, plan.methods)
    plan.required_outputs, plan.optional_outputs = _outputs(profile)
    plan.readiness = _readiness(profile, plan.methods, profile.has_data_files)
    return plan
