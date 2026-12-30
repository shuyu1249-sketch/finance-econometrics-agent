"""把 V2.0 规则渲染成**提示词块**（规则进入模型调用链路的唯一出口）。

三个块对应三个环节，各自只带该环节需要的信息，避免 token 浪费与相互干扰：
- `code_block`：任务识别 + 执行计划 + 方法参数 + 数据质量 + 必需要素 + 红线 → 代码生成；
- `decision_block`：任务类型 + 必需要素 + 机器核对结果 + 完成判定纪律 → A10 完成度判断；
- `fix_block`：错误分类（表8-1）+ 禁止相同策略重试 + 未通过项 → A11 修正。

所有渲染都是确定性的：同样的规则配置 + 同样的识别结果 → 同样的文本，便于在
A14 记录里按哈希追溯。
"""

from __future__ import annotations

import re
from typing import Any

from app.services.rules_v2 import loader

CODE_BLOCK_MAX = 5200
DECISION_BLOCK_MAX = 2600
FIX_BLOCK_MAX = 2400

_STRUCTURE_LABELS = {
    "panel": "面板数据",
    "timeseries": "时间序列",
    "cross_section": "横截面",
    "pooled": "混合数据",
    "unknown": "未确定",
}
_DEP_LABELS = {
    "binary": "二值",
    "censored": "删失/截断",
    "multi": "多分类",
    "count": "计数",
    "ordered": "有序",
    "continuous": "连续",
    "unknown": "未确定",
}


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "…（已截断）"


def _profile_line(profile) -> str:
    cond = (
        f"数据结构：{_STRUCTURE_LABELS.get(profile.data_structure, profile.data_structure)}；"
        f"因变量类型：{_DEP_LABELS.get(profile.dependent_type, profile.dependent_type)}；"
        f"事件/政策：{'是' if profile.has_event else '否'}；"
        f"内生性疑点：{'有' if profile.endogeneity else '无'}"
    )
    return cond


def code_block(assessment: Any) -> str:
    """代码生成阶段的规则块（第七章要求的“任务映射 + 参数显式来源”）。"""
    profile = assessment.profile
    plan = assessment.plan
    lines: list[str] = []
    lines.append("以下『规则执行口径』是后端按《任务执行规则 V2.0》对本题做的确定性识别与规划，必须遵守：")
    lines.append(
        f"1) 任务识别（第三章）：{profile.labels}"
        + (f"；命中依据：{'、'.join(profile.evidence.values())}" if profile.evidence else "")
    )
    lines.append(f"   {_profile_line(profile)}；识别路径：{'轻量（仅理论/推导）' if profile.light_path else '完整规划'}")
    if profile.advisories:
        lines.append("   需在代码注释与结论中说明：" + "；".join(str(a.get("label")) for a in profile.advisories))

    lines.append("2) 执行计划（第四章）：")
    for i, step in enumerate(plan.subtasks, start=1):
        lines.append(f"   {i}. {step['name']}——{step['action']}；中间结果：{step['intermediate']}")

    if plan.methods:
        lines.append("3) 方法与参数（第六章，参数必须显式写进代码，不能只写在注释里）：")
        for m in plan.methods:
            lines.append(
                f"   - {m.label}（{m.chapter}）：前提={'已满足' if m.prereq_status == 'met' else ('未满足' if m.prereq_status == 'unmet' else '待核对')}"
                + (f"（{m.prereq_note}）" if m.prereq_note else "")
            )
            if m.params:
                lines.append("     参数：" + "；".join(m.params))
            if m.diagnostics:
                lines.append("     必须输出的诊断：" + "、".join(m.diagnostics))
            if m.common_errors:
                lines.append("     常见错误（不得犯）：" + "；".join(m.common_errors[:3]))
            if m.libraries:
                lines.append("     库：" + "、".join(m.libraries))
        if plan.params:
            lines.append("   默认参数（表3-3，采用后必须在 RESULT_JSON 的 notes/missing 或结论中声明）：")
            for item in plan.params:
                lines.append(f"   - {item.get('value')}：{item.get('rule')}")
    else:
        lines.append("3) 方法与参数：本题为理论/推导类，不需要估计模型；仍必须用代码做可复现的数值验证（若有数据）。")

    dq = getattr(assessment, "data_quality", None)
    if dq is not None and getattr(dq, "files", None):
        lines.append("4) 数据质量检查（第五章，后端已真实读取文件）：")
        lines.append("   " + dq.summary())
        for f in dq.files:
            if not f.ok:
                lines.append(f"   - {f.name}：读取失败（{f.error}）——不得假设该文件内容")
                continue
            for issue in f.issues[:6]:
                lines.append(f"   - [{issue.level}] {f.name}：{issue.detail}")
            if f.winsor_plan:
                cols = "、".join(x["column"] for x in f.winsor_plan[:5])
                lines.append(f"   - 缩尾计划（如需缩尾）：{cols} 按上下 1%，并报告影响观测数")
        lines.append("   处理分级：auto=自动处理并留痕；explain=处理后必须声明；stop=停止并报告，禁止静默丢行。")

    if plan.required_outputs:
        lines.append("5) 本题必须输出的要素（表9-1，缺项即不完整）：" + "；".join(plan.required_outputs))

    lines.append(
        "6) 红线（第七章 7.1 / 第十章）：只输出真实计算结果；禁止硬编码数值、禁止用示例数据代替真实数据；"
        "禁止删除题目要求的分析步骤；不得把“代码跑通”当作任务完成；"
        "RESULT_JSON 的每个数值必须来自变量（真实计算），并在 conclusion 里写出与数值一致的中文结论。"
    )
    return _clip("\n".join(lines), CODE_BLOCK_MAX)


def decision_block(assessment: Any, rule_checks: list[dict] | None = None) -> str:
    """A10 判断阶段的规则块：只给“该交付什么”和“确定性核对结果”。"""
    profile = assessment.profile
    plan = assessment.plan
    lines = [
        f"本题任务类型：{profile.labels}；" + _profile_line(profile),
        "按表9-1，本题必须交付：" + ("；".join(plan.required_outputs) or "（无强制要素）"),
        "完成判定采用四级标准：L1 生成成功、L2 执行成功、L3 结果正确、L4 解释合理；"
        "只有 L3 与 L4 都成立才算完成，exit_code=0 仅是 L2。",
    ]
    if rule_checks:
        lines.append("系统已完成的确定性机器核对（7.5 / 8.3，不需要你重新计算）：")
        for c in rule_checks[:10]:
            lines.append(
                f"- [{c.get('status')}] {c.get('name')}：期望 {c.get('expected')}；实际 {c.get('actual')}"
                + (f"（{c.get('message')}）" if c.get("message") else "")
            )
        hard = [c for c in rule_checks if c.get("status") == "failed" and c.get("severity") == "hard"]
        if hard:
            lines.append(
                "上述 hard failed 是确定性结论：必须判 needs_revision，并把对应项写入 missing_requirements；"
                "如果失败源于数据本身不支持（例如方差为零、样本不足），也要在 reason 中说明。"
            )
    else:
        lines.append("本次没有机器核对结果（可能没有 RESULT_JSON），需按日志判断是否真的产出了题目要求的要素。")
    lines.append("判断纪律补充：不得因为机器核对通过就忽略题目其他小问；也不得凭空要求题目没提的指标。")
    return _clip("\n".join(lines), DECISION_BLOCK_MAX)


def fix_block(
    assessment: Any,
    *,
    error_code: str = "",
    violations: list[dict] | None = None,
) -> str:
    """A11 修正阶段的规则块：错误分类 + 策略变更约束 + 未通过项。"""
    lines: list[str] = []
    spec = loader.error(error_code) if error_code else None
    if spec:
        lines.append(
            f"本次错误分类（表8-1）：{spec.get('label')}；可自主修改：{spec.get('auto_fix')}；"
            f"重跑策略：{spec.get('strategy')}；停止条件：{spec.get('stop')}"
        )
    else:
        lines.append("本次未定位到明确错误类别：先定位原因再改，不得整段重写。")
    lines.append(
        "规则要求（第八章）：同一环节最多重试 3 次；每次重试必须改变具体策略，"
        "禁止提交与上次完全相同的代码；不得删除题目要求的核心步骤；不得改动显著性水平与研究假设。"
    )
    if violations:
        lines.append("机器核对（7.5/8.3）未通过项，修复时必须逐条解决：")
        for c in violations[:8]:
            lines.append(f"- {c.get('name')}：期望 {c.get('expected')}；实际 {c.get('actual')}")
    if assessment is not None:
        plan = assessment.plan
        if plan.params:
            values = "；".join(str(p.get("value")) for p in plan.params[:6])
            lines.append(f"参数口径不得随意更改（表3-3）：{values}")
        if plan.required_outputs:
            lines.append("修复后仍必须交付：" + "；".join(plan.required_outputs))
    return _clip("\n".join(lines), FIX_BLOCK_MAX)


def classify_error(stderr: str = "", error_text: str = "", status: str = "") -> str:
    """把真实执行错误映射到表8-1 的错误类别（用于修复提示词与记录）。"""
    text = f"{error_text}\n{stderr}"
    rules = (
        ("syntax", r"SyntaxError|IndentationError|TabError"),
        ("read", r"FileNotFoundError|UnicodeDecodeError|ParserError|No such file|PermissionError|EmptyDataError"),
        ("name", r"KeyError|NameError|AttributeError|UnboundLocalError"),
        ("estimate", r"LinAlgError|Singular|singular matrix|Convergence|convergence|PerfectSeparation|not converge"),
        ("nan", r"\bnan\b|\binf\b|divide by zero|math domain error|overflow"),
        ("type", r"TypeError|ValueError|InvalidType|could not convert|datetime"),
        ("missing", r"NaN|missing|dropna|样本量"),
    )
    for code, pat in rules:
        if re.search(pat, text, flags=re.IGNORECASE):
            return code
    if status in {"timeout"}:
        return "param"
    return ""
