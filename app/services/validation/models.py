"""A12 独立结果校验：结构化结果定义。

为什么不复用 app/schemas.py：
那个文件是**对外 API** 的 Pydantic 模型（前端契约）。A12 的报告只落库、只给后续 A13/A14 读，
不进请求/响应体，放在这里可以自由演进而不动接口契约。

字段命名尽量照需求书建议：validation_status / checks[] / counts / issues / warnings。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 校验状态（与需求书一致，不加别的取值）
STATUS_PASSED = "passed"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"
STATUS_UNVERIFIABLE = "unverifiable"
STATUS_VALUES = (STATUS_PASSED, STATUS_PARTIAL, STATUS_FAILED, STATUS_UNVERIFIABLE)

# 检查类别
CAT_REQUIREMENT = "requirement"
CAT_VARIABLE = "variable"
CAT_METRIC = "metric"
CAT_CALCULATION = "calculation"
CAT_DATA = "data"
CATEGORIES = (CAT_REQUIREMENT, CAT_VARIABLE, CAT_METRIC, CAT_CALCULATION, CAT_DATA)


@dataclass
class Check:
    """一条检查项：预期什么、实际是什么、证据在哪、为什么是这个状态。"""

    category: str
    name: str
    status: str
    expected: str = ""
    actual: str = ""
    evidence: str = ""
    message: str = ""
    # fatal=True 表示这是“题目明确要求”的关键项：一旦 failed，或出现
    # partial / unverifiable 而无法确认，整体校验就不能判通过。
    # fatal=False 表示提示性/尽力而为的检查（例如“代码是否输出 sample_size”
    # 这类题面没有要求的附加信息），只写入 warnings，不改变整体结论。
    fatal: bool = True

    def as_dict(self) -> dict:
        return {
            "category": self.category,
            "name": self.name,
            "status": self.status,
            "expected": self.expected,
            "actual": self.actual,
            "evidence": self.evidence,
            "message": self.message,
            "fatal": bool(self.fatal),
        }


@dataclass
class ValidationReport:
    """一个模型一次最终执行结果的独立校验报告。"""

    model_id: str = ""
    model_name: str = ""
    attempt_index: int = 0
    validation_status: str = STATUS_UNVERIFIABLE
    summary: str = ""
    checks: list[Check] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # 追溯信息：用哪次执行、哪份模型判断、几次重试、校验器版本与时间
    version: str = ""
    checked_at: str = ""
    duration_ms: int = 0
    exec_status: str = ""
    exit_code: int | None = None
    correction_status: str = ""
    retry_count: int = 0
    max_retries: int = 0
    decision: str = ""
    decision_ok: bool = False
    data_files: list[str] = field(default_factory=list)
    question_sources: str = ""
    overall_score: None = None  # 本次不做百分制评分，固定 null

    @property
    def counts(self) -> dict:
        out = {
            "passed_count": 0,
            "failed_count": 0,
            "partial_count": 0,
            "unverifiable_count": 0,
        }
        key = {
            STATUS_PASSED: "passed_count",
            STATUS_FAILED: "failed_count",
            STATUS_PARTIAL: "partial_count",
            STATUS_UNVERIFIABLE: "unverifiable_count",
        }
        for c in self.checks:
            if c.status in key:
                out[key[c.status]] += 1
        return out

    def as_dict(self) -> dict:
        counts = self.counts
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "attempt_index": self.attempt_index,
            "validation_status": self.validation_status,
            "summary": self.summary,
            "overall_score": None,
            "checks": [c.as_dict() for c in self.checks],
            **counts,
            "issues": list(self.issues),
            "warnings": list(self.warnings),
            "version": self.version,
            "checked_at": self.checked_at,
            "duration_ms": self.duration_ms,
            "exec_status": self.exec_status,
            "exit_code": self.exit_code,
            "correction_status": self.correction_status,
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
            "decision": self.decision,
            "decision_ok": bool(self.decision_ok),
            "data_files": list(self.data_files),
            "question_sources": self.question_sources,
        }

    # ---------------- 判定 ----------------
    def add(self, check: Check) -> None:
        self.checks.append(check)
        if check.status == STATUS_FAILED and check.fatal:
            self.issues.append(f"{check.name}：{check.message or check.actual or '未通过'}")
        elif check.status in {STATUS_PARTIAL, STATUS_UNVERIFIABLE}:
            self.warnings.append(f"{check.name}：{check.message or check.actual or check.status}")

    def finalize(self, *, blocked_reason: str = "", no_requirements: bool = False) -> str:
        """按规则汇总总体状态（见 docs/A11 与 A12 说明中的判定表）。

        规则（顺序即优先级）：
        1. 没有题目 / 没有可校验的执行结果 / 基础设施错误 → unverifiable
        2. 最终执行没有成功（exit_code 非 0、超时、未执行）→ failed
        3. 关键项 failed（指标缺失、变量不存在、独立计算不一致、数据对不上）→ failed
        4. 关键项 partial / unverifiable（题目明确要求但无法确认）→ partial
        5. 其余 → passed；提示性项（fatal=False）只进 warnings，不改变结论

        第 5 条是 2026-12 修复的核心：A12 过去把“题面没有要求、只是校验器
        尽力补充的检查”也当成阻塞项，导致 100 题里 49 题只因缺 sample_size、
        缺 per-step 依据等被压成 partial。这不是结果错误，不能据此否定答案。
        """
        if blocked_reason:
            self.validation_status = STATUS_UNVERIFIABLE
            self.issues.append(blocked_reason)
            return self.validation_status

        if self.exec_status and self.exec_status != "success":
            self.validation_status = STATUS_FAILED
            return self.validation_status

        fatal_failed = [c for c in self.checks if c.status == STATUS_FAILED and c.fatal]
        if fatal_failed:
            self.validation_status = STATUS_FAILED
            return self.validation_status

        # 只有“题目明确要求的关键项”非通过才阻塞；fatal=False 是提示项。
        soft = [
            c for c in self.checks
            if c.status in {STATUS_PARTIAL, STATUS_UNVERIFIABLE} and c.fatal
        ]
        if soft:
            self.validation_status = STATUS_PARTIAL
            return self.validation_status

        if no_requirements:
            # 题目没有点名具体指标/方法时，A12 只做了执行与数据一致性核对；
            # 这种“没有可量化的题目要求”不是失败，记 warning 即可。
            self.warnings.append("题目没有点名具体统计指标，A12 仅核对了执行状态、数据与代码一致性")

        if not self.checks:
            self.validation_status = STATUS_UNVERIFIABLE
            self.issues.append("没有任何可执行的检查项，无法给出通过结论")
            return self.validation_status

        self.validation_status = STATUS_PASSED
        return self.validation_status
