"""规则 V2.0 · 统一引擎（八环节的装配点）。

调用方只依赖三个方法：
- `assess(...)`：任务识别 → 规划 → 数据质量 → 方法/参数 → 输出要素，得到一份 `Assessment`；
- `Assessment.code_block()/decision_block()/fix_block()`：把规则渲染进三个模型调用；
- `Assessment.check_attempt()` / `output_checks()` / `declarations()` / `terminate()`：
  执行后的机器核对、输出要素核对、声明清单、终止说明。

引擎本身不写数据库、不调用模型、不执行代码，因此可以被单测完整覆盖。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.services.rules_v2 import checker, classify, dataquality, loader, output, planner, prompt_blocks
from app.utils.time import now_iso


@dataclass
class Assessment:
    profile: classify.TaskProfile
    plan: planner.Plan
    data_quality: dataquality.DataQualityReport
    rule_version: str = ""
    engine_version: str = ""
    rule_digest: str = ""
    max_retries: int = 3
    created_at: str = ""
    notes: list[str] = field(default_factory=list)

    # ---------------- 提示词 ----------------
    def code_block(self) -> str:
        return prompt_blocks.code_block(self)

    def decision_block(self, rule_checks: list[dict] | None = None) -> str:
        return prompt_blocks.decision_block(self, rule_checks)

    def fix_block(self, *, error_code: str = "", violations: list[dict] | None = None) -> str:
        return prompt_blocks.fix_block(self, error_code=error_code, violations=violations)

    # ---------------- 核对 ----------------
    @property
    def method_keys(self) -> list[str]:
        return [m.key for m in self.plan.methods]

    def data_names(self) -> list[str]:
        return [f.staged_name or f.name for f in self.data_quality.files]

    def check_attempt(self, code: str, stdout: str, *, extra_methods: list[str] | None = None) -> dict:
        """对一次执行做代码层 + 结果层核对，返回 {checks, summary, payload}。"""
        payload = checker.parse_result_json(stdout)
        methods = list(dict.fromkeys(self.method_keys + list(extra_methods or [])))
        checks = checker.check_all(
            code,
            payload,
            stdout=stdout,
            method_keys=methods,
            data_names=self.data_names(),
        )
        return {"checks": checks, "summary": checker.summarize(checks), "payload": payload}

    def output_checks(self, attempt: dict) -> list[dict]:
        stdout = str(attempt.get("stdout") or "")
        payload = checker.parse_result_json(stdout)
        conclusion = ""
        if isinstance(payload, dict):
            for key in ("conclusion", "answer", "summary", "analysis", "result_text"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    conclusion = value.strip()
                    break
        if not conclusion:
            conclusion = str(attempt.get("answer") or "")
        return output.check_outputs(
            required=self.plan.required_outputs,
            payload=payload,
            conclusion=conclusion,
            stdout=stdout,
            code=str(attempt.get("code") or ""),
        )

    def declarations(self, checks: list[dict] | None = None) -> list[str]:
        return output.build_declarations(self, self.data_quality, checks)

    def terminate(self, reason_code: str, evidence: str = "", completed_steps: list[str] | None = None,
                  suggestions: str = "") -> dict:
        return output.terminate(
            reason_code=reason_code,
            evidence=evidence,
            completed_steps=completed_steps,
            suggestions=suggestions,
        )

    def classify_error(self, stderr: str = "", error_text: str = "", status: str = "") -> str:
        return prompt_blocks.classify_error(stderr=stderr, error_text=error_text, status=status)

    # ---------------- 记录 ----------------
    def to_dict(self, *, include_details: bool = True) -> dict:
        out = {
            "rule_version": self.rule_version,
            "engine_version": self.engine_version,
            "rule_digest": self.rule_digest,
            "max_retries": self.max_retries,
            "created_at": self.created_at,
            "profile": self.profile.to_dict(),
            "plan": self.plan.to_dict(),
            "data_quality": self.data_quality.to_dict() if include_details else self.data_quality.summary(),
            "notes": list(self.notes),
        }
        return out

    def summary_line(self) -> str:
        """给步骤消息用的一句话（load_rules 步骤直接展示）。"""
        parts = [
            f"V2.0 规则 {self.rule_version}（{self.rule_digest[:8]}）",
            f"识别：{self.profile.labels}",
            f"路径：{'轻量' if self.plan.path == 'light' else '完整规划'}（{len(self.plan.subtasks)} 步）",
        ]
        if self.plan.methods:
            parts.append("方法：" + "、".join(m.label for m in self.plan.methods))
        if self.plan.params:
            parts.append(f"默认参数 {len(self.plan.params)} 项")
        if self.data_quality.files:
            parts.append("数据质量：" + self.data_quality.summary())
        if self.plan.blocking:
            parts.append("阻塞：" + "；".join(str(b.get("label")) for b in self.plan.blocking))
        return "｜".join(parts)


def assess(
    *,
    question_text: str = "",
    question_doc: str = "",
    data_entries: list[dict] | None = None,
    has_data_files: bool = False,
    max_retries: int = 3,
) -> Assessment:
    """任务开始时的规则评估（对应八环节的第 1—4 环节）。"""
    profile = classify.classify(question_text, question_doc, has_data_files=has_data_files)
    plan = planner.build(profile)
    dq = dataquality.inspect(data_entries or [])
    # 质量检查里 stop 级问题同样属于“阻塞”，写进计划让执行前就能看见
    for issue in dq.stops:
        plan.blocking.append(
            {"key": f"data_{issue.kind}", "label": f"{issue.file}：{issue.detail}", "ask": "请修复或更换数据文件"}
        )
    if dq.stops:
        plan.readiness.append("数据质量检查存在 stop 级问题：需停止并报告，不得继续用该文件计算")
    return Assessment(
        profile=profile,
        plan=plan,
        data_quality=dq,
        rule_version=loader.version(),
        engine_version=loader.engine_version(),
        rule_digest=loader.digest(),
        max_retries=int(max_retries),
        created_at=now_iso(),
    )
