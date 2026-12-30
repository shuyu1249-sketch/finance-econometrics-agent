"""A14 运行记录写入层。

职责：把一次实验里**已经真实发生**的事情逐步落库，让它可查询、可追溯、可核对。

写入时机（runner 里逐点调用，不是任务结束后一次性写）：
1. 实验开始            → 环境快照 + 提示词模板版本仓库 + 规则快照；
2. 模型生成/修复出代码 → record_attempts 一行（按 exp+model+attempt_no 唯一，不覆盖历史）；
3. 每次执行结束        → 同一行补 stdout / stderr / exit_code / 耗时 / 状态；
4. A10 每次决策        → record_decisions 一行；
5. A11 每次修复        → record_repairs 一行（修复前哈希 → 修复后完整代码）；
6. A12 每次校验        → validation_records 追加一个版本号（不覆盖旧报告）；
7. 实验结束            → experiment_outputs（按版本追加）+ experiments.record_state 收尾。

硬约束：
* 这里**只做记录**，任何异常都必须被吞掉并写日志，绝不打断真正的任务执行；
* 每条记录独立提交，前一条写成功不会因为后一条失败而回滚；
* 不写任何密钥：API Key、Authorization、token 一律不进库；URL 只留 scheme/host/port/path。
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import logging
import platform as py_platform
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy import func, select

from app import models
from app.config import settings
from app.database import session_scope
from app.utils import redact
from app.utils.time import now_iso

logger = logging.getLogger("a14.record")

# 需要记录版本的核心依赖（不在环境里就明确写“未安装”，不编造）
TRACKED_PACKAGES = (
    "pandas",
    "numpy",
    "scipy",
    "statsmodels",
    "linearmodels",
    "arch",
    "matplotlib",
)

# stdout/stderr 单条记录入库上限（执行器本身已按 EXECUTOR_MAX_OUTPUT_KB 截断，
# 这里再兜一层，避免异常超长日志把库撑爆；被截断时会在记录里明确标记）
MAX_LOG_CHARS = 400_000


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", "replace")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data or b"").hexdigest()


def file_sha256(path: Path | str) -> tuple[str, str]:
    """返回 (sha256, 错误信息)。文件不存在/不可读时哈希为空串并给出原因。"""
    p = Path(path)
    try:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest(), ""
    except OSError as exc:
        return "", f"{type(exc).__name__}: {exc}"


def sanitize_url(url: str) -> str:
    """只保留 scheme://host[:port]/path，丢掉 userinfo / query / fragment。"""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        return ""
    if not parts.scheme or not parts.hostname:
        return ""
    host = parts.hostname
    return f"{parts.scheme}://{host}{f':{port}' if port else ''}{parts.path or ''}"


def sanitize_text(text: str, limit: int = MAX_LOG_CHARS) -> tuple[str, bool]:
    """**先脱敏再截断**，返回 (文本, 是否被截断)。

    顺序很关键：密钥 / 账号标识一旦被截断成两半，脱敏正则就认不出来，
    等于把半个密钥写进了数据库。所以先对原文脱敏，再做头尾保留式截断。
    """
    raw = redact.redact_secrets(text or "")
    if len(raw) <= limit:
        return raw, False
    keep = limit // 2
    head = raw[:keep]
    tail = raw[-keep:]
    return f"{head}\n\n…（A14 记录：中间省略 {len(raw) - 2 * keep} 字符，原文共 {len(raw)} 字符）…\n\n{tail}", True


def _safe(name: str, func, *args, **kwargs):
    """所有记录调用的统一保护：失败只记日志，不影响任务。"""
    try:
        return func(*args, **kwargs)
    except Exception:  # noqa: BLE001 —— 记录失败不能拖垮任务，但必须留痕
        logger.exception("A14 记录失败：%s（不影响任务执行）", name)
        return None


def _merged(row, data: dict, *, keep_when_empty: tuple[str, ...] = ()) -> None:
    """把 data 合并到 ORM 行：keep_when_empty 里的字段遇到空值不覆盖已有内容。"""
    for key, value in data.items():
        if value is None:
            continue
        if key in keep_when_empty and (value == "" or value == [] or value == {}):
            if getattr(row, key, None):
                continue
        setattr(row, key, value)


# --------------------------------------------------------------------------
# 1. 实验开始：环境 / 提示词 / 规则
# --------------------------------------------------------------------------
def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = md.version(name)
        except Exception:  # noqa: BLE001
            out[name] = "未安装"
    return out


def _safe_settings() -> dict:
    """只挑可公开的运行参数，绝不包含密钥。"""
    keys = (
        "executor_mode",
        "executor_timeout_seconds",
        "executor_max_output_kb",
        "validation_enabled",
        "validation_max_rows",
        "validation_max_file_mb",
        "decision_enabled",
        "llm_timeout_seconds",
        "data_dir",
    )
    out: dict[str, Any] = {}
    for key in keys:
        out[key] = getattr(settings, key, None)
    # 数据目录只保留最后一级，避免泄露服务器绝对路径
    data_dir = str(out.get("data_dir") or "")
    out["data_dir"] = Path(data_dir).name if data_dir else ""
    return out


def _prompt_templates() -> list[tuple[str, str, str]]:
    from app.services.llm import prompts

    return [
        ("generate_code", prompts.PROMPT_VERSION, prompts.SYSTEM_PROMPT),
        ("decide", prompts.DECISION_PROMPT_VERSION, prompts.DECISION_SYSTEM_PROMPT),
        ("fix_code", prompts.FIX_PROMPT_VERSION, prompts.FIX_SYSTEM_PROMPT),
    ]


def register_prompt_templates(db) -> list[dict]:
    """把当前三套系统提示词写进版本仓库（同样内容只写一次）。"""
    rows: list[dict] = []
    for prompt_type, version, text in _prompt_templates():
        digest = sha256_text(text)
        exists = db.scalar(
            select(models.PromptTemplate).where(
                models.PromptTemplate.prompt_type == prompt_type,
                models.PromptTemplate.version == version,
                models.PromptTemplate.sha256 == digest,
            )
        )
        if exists is None:
            db.add(
                models.PromptTemplate(
                    prompt_type=prompt_type,
                    version=version,
                    sha256=digest,
                    chars=len(text),
                    text=text,
                    created_at=now_iso(),
                )
            )
        rows.append({"prompt_type": prompt_type, "version": version, "sha256": digest, "chars": len(text)})
    db.commit()
    return rows


def _record_env_inner(experiment_id: str) -> None:
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == experiment_id))
        if exp is None:
            return
        if not (exp.title or "").strip():
            first = (exp.question_text or "").strip().splitlines()
            exp.title = (first[0][:80] if first else "") or "未命名实验"
        prompts = register_prompt_templates(db)
        row = db.scalar(select(models.RecordEnv).where(models.RecordEnv.experiment_id == experiment_id))
        if row is None:
            db.add(
                models.RecordEnv(
                    experiment_id=experiment_id,
                    python_version=sys.version.split()[0],
                    platform=f"{py_platform.system()} {py_platform.release()} / {py_platform.machine()}",
                    executor_mode=str(getattr(settings, "executor_mode", "") or ""),
                    packages_json=package_versions(),
                    settings_json={**_safe_settings(), "prompt_versions": {p["prompt_type"]: p["version"] for p in prompts}},
                    created_at=now_iso(),
                )
            )
        if exp.record_state != "interrupted":
            exp.record_state = "live"
        db.commit()


def record_experiment_start(experiment_id: str) -> None:
    """实验开始时的第一条记录：标题、环境、提示词模板仓库。"""
    _safe("record_experiment_start", _record_env_inner, experiment_id)


def _record_clarification_inner(experiment_id: str, state: dict) -> None:
    """把当前追问状态写回实验（A14 只读派生 agent_core，这里负责落库）。"""
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == experiment_id))
        if exp is None:
            return
        exp.clarify_json = dict(state or {})
        db.commit()


def record_clarification(experiment_id: str, state: dict) -> None:
    """记录追问/默认值/等待状态；失败不影响主流程。"""
    _safe("record_clarification", _record_clarification_inner, experiment_id, state)


def _record_rules_inner(experiment_id: str, rules: list[dict]) -> int:
    count = 0
    with session_scope() as db:
        for rule in rules or []:
            key = str(rule.get("key") or "")
            if not key:
                continue
            version = str(rule.get("version") or "")
            text = str(rule.get("text") or "")
            exists = db.scalar(
                select(models.RuleSnapshot).where(
                    models.RuleSnapshot.experiment_id == experiment_id,
                    models.RuleSnapshot.rule_key == key,
                    models.RuleSnapshot.version == version,
                )
            )
            if exists is not None:
                continue
            db.add(
                models.RuleSnapshot(
                    experiment_id=experiment_id,
                    rule_key=key,
                    name=str(rule.get("name") or ""),
                    version=version,
                    text=text,
                    text_sha256=sha256_text(text),
                    rule_updated_at=str(rule.get("updated_at") or rule.get("updated") or ""),
                    created_at=now_iso(),
                )
            )
            count += 1
        db.commit()
    return count


def record_rules(experiment_id: str, rules: list[dict]) -> None:
    """本次实验实际加载的规则文本 + 哈希（以后规则改版也不影响旧记录）。"""
    _safe("record_rules", _record_rules_inner, experiment_id, rules)


# --------------------------------------------------------------------------
# 2. 执行记录
# --------------------------------------------------------------------------
def attempt_id_of(experiment_id: str, model_id: str, attempt_no: int) -> str:
    return f"{experiment_id}-{model_id}-a{int(attempt_no)}".replace(" ", "_")[:80]


def _attempt_payload(exp_id: str, model_id: str, model_name: str, attempt: dict) -> dict:
    code = str(attempt.get("code") or "")
    stdout, cut_out = sanitize_text(str(attempt.get("stdout") or ""))
    stderr, cut_err = sanitize_text(str(attempt.get("stderr") or ""))
    no = int(attempt.get("index") or 1)
    return {
        "attempt_id": attempt_id_of(exp_id, model_id, no),
        "experiment_id": exp_id,
        "model_id": model_id,
        "model_name": model_name,
        "attempt_no": no,
        "code": code,
        "code_sha256": sha256_text(code),
        "code_lines": len([ln for ln in code.splitlines() if ln.strip()]),
        "status": str(attempt.get("status") or "generated"),
        "exit_code": attempt.get("exit_code"),
        "stdout": stdout,
        "stderr": stderr,
        "stdout_bytes": int(attempt.get("stdout_bytes") or len(stdout.encode("utf-8", "replace"))),
        "stderr_bytes": int(attempt.get("stderr_bytes") or len(stderr.encode("utf-8", "replace"))),
        "output_truncated": bool(attempt.get("output_truncated")) or cut_out or cut_err,
        "error": redact.redact_secrets(str(attempt.get("error") or "")),
        "error_type": str(attempt.get("error_type") or ""),
        "exec_mode": str(attempt.get("exec_mode") or ""),
        "exec_files_json": list(attempt.get("exec_files") or []),
        "generate_duration_ms": attempt.get("generate_duration_ms"),
        "exec_duration_ms": attempt.get("exec_duration_ms"),
        "total_duration_ms": attempt.get("total_duration_ms"),
        "generated_by": str(attempt.get("generated_by") or "model"),
        "fix_json": {
            k: attempt.get(k)
            for k in (
                "generated_at",
                "prompt_version",
                "fix_model",
                "fix_model_name",
                "fix_explanation",
                "fix_changed_points",
                "fix_unresolved_issues",
                "fix_of_attempt",
                "fix_usage",
            )
            if attempt.get(k) not in (None, "", [], {})
        },
    }


def _sync_attempt_inner(exp_id: str, model_id: str, model_name: str, attempt: dict) -> None:
    data = _attempt_payload(exp_id, model_id, model_name, attempt)
    with session_scope() as db:
        row = db.scalar(
            select(models.RecordAttempt).where(
                models.RecordAttempt.experiment_id == exp_id,
                models.RecordAttempt.model_id == model_id,
                models.RecordAttempt.attempt_no == data["attempt_no"],
            )
        )
        text_fields = ("code", "stdout", "stderr", "error", "error_type", "exec_mode", "model_name", "code_sha256")
        if row is None:
            data["origin"] = "live"
            data["created_at"] = now_iso()
            data["updated_at"] = now_iso()
            db.add(models.RecordAttempt(**data))
        else:
            # 已执行过的行不能被“generated”状态的再次同步抹掉
            if data["status"] == "generated" and row.status not in {"generated", ""}:
                data["status"] = row.status
            if data["fix_json"] in ({}, None) and row.fix_json:
                data["fix_json"] = row.fix_json
            _merged(row, data, keep_when_empty=text_fields)
            row.updated_at = now_iso()
        db.commit()


def sync_attempt(experiment_id: str, model_id: str, attempt: dict, *, model_name: str = "") -> None:
    """写入/补齐一条执行记录（首次执行与每次重试各一行，永不覆盖别人的尝试）。"""
    _safe("sync_attempt", _sync_attempt_inner, experiment_id, model_id, model_name, dict(attempt or {}))


# --------------------------------------------------------------------------
# 3. A10 决策记录
# --------------------------------------------------------------------------
def _record_decision_inner(exp_id: str, model_id: str, attempt_no: int, dec) -> None:
    payload = dec.as_dict() if hasattr(dec, "as_dict") else dict(dec or {})
    with session_scope() as db:
        row = db.scalar(
            select(models.RecordDecision).where(
                models.RecordDecision.experiment_id == exp_id,
                models.RecordDecision.model_id == model_id,
                models.RecordDecision.attempt_no == int(attempt_no),
            )
        )
        data = {
            "decision": str(payload.get("decision") or ""),
            "ok": bool(payload.get("ok")),
            "reason": str(payload.get("reason") or "")[:8000],
            "evidence_json": list(payload.get("evidence") or []),
            "missing_json": list(payload.get("missing_requirements") or []),
            "confidence": str(payload.get("confidence") or ""),
            "call_status": str(payload.get("call_status") or ""),
            "parse_status": str(payload.get("parse_status") or ""),
            "error_code": str(payload.get("error_code") or ""),
            "error_message": str(payload.get("error") or payload.get("error_message") or ""),
            "latency_ms": payload.get("latency_ms"),
            "usage_json": dict(payload.get("usage") or {}),
            "prompt_version": str(payload.get("prompt_version") or ""),
            "model_name": str(payload.get("model_name") or ""),
            "api_model": str(payload.get("api_model") or ""),
            "decided_at": str(payload.get("decided_at") or now_iso()),
        }
        if row is None:
            db.add(models.RecordDecision(experiment_id=exp_id, model_id=model_id,
                                         attempt_no=int(attempt_no), origin="live", **data))
        else:
            _merged(row, data)
        db.commit()


def record_decision(experiment_id: str, model_id: str, attempt_no: int, dec) -> None:
    """A10 的一次决策，绑定到具体执行序号（重新判断同一序号时更新该行）。"""
    _safe("record_decision", _record_decision_inner, experiment_id, model_id, int(attempt_no), dec)


# --------------------------------------------------------------------------
# 4. A11 修复记录
# --------------------------------------------------------------------------
def _record_repair_inner(
    exp_id: str,
    model_id: str,
    *,
    repair_no: int,
    base_attempt_no: int,
    before_code: str,
    fix,
    result_attempt_no: int | None = None,
) -> None:
    payload = fix.as_dict() if hasattr(fix, "as_dict") else dict(fix or {})
    after_code = str(getattr(fix, "code", "") or payload.get("code") or "")
    with session_scope() as db:
        row = db.scalar(
            select(models.RecordRepair).where(
                models.RecordRepair.experiment_id == exp_id,
                models.RecordRepair.model_id == model_id,
                models.RecordRepair.repair_no == int(repair_no),
            )
        )
        # A11 的返回体通常不带错误原文，此时从「被修复的那次执行记录」取真实错误，
        # 保证修复记录自己就能说明"为什么修"，不必回表猜。
        error_message = str(payload.get("error") or payload.get("error_message") or "")
        if not error_message:
            base = db.scalar(
                select(models.RecordAttempt).where(
                    models.RecordAttempt.experiment_id == exp_id,
                    models.RecordAttempt.model_id == model_id,
                    models.RecordAttempt.attempt_no == int(base_attempt_no),
                )
            )
            if base is not None:
                # 摘要 + 真实 stderr 末尾，二者合一才是 A11 当时看到的错误
                parts = [str(base.error or "").strip()]
                tail = str(base.stderr or "").strip()
                if tail:
                    parts.append(tail[-4000:])
                error_message = "\n".join(p for p in parts if p)
        data = {
            "base_attempt_no": int(base_attempt_no),
            "result_attempt_no": result_attempt_no,
            "status": str(payload.get("status") or ""),
            "ok": bool(payload.get("ok")),
            "error_code": str(payload.get("error_code") or ""),
            "error_message": error_message[:8000],
            "explanation": str(payload.get("explanation") or "")[:8000],
            "changed_json": list(payload.get("changed_points") or []),
            "unresolved_json": list(payload.get("unresolved_issues") or []),
            "before_code_sha256": sha256_text(before_code),
            "after_code": after_code,
            "after_code_sha256": sha256_text(after_code) if after_code.strip() else "",
            "model_name": str(payload.get("model_name") or ""),
            "prompt_version": str(payload.get("prompt_version") or ""),
            "latency_ms": payload.get("latency_ms"),
            "usage_json": dict(payload.get("usage") or {}),
        }
        if row is None:
            db.add(
                models.RecordRepair(
                    experiment_id=exp_id,
                    model_id=model_id,
                    repair_no=int(repair_no),
                    origin="live",
                    created_at=str(payload.get("created_at") or now_iso()),
                    **data,
                )
            )
        else:
            _merged(row, data, keep_when_empty=("after_code", "after_code_sha256", "explanation"))
        db.commit()


def record_repair(
    experiment_id: str,
    model_id: str,
    *,
    repair_no: int,
    base_attempt_no: int,
    before_code: str,
    fix,
    result_attempt_no: int | None = None,
) -> None:
    """A11 的一次修复尝试（成功/失败都记录，重试链完整保留）。"""
    _safe(
        "record_repair",
        _record_repair_inner,
        experiment_id,
        model_id,
        repair_no=repair_no,
        base_attempt_no=base_attempt_no,
        before_code=before_code,
        fix=fix,
        result_attempt_no=result_attempt_no,
    )


# --------------------------------------------------------------------------
# 5. A12 校验记录（追加版本，不覆盖）
# --------------------------------------------------------------------------
def _record_validation_inner(
    exp_id: str,
    model_id: str,
    payload: dict,
    *,
    attempt_no: int | None = None,
    code_sha256: str = "",
    data_hashes: list[dict] | None = None,
    duration_ms: int | None = None,
) -> int:
    with session_scope() as db:
        last = db.scalar(
            select(func.max(models.ValidationRecord.version_no)).where(
                models.ValidationRecord.experiment_id == exp_id,
                models.ValidationRecord.model_id == model_id,
            )
        )
        version_no = int(last or 0) + 1
        db.add(
            models.ValidationRecord(
                experiment_id=exp_id,
                model_id=model_id,
                version_no=version_no,
                validation_status=str(payload.get("validation_status") or ""),
                summary=str(payload.get("summary") or "")[:8000],
                checks_json=list(payload.get("checks") or []),
                passed_count=int(payload.get("passed_count") or 0),
                failed_count=int(payload.get("failed_count") or 0),
                partial_count=int(payload.get("partial_count") or 0),
                unverifiable_count=int(payload.get("unverifiable_count") or 0),
                issues_json=list(payload.get("issues") or []),
                warnings_json=list(payload.get("warnings") or []),
                rule_version=str(payload.get("version") or ""),
                rule_sha256=sha256_text(json.dumps(payload.get("checks") or [], sort_keys=True, ensure_ascii=False)),
                code_sha256=code_sha256,
                data_hashes_json=list(data_hashes or []),
                attempt_no=attempt_no if attempt_no is not None else payload.get("attempt_index"),
                exec_status=str(payload.get("exec_status") or ""),
                exit_code=payload.get("exit_code"),
                duration_ms=duration_ms if duration_ms is not None else payload.get("duration_ms"),
                origin="live",
                checked_at=str(payload.get("checked_at") or now_iso()),
            )
        )
        db.commit()
        return version_no


def record_validation(
    experiment_id: str,
    model_id: str,
    payload: dict,
    *,
    attempt_no: int | None = None,
    code_sha256: str = "",
    data_hashes: list[dict] | None = None,
    duration_ms: int | None = None,
) -> None:
    """保存一次 A12 完整校验报告（同一实验可有多份，按 version_no 递增）。"""
    _safe(
        "record_validation",
        _record_validation_inner,
        experiment_id,
        model_id,
        dict(payload or {}),
        attempt_no=attempt_no,
        code_sha256=code_sha256,
        data_hashes=data_hashes,
        duration_ms=duration_ms,
    )


# --------------------------------------------------------------------------
# 6. 最终输出 + 收尾
# --------------------------------------------------------------------------
def _output_payload(exp_id: str, model_id: str, run, status: str, outcome: dict) -> dict:
    from app.services import result_view

    derived = result_view.derive_run_summary(run) if run is not None else {}
    attempts = list(getattr(run, "attempts_json", None) or [])
    final_att = result_view._last_executed(attempts) if attempts else None  # 与 A13 同一口径
    code = str((final_att or {}).get("code") or "")
    stdout, cut_out = sanitize_text(str((final_att or {}).get("stdout") or ""))
    stderr, cut_err = sanitize_text(str((final_att or {}).get("stderr") or ""))
    return {
        "experiment_id": exp_id,
        "model_id": model_id,
        "status": str(getattr(run, "status", "") or status),
        "outcome_code": str(outcome.get("code") or ""),
        "outcome_label": str(outcome.get("label") or ""),
        "answer": str(derived.get("final_answer") or ""),
        "answer_source": str(derived.get("final_answer_source") or ""),
        "metrics_json": list(derived.get("result_metrics") or []),
        "result_json": (derived.get("result_payload") if isinstance(derived.get("result_payload"), dict) else None),
        "result_json_ok": bool(derived.get("result_json_ok")),
        "result_json_error": str(derived.get("result_json_error") or "")[:400],
        "final_code": code,
        "final_code_sha256": sha256_text(code),
        "final_attempt_no": (final_att or {}).get("index"),
        "final_stdout": stdout,
        "final_stderr": stderr,
        "sample_size": derived.get("sample_size"),
        "error": redact.redact_secrets(str(getattr(run, "error", "") or ""))[:8000],
        "origin": "live",
        "created_at": now_iso(),
    }


def _store_output(db, data: dict, *, keep_answer: bool = False) -> None:
    exp_id = data["experiment_id"]
    model_id = data["model_id"]
    row = db.scalar(
        select(models.ExperimentOutput)
        .where(
            models.ExperimentOutput.experiment_id == exp_id,
            models.ExperimentOutput.model_id == model_id,
        )
        .order_by(models.ExperimentOutput.version_no.desc())
    )
    if row is None:
        db.add(models.ExperimentOutput(version_no=1, **data))
        return
    same = (
        row.final_code_sha256 == data["final_code_sha256"]
        and (row.answer or "") == (data["answer"] or "")
        and row.final_attempt_no == data["final_attempt_no"]
    )
    if same:
        _merged(row, data, keep_when_empty=("answer", "final_code", "final_stdout", "final_stderr") if keep_answer else ())
        return
    # 内容变了（重跑/再次校验/再次收尾）→ 追加新版本，旧版本保留
    db.add(models.ExperimentOutput(version_no=int(row.version_no or 1) + 1, **data))


def _finalize_inner(exp_id: str, record_state: str | None = None) -> dict | None:
    from app.services import result_view

    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        if exp is None:
            return None
        runs = list(db.scalars(select(models.ModelRun).where(models.ModelRun.experiment_id == exp_id)).all())
        validation_models = {}
        if isinstance(exp.validation_json, dict):
            validation_models = exp.validation_json.get("models") or {}
        outcome = result_view.derive_outcome(exp, runs, validation_models)
        exp.outcome_json = outcome
        exp.record_state = record_state or ("interrupted" if exp.record_state == "interrupted" else "final")
        if not (exp.title or "").strip():
            first = (exp.question_text or "").strip().splitlines()
            exp.title = (first[0][:80] if first else "") or "未命名实验"

        for run in runs:
            _store_output(db, _output_payload(exp_id, run.model_id, run, exp.status, outcome))

        # 实验级汇总行（model_id=""）：结论取第一个有内容的模型结果，指标合并
        answers = []
        metrics: list[dict] = []
        for run in runs:
            payload = _output_payload(exp_id, run.model_id, run, exp.status, outcome)
            if payload["answer"]:
                answers.append(payload["answer"])
            metrics.extend(payload["metrics_json"])
        summary = {
            "experiment_id": exp_id,
            "model_id": "",
            "status": exp.status,
            "outcome_code": outcome.get("code"),
            "outcome_label": outcome.get("label"),
            "answer": answers[0] if answers else "",
            "answer_source": "models" if answers else "",
            "metrics_json": metrics[:200],
            "result_json": None,
            "result_json_ok": any(m.get("key") for m in metrics),
            "result_json_error": "",
            "final_code": "",
            "final_code_sha256": "",
            "final_attempt_no": None,
            "final_stdout": "",
            "final_stderr": "",
            "sample_size": None,
            "error": str(exp.error or "")[:8000],
            "origin": "live",
            "created_at": now_iso(),
        }
        _store_output(db, summary, keep_answer=True)
        db.commit()
        # 一并回传记录状态，供 runner 把 finalize 步骤写成真实结果
        out = dict(outcome or {})
        out["record_state"] = exp.record_state
        out["experiment_id"] = exp_id
        return out


def finalize_experiment(experiment_id: str, *, record_state: str | None = None) -> dict | None:
    """任务结束后：写最终输出（按版本追加）+ 记录结论与记录状态。

    返回 outcome（含 record_state / experiment_id），供调用方回填 finalize 步骤的文案。
    """
    return _safe("finalize_experiment", _finalize_inner, experiment_id, record_state)


def _mark_interrupted_inner(exp_id: str, reason: str) -> None:
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        if exp is None:
            return
        exp.record_state = "interrupted"
        if not (exp.error or "").strip():
            exp.error = reason
        db.commit()


def mark_interrupted(experiment_id: str, reason: str = "后端服务重启，任务已中断") -> None:
    """启动时把上次没跑完的实验标记为中断（记录状态与任务状态同时如实反映）。

    标记后立刻收尾一次：把已经产生的部分结果写成输出行，避免“任务中断 → 结果没落库”。
    """
    _safe("mark_interrupted", _mark_interrupted_inner, experiment_id, reason)
    finalize_experiment(experiment_id, record_state="interrupted")


def _mark_interrupted_all_inner() -> int:
    with session_scope() as db:
        rows = list(
            db.scalars(
                select(models.Experiment).where(models.Experiment.status.in_(["queued", "running"]))
            ).all()
        )
        for exp in rows:
            exp.record_state = "interrupted"
        db.commit()
        return len(rows)


def mark_all_stale_interrupted() -> None:
    _safe("mark_all_stale_interrupted", _mark_interrupted_all_inner)


# --------------------------------------------------------------------------
# 7. 文件校验
# --------------------------------------------------------------------------
def _file_row(db, file_id: str):
    return db.scalar(select(models.UploadedFile).where(models.UploadedFile.file_id == file_id))


def _verify_files_inner(exp_id: str) -> list[dict]:
    from app.services import file_service

    results: list[dict] = []
    with session_scope() as db:
        rels = list(
            db.scalars(select(models.ExperimentFile).where(models.ExperimentFile.experiment_id == exp_id)).all()
        )
        for rel in rels:
            row = _file_row(db, rel.file_id)
            expected = (rel.sha256 or (row.sha256 if row else "") or "").strip()
            if row is None:
                rel.verify_status = "missing"
                rel.verified_at = now_iso()
                results.append({"file_id": rel.file_id, "name": rel.name, "status": "missing",
                                "expected": expected, "actual": "", "error": "文件记录不存在"})
                continue
            try:
                path = file_service.absolute_path(row)
            except Exception as exc:  # noqa: BLE001
                rel.verify_status = "missing"
                rel.verified_at = now_iso()
                results.append({"file_id": rel.file_id, "name": rel.name, "status": "missing",
                                "expected": expected, "actual": "", "error": str(exc)})
                continue
            actual, err = file_sha256(path)
            if err:
                status = "missing"
            elif not expected:
                status = "ok"  # 旧记录没有哈希，无法比对，但文件本身存在可读
            elif actual == expected:
                status = "ok"
            else:
                status = "mismatch"
            rel.verify_status = status
            rel.verified_at = now_iso()
            rel.verified_sha256 = actual
            if not rel.sha256:
                rel.sha256 = actual or ""
            if not rel.stored_name:
                rel.stored_name = row.stored_name
            results.append(
                {
                    "file_id": rel.file_id,
                    "name": rel.name,
                    "role": rel.role,
                    "status": status,
                    "expected": expected,
                    "actual": actual,
                    "error": err,
                    "verified_at": rel.verified_at,
                }
            )
        db.commit()
    return results


def verify_experiment_files(experiment_id: str) -> list[dict]:
    """重算 SHA-256 并回写校验状态（ok / mismatch / missing）。"""
    return _safe("verify_experiment_files", _verify_files_inner, experiment_id) or []


def _refresh_file_meta_inner(exp_id: str) -> None:
    """实验开始时把文件的哈希 / 存储名 / MIME / 上传时间同步进 experiment_files。"""
    with session_scope() as db:
        rels = list(
            db.scalars(select(models.ExperimentFile).where(models.ExperimentFile.experiment_id == exp_id)).all()
        )
        changed = False
        for rel in rels:
            row = _file_row(db, rel.file_id)
            if row is None:
                continue
            if not rel.sha256 and row.sha256:
                rel.sha256 = row.sha256
                changed = True
            if not rel.stored_name and row.stored_name:
                rel.stored_name = row.stored_name
                changed = True
            if not rel.uploaded_at and row.created_at:
                rel.uploaded_at = row.created_at
                changed = True
            if not rel.mime_type:
                rel.mime_type = {
                    "csv": "text/csv",
                    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    "xls": "application/vnd.ms-excel",
                    "json": "application/json",
                    "txt": "text/plain",
                    "dta": "application/x-stata-dta",
                    "parquet": "application/octet-stream",
                }.get((row.ext or "").lower().lstrip("."), "application/octet-stream")
                changed = True
        if changed:
            db.commit()


def refresh_file_meta(experiment_id: str) -> None:
    _safe("refresh_file_meta", _refresh_file_meta_inner, experiment_id)


# --------------------------------------------------------------------------
# 8. 读取：完整记录
# --------------------------------------------------------------------------
def _iso(value) -> str:
    return str(value or "")


def _model_label(db, model_id: str) -> dict:
    cfg = db.scalar(select(models.ModelConfig).where(models.ModelConfig.id == model_id))
    if cfg is None:
        return {"model_id": model_id, "provider": "", "name": model_id, "version": ""}
    return {"model_id": model_id, "provider": cfg.provider, "name": cfg.name, "version": cfg.version}


def _public_user_id(db, owner_user_id) -> str:
    """对外展示用用户编号（public_id），查不到时退回原值，不伪造。"""
    try:
        public = db.scalar(select(models.User.public_id).where(models.User.id == owner_user_id))
    except Exception:  # noqa: BLE001
        public = None
    return str(public or owner_user_id or "")


def _agent_core_payload(exp) -> dict:
    """Agent 核心能力的 A14 记录：追问、长上下文、重规划、运行监控。

    只读派生，不修改原有字段；旧记录（四列均为 NULL）明确标 recorded=False，
    不补造数据。原文不落库，长上下文只给分块索引/摘要/来源位置。
    """
    clarify_state = dict(exp.clarify_json or {})
    context_meta = dict(exp.context_json or {})
    replan_state = dict(exp.replan_json or {})
    runtime = dict(exp.runtime_json or {})
    recorded = bool(clarify_state or context_meta or replan_state or runtime)
    return {
        "recorded": recorded,
        "version": "agent-core-v1",
        "clarify": {
            "status": clarify_state.get("status") or "",
            "level": clarify_state.get("level") or "",
            "label": clarify_state.get("label") or "",
            "rounds": int(clarify_state.get("rounds") or 0),
            "questions": list(clarify_state.get("questions") or []),
            "defaults": list(clarify_state.get("defaults") or []),
            "reasons": list(clarify_state.get("reasons") or []),
            "history": list(clarify_state.get("history") or []),
            "asked_at": clarify_state.get("asked_at") or "",
            "checked_at": clarify_state.get("checked_at") or "",
        },
        "context": {
            "enabled": bool(context_meta.get("enabled")),
            "reason": context_meta.get("reason") or "",
            "source": context_meta.get("source") or "",
            "total_chars": int(context_meta.get("total_chars") or 0),
            "chunk_count": int(context_meta.get("chunk_count") or 0),
            "chunk_chars": context_meta.get("chunk_chars"),
            "threshold": context_meta.get("threshold"),
            "summary": context_meta.get("summary") or {},
            "uncertain": list(context_meta.get("uncertain") or []),
            "chunks": list(context_meta.get("chunks") or []),
            "trace_note": context_meta.get("trace_note") or "",
        },
        "replan": {
            "count": int(replan_state.get("count") or 0),
            "max": int(replan_state.get("max_replans") or 0),
            "events": list(replan_state.get("events") or []),
        },
        "runtime": {
            "totals": runtime.get("totals") or {},
            "models": runtime.get("models") or [],
            "strategies": list(runtime.get("strategies") or []),
            "executor": runtime.get("executor") or {},
            "queue": runtime.get("queue") or {},
            "context": runtime.get("context") or {},
            "complexity": runtime.get("complexity") or {},
            "generated_at": runtime.get("generated_at") or "",
        },
        "note": (
            ""
            if recorded
            else "该实验未记录 Agent 核心能力信息（优化前的历史实验，不补造数据）"
        ),
    }


def build_record(db, exp) -> dict:
    """把一次实验的全部记录读出来（权限由调用方先用 load_experiment 校验）。

    验收修复 P2-3：读取路径统一脱敏。历史库里可能残留修复前写入的供应商原文
    （含 ak-/org-/proj- 或 Bearer Token），所以这里对整棵树再走一次 redact_tree，
    保证 /record 接口、历史详情页与导出看到的都不含账号标识。
    """
    return redact.redact_tree(_build_record_raw(db, exp))


def _build_record_raw(db, exp) -> dict:
    """build_record 的原始装配逻辑（未脱敏，仅内部使用）。"""
    exp_id = exp.experiment_id
    runs = list(db.scalars(select(models.ModelRun).where(models.ModelRun.experiment_id == exp_id)).all())
    rels = list(db.scalars(select(models.ExperimentFile).where(models.ExperimentFile.experiment_id == exp_id)).all())
    env = db.scalar(select(models.RecordEnv).where(models.RecordEnv.experiment_id == exp_id))
    rules = list(
        db.scalars(
            select(models.RuleSnapshot)
            .where(models.RuleSnapshot.experiment_id == exp_id)
            .order_by(models.RuleSnapshot.rule_key)
        ).all()
    )
    attempts = list(
        db.scalars(
            select(models.RecordAttempt)
            .where(models.RecordAttempt.experiment_id == exp_id)
            .order_by(models.RecordAttempt.model_id, models.RecordAttempt.attempt_no)
        ).all()
    )
    decisions = list(
        db.scalars(
            select(models.RecordDecision)
            .where(models.RecordDecision.experiment_id == exp_id)
            .order_by(models.RecordDecision.model_id, models.RecordDecision.attempt_no)
        ).all()
    )
    repairs = list(
        db.scalars(
            select(models.RecordRepair)
            .where(models.RecordRepair.experiment_id == exp_id)
            .order_by(models.RecordRepair.model_id, models.RecordRepair.repair_no)
        ).all()
    )
    validations = list(
        db.scalars(
            select(models.ValidationRecord)
            .where(models.ValidationRecord.experiment_id == exp_id)
            .order_by(models.ValidationRecord.model_id, models.ValidationRecord.version_no)
        ).all()
    )
    outputs = list(
        db.scalars(
            select(models.ExperimentOutput)
            .where(models.ExperimentOutput.experiment_id == exp_id)
            .order_by(models.ExperimentOutput.model_id, models.ExperimentOutput.version_no)
        ).all()
    )
    calls = list(
        db.scalars(
            select(models.ModelCall)
            .where(models.ModelCall.experiment_id == exp_id)
            .order_by(models.ModelCall.created_at)
        ).all()
    )

    files = []
    for rel in rels:
        row = _file_row(db, rel.file_id)
        size = rel.size or (row.size if row else 0)
        files.append(
            {
                "file_id": rel.file_id,
                "role": rel.role,
                "original_filename": rel.name or (row.original_name if row else ""),
                "stored_filename": rel.stored_name or (row.stored_name if row else ""),
                "file_type": rel.format or (row.ext if row else ""),
                "mime_type": rel.mime_type or "",
                "file_size": size,
                "file_hash": rel.sha256 or (row.sha256 if row else ""),
                "storage_ref": (row.relative_path if row else "未记录"),
                "uploaded_at": rel.uploaded_at or (row.created_at if row else ""),
                "rows": rel.rows,
                "cols": rel.cols,
                "verify_status": rel.verify_status or "unverified",
                "verified_at": rel.verified_at,
                "verified_sha256": rel.verified_sha256 or "",
                "exists": bool(row is not None and not row.deleted_at),
            }
        )

    # 提示词版本：模板仓库 + 本次实际发生的调用（含每次调用的哈希）
    prompt_types = {}
    for c in calls:
        item = prompt_types.setdefault(
            c.purpose,
            {
                "prompt_type": c.purpose,
                "prompt_version": c.prompt_version,
                "prompt_hash": c.prompt_hash,
                "prompt_chars": c.prompt_chars,
                "calls": 0,
                "models": [],
                "first_at": c.created_at,
                "last_at": c.created_at,
            },
        )
        item["calls"] += 1
        if c.model_id not in item["models"]:
            item["models"].append(c.model_id)
        item["last_at"] = c.created_at
        if not item["prompt_hash"] and c.prompt_text:
            item["prompt_hash"] = sha256_text(c.prompt_text)
    tpl_rows = list(
        db.scalars(select(models.PromptTemplate).order_by(models.PromptTemplate.prompt_type)).all()
    )
    templates = [
        {
            "prompt_type": t.prompt_type,
            "version": t.version,
            "sha256": t.sha256,
            "chars": t.chars,
            "text": t.text,
            "created_at": t.created_at,
        }
        for t in tpl_rows
    ]

    validation_json = exp.validation_json if isinstance(exp.validation_json, dict) else {}
    outcome = exp.outcome_json if isinstance(exp.outcome_json, dict) else {}

    timeline = []
    for a in attempts:
        timeline.append({"at": a.created_at, "kind": "attempt", "model_id": a.model_id,
                         "text": f"第 {a.attempt_no} 次代码（{a.status}）"})
    for d in decisions:
        timeline.append({"at": d.decided_at, "kind": "decision", "model_id": d.model_id,
                         "text": f"第 {d.attempt_no} 次执行后的判断：{d.decision or '判断失败'}"})
    for r in repairs:
        timeline.append({"at": r.created_at, "kind": "repair", "model_id": r.model_id,
                         "text": f"第 {r.repair_no} 次修复（{r.status or '未取到结果'}）"})
    for v in validations:
        timeline.append({"at": v.checked_at, "kind": "validation", "model_id": v.model_id,
                         "text": f"独立校验 v{v.version_no}：{v.validation_status}"})
    for o in outputs:
        timeline.append({"at": o.created_at, "kind": "output", "model_id": o.model_id,
                         "text": f"输出 v{o.version_no}（{o.outcome_label or o.outcome_code}）"})
    timeline.sort(key=lambda x: _iso(x.get("at")))

    return {
        "experiment": {
            "experiment_id": exp.experiment_id,
            "task_id": exp.experiment_id,
            "user_id": exp.owner_user_id,
            "user_public_id": _public_user_id(db, exp.owner_user_id),
            "title": exp.title or "",
            "question_text": exp.question_text or "",
            "question_file": {
                "file_id": exp.question_file_id,
                "name": exp.question_file_name,
            },
            "status": exp.status,
            "record_state": exp.record_state or "live",
            "outcome": outcome,
            "created_at": exp.created_at,
            "started_at": exp.started_at,
            "completed_at": exp.finished_at,
            "duration_ms": exp.duration_ms,
            "error_message": exp.error or "",
        },
        "files": files,
        "env": (
            {
                "python_version": env.python_version,
                "platform": env.platform,
                "executor_mode": env.executor_mode,
                "packages": env.packages_json or {},
                "settings": env.settings_json or {},
                "created_at": env.created_at,
            }
            if env is not None
            else {"recorded": False, "note": "该实验未记录环境快照（A14 之前的历史实验）"}
        ),
        "prompts": list(prompt_types.values()),
        "prompt_templates": templates,
        # 规则 V2.0：任务识别 / 执行计划 / 数据质量 / 机器核对 / 声明 / 终止说明（只增字段）
        "rule_engine": exp.rule_plan_json
        or {"recorded": False, "note": "该实验未记录规则 V2.0 评估（接入前的历史实验）"},
        # Agent 核心能力：追问/长上下文/重规划/运行监控（旧记录为 NULL → recorded=False，不编造）
        "agent_core": _agent_core_payload(exp),
        "rules": [
            {
                "rule_key": r.rule_key,
                "name": r.name,
                "version": r.version,
                "sha256": r.text_sha256,
                "chars": len(r.text or ""),
                "text": r.text,
                "updated_at": r.rule_updated_at,
            }
            for r in rules
        ],
        "models": [_model_label(db, run.model_id) | {"status": run.status, "error": run.error or ""} for run in runs],
        "attempts": [
            {
                "attempt_id": a.attempt_id,
                "model_id": a.model_id,
                "model_name": a.model_name,
                "attempt_no": a.attempt_no,
                "status": a.status,
                "exit_code": a.exit_code,
                "code": a.code,
                "code_sha256": a.code_sha256,
                "code_lines": a.code_lines,
                "stdout": a.stdout,
                "stderr": a.stderr,
                "stdout_bytes": a.stdout_bytes,
                "stderr_bytes": a.stderr_bytes,
                "output_truncated": bool(a.output_truncated),
                "error": a.error,
                "error_type": a.error_type,
                "exec_mode": a.exec_mode,
                "exec_files": a.exec_files_json or [],
                "generate_duration_ms": a.generate_duration_ms,
                "exec_duration_ms": a.exec_duration_ms,
                "total_duration_ms": a.total_duration_ms,
                "generated_by": a.generated_by,
                "fix": a.fix_json or {},
                "origin": a.origin,
                "created_at": a.created_at,
                "updated_at": a.updated_at,
            }
            for a in attempts
        ],
        "decisions": [
            {
                "model_id": d.model_id,
                "attempt_no": d.attempt_no,
                "decision": d.decision,
                "ok": bool(d.ok),
                "reason": d.reason,
                "evidence": d.evidence_json or [],
                "missing_requirements": d.missing_json or [],
                "confidence": d.confidence,
                "call_status": d.call_status,
                "parse_status": d.parse_status,
                "error_code": d.error_code,
                "error_message": d.error_message,
                "latency_ms": d.latency_ms,
                "usage": d.usage_json or {},
                "prompt_version": d.prompt_version,
                "model_name": d.model_name,
                "api_model": d.api_model,
                "origin": d.origin,
                "decided_at": d.decided_at,
            }
            for d in decisions
        ],
        "repairs": [
            {
                "model_id": r.model_id,
                "repair_no": r.repair_no,
                "base_attempt_no": r.base_attempt_no,
                "result_attempt_no": r.result_attempt_no,
                "status": r.status,
                "ok": bool(r.ok),
                "error_code": r.error_code,
                "error_message": r.error_message,
                "explanation": r.explanation,
                "changed_points": r.changed_json or [],
                "unresolved_issues": r.unresolved_json or [],
                "before_code_sha256": r.before_code_sha256,
                "after_code": r.after_code,
                "after_code_sha256": r.after_code_sha256,
                "model_name": r.model_name,
                "prompt_version": r.prompt_version,
                "latency_ms": r.latency_ms,
                "usage": r.usage_json or {},
                "origin": r.origin,
                "created_at": r.created_at,
            }
            for r in repairs
        ],
        "validations": [
            {
                "validation_id": f"{v.experiment_id}-{v.model_id or 'exp'}-v{v.version_no}",
                "model_id": v.model_id,
                "version_no": v.version_no,
                "validation_status": v.validation_status,
                "summary": v.summary,
                "checks": v.checks_json or [],
                "passed_count": v.passed_count,
                "failed_count": v.failed_count,
                "partial_count": v.partial_count,
                "unverifiable_count": v.unverifiable_count,
                "issues": v.issues_json or [],
                "warnings": v.warnings_json or [],
                "rule_version": v.rule_version,
                "rule_sha256": v.rule_sha256,
                "code_sha256": v.code_sha256,
                "data_hashes": v.data_hashes_json or [],
                "attempt_no": v.attempt_no,
                "exec_status": v.exec_status,
                "exit_code": v.exit_code,
                "duration_ms": v.duration_ms,
                "origin": v.origin,
                "checked_at": v.checked_at,
            }
            for v in validations
        ],
        "outputs": [
            {
                "model_id": o.model_id,
                "version_no": o.version_no,
                "status": o.status,
                "outcome_code": o.outcome_code,
                "outcome_label": o.outcome_label,
                "answer": o.answer,
                "answer_source": o.answer_source,
                "metrics": o.metrics_json or [],
                "result_json": o.result_json,
                "result_json_ok": bool(o.result_json_ok),
                "result_json_error": o.result_json_error,
                "final_code": o.final_code,
                "final_code_sha256": o.final_code_sha256,
                "final_attempt_no": o.final_attempt_no,
                "final_stdout": o.final_stdout,
                "final_stderr": o.final_stderr,
                "sample_size": o.sample_size,
                "error": o.error,
                "origin": o.origin,
                "created_at": o.created_at,
            }
            for o in outputs
        ],
        "model_calls": [
            {
                "purpose": c.purpose,
                "model_id": c.model_id,
                "provider": c.provider,
                "api_model": c.api_model,
                "attempt_no": c.attempt_no,
                "status": c.status,
                "prompt_version": c.prompt_version,
                "prompt_hash": c.prompt_hash or (sha256_text(c.prompt_text) if c.prompt_text else ""),
                "prompt_chars": c.prompt_chars or len(c.prompt_text or ""),
                "latency_ms": c.latency_ms,
                "http_status": c.http_status,
                "finish_reason": c.finish_reason,
                "usage": c.usage_json or {},
                "error_code": c.error_code,
                "error_message": c.error_message,
                # 验收修复 P2-4：该次调用实际使用的参数（旧记录为 None，不报错）
                "temperature": c.temperature,
                "max_tokens": c.max_tokens,
                "top_p": getattr(c, "top_p", None),
                "max_retries": getattr(c, "max_retries", None),
                "params": getattr(c, "params_json", None) or {},
                "created_at": c.created_at,
            }
            for c in calls
        ],
        "validation_snapshot": validation_json,
        "timeline": timeline,
        "counts": {
            "models": len(runs),
            "attempts": len(attempts),
            "decisions": len(decisions),
            "repairs": len(repairs),
            "validations": len(validations),
            "outputs": len(outputs),
            "model_calls": len(calls),
            "files": len(files),
            "rules": len(rules),
        },
    }


EXPORT_SCHEMA = "a14-record-1"


def export_payload(record: dict) -> dict:
    """导出用的结构化 JSON：加导出元信息，并明确声明不含密钥。

    不在导出里放的东西：API Key、Authorization、token、服务器绝对路径（build_record 里
    文件只给 relative_path，环境只给 data_dir 的最后一级目录名）。

    验收修复 P2-3：历史库里可能残留修复前写入的供应商原文（含 ak-/org-/proj- 或
    Bearer Token），因此导出前对整棵树再走一次统一脱敏，而不是只截断。
    """
    import copy as _copy

    data = _copy.deepcopy(record)
    data.pop("export", None)
    data.pop("security", None)
    data = redact.redact_tree(data)

    # A13/A14 导出契约修复：`models` 原来只有模型元信息，最终答案只在 `outputs`
    # 里，外部脚本按 `models[0].answer` 取就会得到空字符串（第三轮 30 题
    # final_answer.txt 全为 0 字节）。这里把每个模型最新一版 output 的结论/指标/
    # RESULT_JSON 合并进对应 model，同时保留完整 `outputs` 供追溯；不复制不存在的值。
    outputs = data.get("outputs") if isinstance(data.get("outputs"), list) else []
    latest: dict[str, dict] = {}
    for item in outputs:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("model_id") or "")
        if not model_id:
            continue
        try:
            version = int(item.get("version_no") or 0)
        except (TypeError, ValueError):
            version = 0
        prev = latest.get(model_id)
        if prev is None or version >= int(prev.get("version_no") or 0):
            latest[model_id] = item
    models = data.get("models") if isinstance(data.get("models"), list) else []
    for model in models:
        if not isinstance(model, dict):
            continue
        out = latest.get(str(model.get("model_id") or ""))
        if not out:
            continue
        model.setdefault("status", out.get("status") or "")
        model["answer"] = out.get("answer") or ""
        model["final_answer"] = out.get("answer") or ""
        model["answer_source"] = out.get("answer_source") or ""
        model["result_json"] = out.get("result_json")
        model["result_json_ok"] = bool(out.get("result_json_ok"))
        model["metrics"] = out.get("metrics") or []
        model["sample_size"] = out.get("sample_size")
        model["final_attempt_no"] = out.get("final_attempt_no")
        model["final_code"] = out.get("final_code") or ""
        model["final_stdout"] = out.get("final_stdout") or ""
        model["final_stderr"] = out.get("final_stderr") or ""
    # 兼容只读顶层 answer 的调用方：取第一个模型的非空结论，不造默认值。
    if "answer" not in data:
        data["answer"] = next(
            (str(m.get("answer") or "") for m in models if isinstance(m, dict) and str(m.get("answer") or "").strip()),
            "",
        )

    data["export"] = {
        "schema": EXPORT_SCHEMA,
        "exported_at": now_iso(),
        "generated_by": "A14 运行记录模块",
        "note": (
            "record_state=live 表示实验当时未结束；字段为空表示当时没有记录"
            "（历史实验不补造数据）。模型真实版本号若服务商未提供，记录中 model_version 为空。"
        ),
    }
    data["security"] = {
        "secrets_included": False,
        "note": "导出内容不含 API Key / Authorization / 访问 Token；文件仅保留相对存储引用，不暴露服务器绝对路径。",
    }
    return data


def list_summary(db, exps: list) -> dict[str, dict]:
    """列表页用的附加信息：A12 状态、重试次数、实际模型、记录完整度。"""
    ids = [e.experiment_id for e in exps]
    if not ids:
        return {}
    out: dict[str, dict] = {i: {"validation_status": "", "retries": 0, "models": [], "attempts": 0,
                                "records": False} for i in ids}
    # 每个模型取最新版本的状态；多模型状态不一致时标 mixed（不假装统一通过）
    per_model: dict[str, dict[str, tuple[int, str]]] = {}
    for row in db.scalars(
        select(models.ValidationRecord)
        .where(models.ValidationRecord.experiment_id.in_(ids))
        .order_by(models.ValidationRecord.version_no)
    ):
        if row.model_id == "":
            continue
        item = out.setdefault(row.experiment_id, {})
        item["records"] = True
        slot = per_model.setdefault(row.experiment_id, {})
        prev = slot.get(row.model_id)
        if prev is None or row.version_no >= prev[0]:
            slot[row.model_id] = (row.version_no, row.validation_status)
    for exp_id, slot in per_model.items():
        statuses = [s for _, s in slot.values() if s]
        if not statuses:
            continue
        out[exp_id]["validation_status"] = statuses[0] if len(set(statuses)) == 1 else "mixed"
    for row in db.scalars(
        select(models.RecordAttempt).where(models.RecordAttempt.experiment_id.in_(ids))
    ):
        item = out.setdefault(row.experiment_id, {})
        item["attempts"] = int(item.get("attempts") or 0) + 1
        if row.model_id not in item.setdefault("models", []):
            item["models"].append(row.model_id)
        item["records"] = True
        if row.attempt_no and int(row.attempt_no) > 1:
            item["retries"] = max(int(item.get("retries") or 0), int(row.attempt_no) - 1)
    for exp in exps:
        item = out.setdefault(exp.experiment_id, {})
        if not item.get("validation_status"):
            vj = exp.validation_json if isinstance(exp.validation_json, dict) else {}
            models_v = vj.get("models") or {}
            statuses = [str((v or {}).get("validation_status") or "") for v in models_v.values()]
            statuses = [s for s in statuses if s]
            if statuses:
                item["validation_status"] = statuses[0] if len(set(statuses)) == 1 else "mixed"
        if not item.get("models"):
            item["models"] = [
                str(m.get("id") or "") if isinstance(m, dict) else str(m)
                for m in (exp.models_json or [])
            ]
    return out


# --------------------------------------------------------------------------
# 9. 旧数据回填（只复制已经存在的内容，不编造）
# --------------------------------------------------------------------------
def backfill_legacy_records() -> dict:
    """把 A14 之前实验里**已经存在**的 attempts / 决策 / 修复 / 校验 / 派生输出复制到新表。

    - 只 INSERT 缺失行，唯一约束保证幂等；
    - 旧实验没有记录的东西（环境快照、提示词哈希）保持“未记录”，不伪造；
    - 单条失败不影响其它实验。
    """
    from app.services import result_view

    stats = {"experiments": 0, "attempts": 0, "decisions": 0, "repairs": 0, "validations": 0, "outputs": 0}
    with session_scope() as db:
        exps = list(db.scalars(select(models.Experiment).order_by(models.Experiment.id)).all())
    for exp in exps:
        try:
            with session_scope() as db:
                e = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp.experiment_id))
                if e is None:
                    continue
                stats["experiments"] += 1
                runs = list(
                    db.scalars(select(models.ModelRun).where(models.ModelRun.experiment_id == e.experiment_id)).all()
                )
                for run in runs:
                    for attempt in list(run.attempts_json or []):
                        data = _attempt_payload(e.experiment_id, run.model_id, run.model_name, dict(attempt))
                        exists = db.scalar(
                            select(models.RecordAttempt).where(
                                models.RecordAttempt.experiment_id == e.experiment_id,
                                models.RecordAttempt.model_id == run.model_id,
                                models.RecordAttempt.attempt_no == data["attempt_no"],
                            )
                        )
                        if exists is None:
                            data.update(origin="backfill", created_at=str(attempt.get("created_at") or now_iso()),
                                        updated_at=now_iso())
                            db.add(models.RecordAttempt(**data))
                            stats["attempts"] += 1
                        dec = attempt.get("decision")
                        if isinstance(dec, dict):
                            no = int(attempt.get("index") or 1)
                            if db.scalar(
                                select(models.RecordDecision).where(
                                    models.RecordDecision.experiment_id == e.experiment_id,
                                    models.RecordDecision.model_id == run.model_id,
                                    models.RecordDecision.attempt_no == no,
                                )
                            ) is None:
                                db.add(
                                    models.RecordDecision(
                                        experiment_id=e.experiment_id, model_id=run.model_id, attempt_no=no,
                                        decision=str(dec.get("decision") or ""), ok=bool(dec.get("ok")),
                                        reason=str(dec.get("reason") or "")[:8000],
                                        evidence_json=list(dec.get("evidence") or []),
                                        missing_json=list(dec.get("missing_requirements") or []),
                                        confidence=str(dec.get("confidence") or ""),
                                        call_status=str(dec.get("call_status") or ""),
                                        parse_status=str(dec.get("parse_status") or ""),
                                        error_code=str(dec.get("error_code") or ""),
                                        error_message=str(dec.get("error") or ""),
                                        latency_ms=dec.get("latency_ms"),
                                        usage_json=dict(dec.get("usage") or {}),
                                        prompt_version=str(dec.get("prompt_version") or ""),
                                        model_name=str(dec.get("model_name") or ""),
                                        api_model=str(dec.get("api_model") or ""),
                                        origin="backfill",
                                        decided_at=str(dec.get("decided_at") or now_iso()),
                                    )
                                )
                                stats["decisions"] += 1
                        if attempt.get("fix_explanation") or attempt.get("generated_by") == "fix":
                            no = int(attempt.get("index") or 1)
                            if db.scalar(
                                select(models.RecordRepair).where(
                                    models.RecordRepair.experiment_id == e.experiment_id,
                                    models.RecordRepair.model_id == run.model_id,
                                    models.RecordRepair.repair_no == max(no - 1, 1),
                                )
                            ) is None:
                                code = str(attempt.get("code") or "")
                                db.add(
                                    models.RecordRepair(
                                        experiment_id=e.experiment_id, model_id=run.model_id,
                                        repair_no=max(no - 1, 1),
                                        base_attempt_no=max(no - 1, 1),
                                        result_attempt_no=no,
                                        status="repaired",
                                        ok=True,
                                        explanation=str(attempt.get("fix_explanation") or ""),
                                        changed_json=list(attempt.get("fix_changed_points") or []),
                                        unresolved_json=list(attempt.get("fix_unresolved_issues") or []),
                                        before_code_sha256="",
                                        after_code=code,
                                        after_code_sha256=sha256_text(code),
                                        model_name=str(attempt.get("fix_model_name") or ""),
                                        prompt_version=str(attempt.get("prompt_version") or ""),
                                        usage_json=dict(attempt.get("fix_usage") or {}),
                                        origin="backfill",
                                        created_at=str(attempt.get("generated_at") or now_iso()),
                                    )
                                )
                                stats["repairs"] += 1
                # 校验：experiments.validation_json["models"]
                vj = e.validation_json if isinstance(e.validation_json, dict) else {}
                for model_id, payload in (vj.get("models") or {}).items():
                    if not isinstance(payload, dict):
                        continue
                    exists = db.scalar(
                        select(models.ValidationRecord).where(
                            models.ValidationRecord.experiment_id == e.experiment_id,
                            models.ValidationRecord.model_id == model_id,
                        )
                    )
                    if exists is not None:
                        continue
                    db.add(
                        models.ValidationRecord(
                            experiment_id=e.experiment_id, model_id=model_id, version_no=1,
                            validation_status=str(payload.get("validation_status") or ""),
                            summary=str(payload.get("summary") or "")[:8000],
                            checks_json=list(payload.get("checks") or []),
                            passed_count=int(payload.get("passed_count") or 0),
                            failed_count=int(payload.get("failed_count") or 0),
                            partial_count=int(payload.get("partial_count") or 0),
                            unverifiable_count=int(payload.get("unverifiable_count") or 0),
                            issues_json=list(payload.get("issues") or []),
                            warnings_json=list(payload.get("warnings") or []),
                            rule_version=str(payload.get("version") or ""),
                            attempt_no=payload.get("attempt_index"),
                            exec_status=str(payload.get("exec_status") or ""),
                            exit_code=payload.get("exit_code"),
                            duration_ms=payload.get("duration_ms"),
                            origin="backfill",
                            checked_at=str(payload.get("checked_at") or now_iso()),
                        )
                    )
                    stats["validations"] += 1
                # 输出：用 A13 派生层从已保存的 attempts 派生（不是编造，A13 页面本来就这么展示）
                if db.scalar(
                    select(models.ExperimentOutput).where(models.ExperimentOutput.experiment_id == e.experiment_id)
                ) is None:
                    outcome = result_view.derive_outcome(e, runs, vj.get("models") or {})
                    e.outcome_json = e.outcome_json or outcome
                    for run in runs:
                        _store_output(db, _output_payload(e.experiment_id, run.model_id, run, e.status, outcome))
                        stats["outputs"] += 1
                if not (e.title or "").strip():
                    first = (e.question_text or "").strip().splitlines()
                    e.title = (first[0][:80] if first else "") or "未命名实验"
                if e.record_state in (None, "", "live") and e.status in {"succeeded", "failed", "partial", "error", "cancelled"}:
                    e.record_state = "final"
                db.commit()
        except Exception:  # noqa: BLE001
            logger.exception("A14 回填实验 %s 失败（其余实验继续）", exp.experiment_id)
    return stats


def backfill_call_hash() -> dict:
    """给历史 model_calls 补提示词哈希（只算已保存内容，不改动其它字段）。"""
    stats = {"calls": 0}
    with session_scope() as db:
        rows = list(db.scalars(select(models.ModelCall).where(models.ModelCall.prompt_hash == "")).all())
        for call in rows:
            call.prompt_hash = sha256_text(call.prompt_text or "")
            call.prompt_chars = len(call.prompt_text or "")
            stats["calls"] += 1
        if rows:
            db.commit()
    return stats
