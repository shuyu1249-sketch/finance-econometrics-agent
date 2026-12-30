"""A11 自动纠错模块：把真实执行错误发回「生成这段代码的同一个模型」，拿回完整修复代码。

职责边界（改这个文件前请先看）：
- 输入：某条 ModelRun 的最后一次执行记录（代码 + stdout + stderr + exit_code + 状态）
        + A10 的决策结果 + 题目（文本/题目文件）+ 本次数据文件清单 + 规则；
- 动作：判断“该不该修”→ 拼修复提示词 → 复用 A8 适配器发一次请求 → 严格解析 JSON
        → 校验返回的代码确实是可编译的完整脚本；
- 输出：RepairResult（无论成功失败都返回，不抛异常），由 runner 落库、交回 A9 执行；
- 不做：执行代码（A9）、判断任务是否完成（A10）、独立校验统计结果（A12）、最终答案（A13）。

四条硬约束：
1. **次数由代码限制**：HARD_MAX_RETRIES=3，且只能调小（见 effective_max_retries）；
2. **不猜**：返回不是合法 JSON、没有代码、代码语法不过 → ok=False，绝不把无效响应交给执行器；
3. **不串模型**：只用调用方传进来的这条 run 的代码与日志；
4. **环境问题不修**：infra_error / disabled / 数据文件缺失 / 决策失败一律不进入修复。
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Experiment, ModelCall, ModelRun
from app.services import code_extract, model_service, question_context
from app.services.llm import prompts, registry
from app.services.llm.base import (
    ERROR_NO_CONTENT,
    ERROR_NO_CODE,
    ERROR_UNCONFIGURED,
    ERROR_UNKNOWN,
    ChatMessage,
    LLMRequest,
    param_float,
    param_int,
)
from app.utils import redact
from app.utils.time import now_iso

logger = logging.getLogger(__name__)

# 修复提示词版本（与 codegen / decision 分开记，便于追溯）
PROMPT_VERSION = prompts.FIX_PROMPT_VERSION

# --------------------------------------------------------------------------
# 重试上限：这是**代码层**的硬上限，配置与请求都只能在这个范围内调小
# --------------------------------------------------------------------------
HARD_MAX_RETRIES = 3

# 修复状态（写进 attempts[i]["correction"]["status"]）
CORRECTION_NOT_NEEDED = "not_needed"        # A10 判 completed，不需要修
CORRECTION_REPAIRED = "repaired"            # 修好了，并且最后一次执行完成
CORRECTION_PARTIAL = "repaired_not_completed"  # 修过但仍未完成（可能还有额度，也可能用完）
CORRECTION_CANNOT = "cannot_repair"         # 模型判断无法通过改代码解决
CORRECTION_MAX_RETRIES = "max_retries"      # 达到最大重试次数
CORRECTION_REPAIR_FAILED = "repair_failed"  # 修复调用/解析失败（或返回无效代码）
CORRECTION_INFRA = "infra_error"            # 执行基础设施错误，不进入修复
CORRECTION_DECISION_FAILED = "decision_failed"  # A10 判断失败，不进入修复
CORRECTION_DISABLED = "fix_disabled"        # 配置关闭了自动纠错
CORRECTION_ABORTED = "aborted"              # 用户取消 / 服务中断
CORRECTION_REGRESSION_ROLLBACK = "regression_rollback"  # 修复把已成功代码改坏，回退到上一次成功结果

# 这些执行错误是环境或数据问题，改代码解决不了，绝不进入修复
NON_REPAIRABLE_CODES = frozenset(
    {
        "docker_unavailable",
        "docker_run_failed",
        "insecure_local_disabled",
        "disabled",
        "prepare_failed",
        "file_missing",
        "file_copy",
        "file_type",
        "file_name",
        "timeout_startup",
    }
)

# 解析失败细分码
ERR_EMPTY = "empty_response"
ERR_NOT_JSON = "not_json"
ERR_NOT_OBJECT = "not_object"
ERR_MISSING_FIELD = "missing_field"
ERR_BAD_STATUS = "bad_status"
ERR_BAD_CODE = "bad_code_field"
ERR_CODE_INVALID = "code_not_runnable"
ERR_IDENTICAL_CODE = "identical_code"
ERR_BAD_EXPLANATION = "bad_explanation"
ERR_BAD_LIST = "bad_list_field"

STATUS_VALUES = ("repaired", "cannot_repair")
REQUIRED_FIELDS = ("status", "code", "explanation", "changed_points", "unresolved_issues")

MAX_RAW_STORE = 2000
MAX_STORE_TEXT = 200_000


# --------------------------------------------------------------------------
# 额度计算
# --------------------------------------------------------------------------
def effective_max_retries(requested: int | None = None) -> int:
    """算出本次任务真正允许的重试次数。

    规则（三层取最小，任何一层都调不大）：
    - 代码硬上限 HARD_MAX_RETRIES（3）；
    - 配置 FIX_MAX_RETRIES（默认 3，可调小）；
    - 任务请求 options.max_retries（可调小）。
    """
    try:
        cap = max(0, int(settings.fix_max_retries))
    except (TypeError, ValueError):
        cap = HARD_MAX_RETRIES
    cap = min(HARD_MAX_RETRIES, cap)
    if requested is None:
        return cap
    try:
        want = int(requested)
    except (TypeError, ValueError):
        return cap
    return max(0, min(cap, want))


# --------------------------------------------------------------------------
# 对外数据结构
# --------------------------------------------------------------------------
@dataclass
class RepairGate:
    """“这一次该不该进入自动纠错”的判断结果（纯本地判断，不调用模型）。"""

    allow: bool
    code: str = ""
    reason: str = ""
    correction_status: str = ""


@dataclass
class RepairResult:
    model_id: str
    model_name: str = ""
    provider: str = ""
    api_model: str = ""
    ok: bool = False
    status: str = ""            # repaired / cannot_repair / ""（没拿到合法结果）
    code: str = ""              # 只有 ok=True 且 status=repaired 时才是可执行代码
    explanation: str = ""
    changed_points: list[str] = field(default_factory=list)
    unresolved_issues: list[str] = field(default_factory=list)
    call_status: str = "error"  # ok / error
    parse_status: str = "invalid"  # ok / invalid
    error_code: str = ""
    error_message: str = ""
    raw_text: str = ""
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0
    http_status: int | None = None
    finish_reason: str = ""
    attempts: int = 0
    prompt_version: str = PROMPT_VERSION
    created_at: str = ""
    warnings: list[str] = field(default_factory=list)
    # 验收修复 P2-4：本次修复调用实际使用的参数（temperature / max_tokens / top_p / max_retries）
    request_params: dict = field(default_factory=dict)

    @property
    def repaired(self) -> bool:
        return bool(self.ok and self.status == "repaired" and self.code.strip())

    def as_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "api_model": self.api_model,
            "ok": self.ok,
            "status": self.status,
            "code_lines": len([ln for ln in self.code.splitlines() if ln.strip()]),
            "explanation": self.explanation,
            "changed_points": list(self.changed_points),
            "unresolved_issues": list(self.unresolved_issues),
            "call_status": self.call_status,
            "parse_status": self.parse_status,
            "error_code": self.error_code,
            "error": self.error_message,
            "latency_ms": self.latency_ms,
            "usage": dict(self.usage or {}),
            "prompt_version": self.prompt_version,
            "created_at": self.created_at or now_iso(),
            "warnings": list(self.warnings),
        }

    def user_message(self) -> str:
        name = self.model_name or self.model_id
        if self.repaired:
            return f"{name} 已给出修复后的完整代码（{len(self.code.splitlines())} 行）"
        if self.ok and self.status == "cannot_repair":
            return f"{name} 判断无法通过修改代码解决：{self.explanation or '未说明原因'}"
        return f"{name} 的自动修正失败：{self.error_message or '未拿到合法修复结果'}"


# --------------------------------------------------------------------------
# 该不该修（纯本地判断）
# --------------------------------------------------------------------------
def _code_digest(code: str) -> str:
    """代码指纹：忽略空行和行尾空白，用来识别“原样返回、没有真正修改”。"""
    lines = [line.rstrip() for line in (code or "").replace("\r\n", "\n").split("\n") if line.strip()]
    return hashlib.sha256("\n".join(lines).encode("utf-8", "replace")).hexdigest()


def gate(
    *,
    attempts: list[dict],
    decision,
    max_retries: int,
) -> RepairGate:
    """判断当前这条执行记录是否应该进入自动纠错。

    返回 RepairGate；allow=False 时 code/reason 说明为什么停。
    这一段完全不调用模型，是“不盲目重试”的第一道闸门。
    """
    if not settings.fix_enabled:
        return RepairGate(False, "fix_disabled", "自动纠错已在配置中关闭（FIX_ENABLED=false）", CORRECTION_DISABLED)

    if not attempts:
        return RepairGate(False, "no_attempt", "该模型没有执行记录，没有可修复的代码", CORRECTION_ABORTED)

    last = attempts[-1]
    status = str(last.get("status") or "")
    if status == "infra_error":
        return RepairGate(
            False,
            "infra_error",
            f"执行环境故障（{last.get('error_type') or 'infra_error'}），改代码解决不了，不进入自动纠错",
            CORRECTION_INFRA,
        )
    if status == "disabled":
        return RepairGate(False, "executor_disabled", "执行器已禁用，不进入自动纠错", CORRECTION_INFRA)

    err_code = str(last.get("error_type") or "")
    if err_code in NON_REPAIRABLE_CODES:
        return RepairGate(
            False,
            err_code,
            f"执行失败属于环境/数据问题（{err_code}），改代码解决不了，不进入自动纠错",
            CORRECTION_INFRA,
        )

    if not str(last.get("code") or "").strip():
        return RepairGate(False, "no_code", "该模型没有可执行的代码，无法修复", CORRECTION_ABORTED)

    # Q015 实测：连续 3 次修复都返回与上一次完全相同的代码，白耗了 3 次模型调用。
    # 在调用模型之前先做本地指纹比对；完全相同就不再修，并把原因写清楚。
    current_digest = _code_digest(str(last.get("code") or ""))
    for previous in attempts[:-1]:
        previous_code = str(previous.get("code") or "")
        if previous_code.strip() and _code_digest(previous_code) == current_digest:
            return RepairGate(
                False,
                ERR_IDENTICAL_CODE,
                "当前待修代码与之前某次尝试完全相同，说明上一轮修复没有真正修改代码；"
                "继续重试只会重复消耗模型调用，停止自动纠错",
                CORRECTION_REPAIR_FAILED,
            )

    retry_count = max(0, len(attempts) - 1)
    if retry_count >= max_retries:
        return RepairGate(
            False,
            "max_retries",
            f"已达到最大重试次数（{max_retries} 次），停止自动纠错",
            CORRECTION_MAX_RETRIES,
        )

    if decision is None:
        return RepairGate(False, "no_decision", "没有完成度判断结果，无法确认是否需要修代码", CORRECTION_DECISION_FAILED)
    if not getattr(decision, "ok", False):
        return RepairGate(
            False,
            "decision_failed",
            f"完成度判断失败（{getattr(decision, 'error_message', '') or '未给出合法决策'}），不拿它当修复依据",
            CORRECTION_DECISION_FAILED,
        )
    if decision.decision == "completed":
        return RepairGate(False, "completed", "A10 判断任务已完成，不需要修正", CORRECTION_NOT_NEEDED)

    return RepairGate(True, "needs_revision", f"A10 判断任务未完成：{decision.reason or ''}", "")


# --------------------------------------------------------------------------
# 解析修复响应
# --------------------------------------------------------------------------
class RepairFormatError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _strip_fence(text: str) -> tuple[str, bool]:
    """剥掉“整段被 ``` 围住”的外壳（提示词禁止围栏，模型偶尔仍会加）。"""
    raw = (text or "").strip()
    if not raw.startswith("```"):
        return raw, False
    lines = raw.splitlines()
    if len(lines) < 3 or not lines[-1].strip().startswith("```"):
        return raw, False
    return "\n".join(lines[1:-1]).strip(), True


def parse_repair(text: str) -> tuple[dict, dict]:
    """解析模型返回的修复 JSON。失败抛 RepairFormatError（带细分错误码）。

    返回 (payload, meta)；payload 里的 code 已经过“能编译成完整脚本”的校验。
    """
    raw = (text or "").strip()
    meta: dict = {"raw_chars": len(raw), "fence_stripped": False}
    if not raw:
        raise RepairFormatError(ERR_EMPTY, "模型返回内容为空")

    body, stripped = _strip_fence(raw)
    meta["fence_stripped"] = stripped
    if not body:
        raise RepairFormatError(ERR_EMPTY, "模型返回内容为空")

    try:
        payload = json.loads(body)
    except (TypeError, ValueError) as exc:
        raise RepairFormatError(ERR_NOT_JSON, f"模型返回的不是合法 JSON：{exc}") from exc
    if not isinstance(payload, dict):
        raise RepairFormatError(ERR_NOT_OBJECT, "模型返回的 JSON 不是对象（应为 {...}）")

    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        raise RepairFormatError(ERR_MISSING_FIELD, "模型返回的 JSON 缺少字段：" + "、".join(missing))

    status = payload.get("status")
    if not isinstance(status, str) or status.strip() not in STATUS_VALUES:
        raise RepairFormatError(
            ERR_BAD_STATUS, f"status 取值非法（必须 repaired 或 cannot_repair，实际 {status!r}）"
        )
    status = status.strip()

    explanation = payload.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        raise RepairFormatError(ERR_BAD_EXPLANATION, "explanation 必须是非空字符串")

    for key in ("changed_points", "unresolved_issues"):
        value = payload.get(key)
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise RepairFormatError(ERR_BAD_LIST, f"{key} 必须是字符串数组")

    code_raw = payload.get("code")
    if not isinstance(code_raw, str):
        raise RepairFormatError(ERR_BAD_CODE, "code 必须是字符串（完整 Python 脚本）")

    code = ""
    if status == "repaired":
        if not code_raw.strip():
            raise RepairFormatError(ERR_BAD_CODE, "status=repaired 但没有给出代码（只有解释不算修复）")
        # 允许模型把代码又包了一层 ```python … ```，用统一抽取器剥掉并做语法校验
        extracted = code_extract.extract_python(code_raw)
        if not extracted.ok:
            raise RepairFormatError(
                ERR_CODE_INVALID, f"返回的代码无法作为完整脚本运行：{extracted.error}"
            )
        code = extracted.code
        if extracted.warnings:
            meta["code_warnings"] = list(extracted.warnings)

    clean = {
        "status": status,
        "code": code,
        "explanation": explanation.strip()[:1000],
        "changed_points": [x.strip()[:300] for x in payload["changed_points"] if x.strip()][:8],
        "unresolved_issues": [x.strip()[:300] for x in payload["unresolved_issues"] if x.strip()][:8],
    }
    meta["extra_fields"] = sorted(set(payload) - set(REQUIRED_FIELDS))
    return clean, meta


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------
def repair_for_run(
    db: Session,
    *,
    run: ModelRun,
    experiment: Experiment,
    rules: list[dict],
    attempt: dict | None = None,
    decision=None,
    data_files: list[dict] | None = None,
    attempt_no: int | None = None,
    max_retries: int | None = None,
    adapter=None,
    rule_block: str = "",
    context_block: str = "",
) -> RepairResult:
    """为一条执行记录调用「生成该代码的同一个模型」，要一份修复后的完整代码。

    - attempt：要修的那次执行记录（默认取 attempts[-1]）；
    - decision：A10 的 DecisionResult（用于告诉模型“哪里没做完”）；
    - adapter：仅供测试注入固定响应；生产走 registry.build()，复用 A8 的密钥与地址；
    - 无论成功失败都返回 RepairResult，不抛异常，不写数据库（落库由 runner 负责）。
    """
    attempts = list(run.attempts_json or [])
    if attempt is None:
        if not attempts:
            return _fail(
                RepairResult(model_id=run.model_id, model_name=run.model_name or ""),
                ERROR_NO_CODE,
                "该模型没有执行记录，没有需要修复的代码",
            )
        attempt = attempts[-1]

    code = str(attempt.get("code") or "")
    result = RepairResult(
        model_id=run.model_id,
        model_name=run.model_name or run.model_id,
        created_at=now_iso(),
    )
    if not code.strip():
        return _fail(result, ERROR_NO_CODE, "该模型没有生成可执行代码，没有可修复的内容")

    index = int(attempt_no if attempt_no is not None else (attempt.get("index") or len(attempts) + 1))
    limit = effective_max_retries(max_retries if max_retries is not None else settings.fix_max_retries)
    if index - 1 > limit:  # 双保险：调用前再确认一次额度（绝不发第 4 次修复请求）
        return _fail(
            result,
            "max_retries",
            f"已达到最大重试次数（{limit} 次），不再请求模型修正",
        )

    question = question_context.load_question_context(db, experiment)
    result.warnings = list(question.warnings)

    cfg = model_service.get(db, run.model_id)
    if cfg is None:
        return _fail(result, ERROR_UNCONFIGURED, f"模型 {run.model_id} 不在模型目录中")
    if not cfg.enabled:
        return _fail(result, ERROR_UNCONFIGURED, f"模型 {cfg.name} 已被管理员停用")

    result.provider = cfg.provider or ""
    api_key = settings.model_api_key(cfg.id)
    api_model = registry.api_model_for(cfg.id)
    base_url = registry.base_url_for(cfg.id, cfg.base_url)
    result.api_model = api_model

    if adapter is None:
        if not api_key:
            return _fail(
                result,
                ERROR_UNCONFIGURED,
                f"模型 {cfg.name} 未配置 API Key（请在 .env 中设置 {registry.env_key_name(cfg.id)}）",
            )
        if not api_model:
            return _fail(
                result, ERROR_UNCONFIGURED, f"模型 {cfg.name} 未配置 API 模型名（{registry.env_model_name(cfg.id)}）"
            )
        if not base_url:
            return _fail(
                result, ERROR_UNCONFIGURED, f"模型 {cfg.name} 未配置 API 地址（{registry.env_prefix(cfg.id)}_BASE_URL）"
            )

    messages = build_messages_for(
        experiment=experiment,
        rules=rules,
        attempts=attempts,
        attempt=attempt,
        question=question,
        decision=decision,
        data_files=data_files,
        attempt_no=index,
        max_retries=limit,
        rule_block=rule_block,
        context_block=context_block,
    )

    if adapter is None:
        try:
            adapter = registry.build(cfg.id, base_url=cfg.base_url, api_key=api_key)
        except Exception as exc:  # pragma: no cover - 基础设施问题
            logger.exception("构造模型适配器失败 model=%s", cfg.id)
            return _fail(result, ERROR_UNKNOWN, f"无法初始化模型适配器：{exc}")

    # 修复请求的重试次数单独控制（默认 0）：修不好就如实记录，不叠加多次等待
    try:
        adapter.max_retries = max(0, int(settings.fix_llm_max_retries))
    except Exception:  # pragma: no cover
        pass

    try:
        llm = adapter.chat(
            LLMRequest(
                messages=messages,
                temperature=settings.fix_temperature,
                max_tokens=settings.fix_max_tokens,
                timeout=settings.fix_timeout_seconds,
                # 代码输出可能很长：不强制覆盖厂商默认预算（豆包思考 token 与正文共用）
                strict_params=False,
            )
        )
    except Exception as exc:  # pragma: no cover - 适配器约定不抛异常
        logger.exception("修复调用异常 model=%s", cfg.id)
        return _fail(result, ERROR_UNKNOWN, f"修复调用异常：{exc}")

    result.latency_ms = int(getattr(llm, "latency_ms", 0) or 0)
    result.usage = dict(getattr(llm, "usage", None) or {})
    result.http_status = getattr(llm, "http_status", None)
    result.finish_reason = getattr(llm, "finish_reason", "") or ""
    result.attempts = int(getattr(llm, "attempts", 0) or 0)
    result.warnings.extend(getattr(llm, "warnings", None) or [])
    # 验收修复 P2-4：本次修复调用实际使用的参数（含厂商强制覆盖）
    result.request_params = dict(getattr(llm, "request_params", None) or {})
    text = getattr(llm, "text", "") or ""
    result.raw_text = _scrub(text or getattr(llm, "raw_text", "") or "", api_key)

    # ---------- 调用失败（网络/鉴权/限流/超时…） ----------
    if not llm.ok:
        result.call_status = "error"
        result.parse_status = "invalid"
        err_code = getattr(llm, "error_code", "") or ERROR_UNKNOWN
        detail = _scrub(getattr(llm, "error_message", "") or "", api_key)
        _fail(result, err_code, _call_error_message(cfg.name, err_code, detail))
        _record_call(db, experiment, run, result, messages, index, status="error")
        # 鉴权失败才动模型在线状态；限流/超时是临时问题
        model_service.mark_call_result(
            db, cfg.id, ok=False, offline=(err_code == "auth"),
            note=f"最近一次自动修正调用失败：{result.error_message[:120]}",
        )
        return _finish(result)

    if not text.strip():
        result.call_status = "error"
        _fail(result, ERROR_NO_CONTENT, f"模型 {cfg.name} 的修复响应为空（可能被内容安全策略拦截或输出被截断）")
        _record_call(db, experiment, run, result, messages, index, status="error")
        model_service.mark_call_result(db, cfg.id, ok=False, note=result.error_message[:120])
        return _finish(result)

    result.call_status = "ok"

    # ---------- 先看是不是被 token 上限截断了（截断的 JSON 一定解析不了，要给出准确原因） ----------
    if (getattr(llm, "finish_reason", "") or "") == "length":
        result.parse_status = "invalid"
        result.error_code = "truncated"
        result.error_message = (
            f"模型 {cfg.name} 的修复响应被输出长度上限截断（finish_reason=length，已收 {len(text)} 字符）；"
            "本次按失败记录，不会把残缺代码交给执行器。可提高 FIX_MAX_TOKENS 后重试。"
        )
        result.ok = False
        _record_call(db, experiment, run, result, messages, index, status="error")
        logger.warning("修复响应被截断 experiment=%s model=%s chars=%s",
                       experiment.experiment_id, run.model_id, len(text))
        return _finish(result)

    # ---------- 解析与代码校验 ----------
    try:
        payload, meta = parse_repair(text)
    except RepairFormatError as exc:
        result.parse_status = "invalid"
        result.error_code = exc.code
        result.error_message = (
            f"模型 {cfg.name} 未返回合法的修复结果（{exc.message}）；"
            "本次修复按失败记录，不会把无效响应交给执行器"
        )
        result.ok = False
        _record_call(db, experiment, run, result, messages, index, status="error")
        logger.warning(
            "修复解析失败 experiment=%s model=%s code=%s raw=%s",
            experiment.experiment_id, run.model_id, exc.code, (text or "")[:200].replace("\n", " "),
        )
        return _finish(result)

    # ---------- 原样返回检测：调用已经发生，但不能再把同一份代码交给执行器 ----------
    if payload["status"] == "repaired" and _code_digest(payload["code"]) == _code_digest(code):
        result.parse_status = "invalid"
        result.error_code = ERR_IDENTICAL_CODE
        result.error_message = (
            f"模型 {cfg.name} 返回的修复代码与上一次完全相同，没有实际修改；"
            "本次修复按失败记录，不会重复执行同一份代码"
        )
        result.ok = False
        _record_call(db, experiment, run, result, messages, index, status="error")
        logger.warning(
            "修复代码原样返回 experiment=%s model=%s chars=%s",
            experiment.experiment_id, run.model_id, len(text or ""),
        )
        return _finish(result)

    result.parse_status = "ok"
    result.ok = True
    result.status = payload["status"]
    result.code = payload["code"]
    result.explanation = payload["explanation"]
    result.changed_points = payload["changed_points"]
    result.unresolved_issues = payload["unresolved_issues"]
    if meta.get("fence_stripped"):
        result.warnings.append("模型返回外面多包了一层代码围栏，已自动剥离")
    result.warnings.extend(meta.get("code_warnings") or [])

    _record_call(db, experiment, run, result, messages, index, status="ok")
    model_service.mark_call_result(
        db, cfg.id, ok=True, latency_ms=result.latency_ms,
        note=f"最近一次自动修正：{result.status}（{result.latency_ms} ms）",
    )
    logger.info(
        "自动修正完成 experiment=%s model=%s status=%s %s ms token=%s",
        experiment.experiment_id, run.model_id, result.status,
        result.latency_ms, result.usage.get("total_tokens"),
    )
    return _finish(result)


def build_messages_for(
    *,
    experiment: Experiment,
    rules: list[dict],
    attempts: list[dict],
    attempt: dict,
    question: "question_context.QuestionContext | None" = None,
    decision=None,
    data_files: list[dict] | None = None,
    attempt_no: int = 2,
    max_retries: int = 3,
    rule_block: str = "",
    context_block: str = "",
) -> list[ChatMessage]:
    """按一条执行记录拼修复提示词（单独拆出来，方便测试断言内容）。"""
    if question is None:
        question_text = experiment.question_text or ""
        question_doc = ""
        question_file = ""
    else:
        question_text = question.text
        question_doc = question.doc
        question_file = question.file_name

    from app.services.executor import _python_version  # 局部导入，避免执行器模块参与循环导入

    return prompts.build_fix_messages(
        question_text=question_text,
        question_doc=question_doc,
        question_file=question_file,
        data_files=data_files,
        rules=rules,
        code=str(attempt.get("code") or ""),
        exec_status=str(attempt.get("status") or "未知"),
        exit_code=attempt.get("exit_code") if isinstance(attempt.get("exit_code"), int) else None,
        duration_ms=attempt.get("exec_duration_ms") or attempt.get("duration_ms"),
        stdout=str(attempt.get("stdout") or ""),
        stderr=str(attempt.get("stderr") or ""),
        result_json=_result_json_of(attempt.get("stdout") or ""),
        exec_mode=str(attempt.get("exec_mode") or ""),
        exec_error=str(attempt.get("error") or ""),
        timed_out=(str(attempt.get("status") or "") == "timeout"),
        decision=(decision.store_dict() if decision is not None and hasattr(decision, "store_dict") else None),
        failed_attempts=[a for a in attempts if a is not attempt],
        attempt_no=attempt_no,
        max_retries=max_retries,
        python_version=_python_version(),
        rule_block=rule_block,
        context_block=context_block,
    )


# --------------------------------------------------------------------------
# 内部工具
# --------------------------------------------------------------------------
def _result_json_of(stdout: str) -> str:
    """从 stdout 里取最后一条 RESULT_JSON（取不到就返回空串，不猜）。"""
    mark = "RESULT_JSON:"
    for line in reversed((stdout or "").replace("\r\n", "\n").splitlines()):
        if line.strip().startswith(mark):
            return line.strip()[len(mark):].strip()[:4000]
    return ""


def _fail(result: RepairResult, code: str, message: str) -> RepairResult:
    result.ok = False
    result.error_code = code
    result.error_message = message
    return result


def _finish(result: RepairResult) -> RepairResult:
    if not result.created_at:
        result.created_at = now_iso()
    return result


def _scrub(text: str, api_key: str) -> str:
    """统一脱敏入口（P2-3）：API Key / Bearer / ak- org- proj- ep- sk- 标识一律替换。"""
    if not text:
        return ""
    return redact.redact_secrets(text, extra=[api_key] if api_key else [])


def _call_error_message(model_name: str, code: str, detail: str) -> str:
    labels = {
        "auth": "鉴权失败",
        "rate_limit": "被限流",
        "timeout": "调用超时",
        "network": "网络不可达",
        "server": "服务端错误",
        "bad_request": "请求被拒绝",
        "bad_response": "返回格式异常",
        "unconfigured": "未配置完成",
    }
    base = f"模型 {model_name} 的自动修正调用失败（{labels.get(code, code or '未知错误')}）"
    if detail:
        base += f"｜服务端说明：{detail[:180]}"
    return base


def _record_call(
    db: Session,
    experiment: Experiment,
    run: ModelRun,
    result: RepairResult,
    messages: list[ChatMessage],
    attempt_no: int,
    *,
    status: str,
) -> None:
    """写一条 model_calls（purpose=fix_code）。失败不影响主流程。"""
    try:
        prompt_text = json.dumps([m.as_dict() for m in messages], ensure_ascii=False)
    except (TypeError, ValueError):  # pragma: no cover
        prompt_text = ""
    # A14：提示词指纹 + 调用参数 + 脱敏后的服务地址（都不含密钥）
    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8", "replace")).hexdigest()
    base_url = ""
    try:
        cfg = model_service.get(db, run.model_id)
        raw_url = registry.base_url_for(run.model_id, cfg.base_url if cfg else "")
        parts = urlsplit(raw_url or "")
        base_url = (
            f"{parts.scheme}://{parts.hostname}{f':{parts.port}' if parts.port else ''}{parts.path or ''}"
            if parts.scheme and parts.hostname
            else ""
        )
    except Exception:  # noqa: BLE001
        base_url = ""
    try:
        db.add(
            ModelCall(
                experiment_id=experiment.experiment_id,
                model_id=run.model_id,
                purpose="fix_code",
                attempt_no=int(attempt_no),
                status=status,
                provider=result.provider,
                api_model=result.api_model,
                prompt_version=result.prompt_version,
                prompt_text=prompt_text[:MAX_STORE_TEXT],
                code=(result.code or "")[:MAX_STORE_TEXT],
                raw_text=(result.raw_text or "")[:MAX_STORE_TEXT],
                usage_json=result.usage or {},
                latency_ms=result.latency_ms,
                http_status=result.http_status,
                finish_reason=(result.finish_reason or "")[:40],
                error_code=result.error_code,
                error_message=result.error_message,
                created_at=now_iso(),
                prompt_hash=prompt_hash,
                prompt_chars=len(prompt_text),
                temperature=param_float(result.request_params.get("temperature"), settings.fix_temperature),
                max_tokens=param_int(result.request_params.get("max_tokens"), settings.fix_max_tokens),
                top_p=param_float(result.request_params.get("top_p"), None),
                max_retries=param_int(result.request_params.get("max_retries"), None),
                params_json=dict(result.request_params or {}),
                request_id="",
                base_url=base_url,
            )
        )
        db.commit()
    except Exception:  # pragma: no cover
        db.rollback()
        logger.exception("写入修复调用记录失败 experiment=%s model=%s", experiment.experiment_id, run.model_id)
