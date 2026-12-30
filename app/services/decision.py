"""A10 决策循环模块：把 A9 的真实执行日志发回「生成这段代码的那个模型」，让它判断任务是否完成。

职责边界（改这个文件前请先看）：
- 输入：某个 ModelRun 的真实执行记录（代码 + stdout + stderr + exit_code + 耗时 + 状态）；
- 动作：拼决策提示词 → 复用 A8 适配器发一次请求 → **严格**解析 JSON → 整理成统一结构；
- 输出：DecisionResult（无论成功失败都返回，不抛异常），由 runner 落库并推进步骤状态；
- 不做：改代码、重跑代码、重试修正（A11）；独立校验统计结果（A12）；最终答案展示（A13）。

三条硬约束：
1. **不猜测模型的判断**：没有合法 JSON / 字段缺失 / 取值非法，一律 ok=False，
   绝不默认 completed，也绝不把执行成功当成任务完成。
2. **不串模型**：只用调用方传进来的这一条 run 的代码与日志，函数内部不去查别的模型。
3. **不漏密钥**：提示词里只有题目、规则、代码、日志；落库前对 api_key 做脱敏。
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Experiment, ModelCall, ModelRun
from app.services import model_service, question_context
from app.services.llm import prompts, registry
from app.services.llm.base import (
    ERROR_BAD_RESPONSE,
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

# 决策提示词版本（与 codegen 的 prompts.PROMPT_VERSION 分开记，便于追溯）
PROMPT_VERSION = prompts.DECISION_PROMPT_VERSION

# ---------------- 状态取值（三套状态必须分开，不许混用） ----------------
# 1) Python 执行状态：沿用 executor 的 success / failed / timeout / infra_error / disabled
# 2) 模型决策状态：
DECISION_COMPLETED = "completed"
DECISION_NEEDS_REVISION = "needs_revision"
DECISION_VALUES = (DECISION_COMPLETED, DECISION_NEEDS_REVISION)
# 3) 决策调用状态：
CALL_OK = "ok"            # 请求发出去、拿到了响应
CALL_ERROR = "error"      # 请求失败（网络/鉴权/超时/空内容…）
PARSE_OK = "ok"           # 响应是合法决策 JSON
PARSE_INVALID = "invalid" # 响应不是合法决策 JSON

CONFIDENCE_VALUES = ("high", "medium", "low")

# 解析失败的细分原因（落库 + 报错用）
ERR_EMPTY = "empty_response"
ERR_NOT_JSON = "not_json"
ERR_NOT_OBJECT = "not_object"
ERR_MISSING_FIELD = "missing_field"
ERR_BAD_DECISION = "bad_decision"
ERR_BAD_REASON = "bad_reason"
ERR_BAD_EVIDENCE = "bad_evidence"
ERR_BAD_MISSING = "bad_missing_requirements"
ERR_BAD_CONFIDENCE = "bad_confidence"

REQUIRED_FIELDS = ("decision", "reason", "evidence", "missing_requirements", "confidence")

MAX_RAW_STORE = 2000      # 落库保留的响应原文上限
MAX_STORE_TEXT = 200_000  # 与 codegen_service 保持一致
RESULT_JSON_MARK = "RESULT_JSON:"


# --------------------------------------------------------------------------
# 对外数据结构
# --------------------------------------------------------------------------
@dataclass
class DecisionResult:
    """一次决策调用的统一返回结构（runner / 测试 / 后续 A11 都读这个）。"""

    model_id: str
    model_name: str = ""
    provider: str = ""
    api_model: str = ""
    # 是否拿到了**合法**的决策（调用成功 + JSON 合法 + 字段合规）
    ok: bool = False
    decision: str = ""            # completed / needs_revision / ""（未取到）
    reason: str = ""
    evidence: list[str] = field(default_factory=list)
    missing_requirements: list[str] = field(default_factory=list)
    confidence: str = ""          # high / medium / low / ""
    call_status: str = CALL_ERROR
    parse_status: str = PARSE_INVALID
    error_code: str = ""
    error_message: str = ""
    raw_text: str = ""
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0
    http_status: int | None = None
    finish_reason: str = ""
    prompt_version: str = PROMPT_VERSION
    decided_at: str = ""
    # 题目来源的告警（例如题目文件读不出来但有文本题目），不影响判断但必须留痕
    warnings: list[str] = field(default_factory=list)
    # 验收修复 P2-4：本次决策调用实际使用的参数（temperature / max_tokens / top_p / max_retries）
    request_params: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "api_model": self.api_model,
            "ok": self.ok,
            "decision": self.decision,
            "reason": self.reason,
            "evidence": list(self.evidence),
            "missing_requirements": list(self.missing_requirements),
            "confidence": self.confidence,
            "call_status": self.call_status,
            "parse_status": self.parse_status,
            "error_code": self.error_code,
            "error": self.error_message,
            "latency_ms": self.latency_ms,
            "usage": dict(self.usage or {}),
            "prompt_version": self.prompt_version,
            "decided_at": self.decided_at or now_iso(),
            "warnings": list(self.warnings),
        }

    def store_dict(self, *, exec_info: dict | None = None) -> dict:
        """写进 attempts[i]["decision"] 的字典：决策 + 对应执行记录的索引信息 + 原始响应节选。"""
        data = self.as_dict()
        data["exec"] = dict(exec_info or {})
        data["raw_text"] = (self.raw_text or "")[:MAX_RAW_STORE]
        return data

    def user_message(self) -> str:
        name = self.model_name or self.model_id
        if not self.ok:
            return f"{name} 的完成度判断失败：{self.error_message or '模型未返回合法决策'}"
        label = "任务已完成" if self.decision == DECISION_COMPLETED else "任务需要修正"
        reason = self.reason or ""
        return f"{name} 判断：{label}（confidence={self.confidence or '未给出'}）" + (
            f"｜{reason}" if reason else ""
        )


# --------------------------------------------------------------------------
# JSON 解析与格式校验
# --------------------------------------------------------------------------
class DecisionFormatError(ValueError):
    """模型响应不是合法决策时抛出（内部用，decide_for_run 会转成 DecisionResult）。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _strip_fence(text: str) -> tuple[str, bool]:
    """去掉**一整段** ```json ... ``` 围栏（提示词禁止围栏，但模型偶尔会加）。

    只处理“整段被单个围栏包住”这种情况；不做花括号猜取，避免把解释文字里的
    片段当成决策结果——那就是在猜模型的判断。
    """
    raw = (text or "").strip()
    if not raw.startswith("```"):
        return raw, False
    lines = raw.splitlines()
    if len(lines) < 3 or not lines[-1].strip().startswith("```"):
        return raw, False
    inner = "\n".join(lines[1:-1])
    return inner.strip(), True


def parse_decision(text: str) -> tuple[dict, dict]:
    """把模型输出解析成决策字典。

    返回 (decision_dict, meta)；失败抛 DecisionFormatError（带细分错误码）。
    meta 里记录是否剥过围栏、原始长度等，供落库与测试使用。
    """
    raw = (text or "").strip()
    meta: dict[str, Any] = {"raw_chars": len(raw), "fence_stripped": False}
    if not raw:
        raise DecisionFormatError(ERR_EMPTY, "模型返回内容为空，无法判断任务是否完成")

    body, stripped = _strip_fence(raw)
    meta["fence_stripped"] = stripped
    if not body:
        raise DecisionFormatError(ERR_EMPTY, "模型返回内容为空，无法判断任务是否完成")

    try:
        payload = json.loads(body)
    except (TypeError, ValueError) as exc:
        raise DecisionFormatError(ERR_NOT_JSON, f"模型返回的不是合法 JSON：{exc}") from exc

    if not isinstance(payload, dict):
        raise DecisionFormatError(ERR_NOT_OBJECT, "模型返回的 JSON 不是对象（应为 {...}）")

    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        raise DecisionFormatError(
            ERR_MISSING_FIELD, "模型返回的 JSON 缺少字段：" + "、".join(missing)
        )

    decision = payload.get("decision")
    if not isinstance(decision, str) or decision.strip() not in DECISION_VALUES:
        raise DecisionFormatError(
            ERR_BAD_DECISION,
            f"decision 取值非法（必须是 completed 或 needs_revision，实际为 {decision!r}）",
        )

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise DecisionFormatError(ERR_BAD_REASON, "reason 必须是非空字符串")

    evidence = payload.get("evidence")
    if not isinstance(evidence, list) or not all(isinstance(x, str) for x in evidence):
        raise DecisionFormatError(ERR_BAD_EVIDENCE, "evidence 必须是字符串数组")

    missing_req = payload.get("missing_requirements")
    if not isinstance(missing_req, list) or not all(isinstance(x, str) for x in missing_req):
        raise DecisionFormatError(ERR_BAD_MISSING, "missing_requirements 必须是字符串数组")

    confidence = payload.get("confidence")
    if not isinstance(confidence, str) or confidence.strip().lower() not in CONFIDENCE_VALUES:
        raise DecisionFormatError(
            ERR_BAD_CONFIDENCE, f"confidence 取值非法（必须是 high / medium / low，实际为 {confidence!r}）"
        )

    clean = {
        "decision": decision.strip(),
        "reason": reason.strip()[:500],
        "evidence": [x.strip()[:300] for x in evidence if x.strip()][:8],
        "missing_requirements": [x.strip()[:300] for x in missing_req if x.strip()][:8],
        "confidence": confidence.strip().lower(),
    }
    meta["extra_fields"] = sorted(set(payload) - set(REQUIRED_FIELDS))
    return clean, meta


def extract_result_json(stdout: str) -> str:
    """从 stdout 里取模型自己打印的 RESULT_JSON 行（取最后一条；不解析、不改写）。"""
    lines = [ln.strip() for ln in (stdout or "").replace("\r\n", "\n").splitlines()]
    for line in reversed(lines):
        if line.startswith(RESULT_JSON_MARK):
            return line[len(RESULT_JSON_MARK):].strip()[: prompts.DECISION_RESULT_JSON_MAX]
    return ""


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------
def decide_for_run(
    db: Session,
    *,
    run: ModelRun,
    experiment: Experiment,
    rules: list[dict],
    attempt: dict | None = None,
    adapter=None,
    data_files: list[dict] | None = None,
    rule_block: str = "",
    context_block: str = "",
) -> DecisionResult:
    """为一条执行记录调用「生成该代码的同一个模型」，判断任务是否完成。

    - attempt：runner 传进来的 attempts[i]（含 code/stdout/stderr/exit_code/…）；
      不传则取 run.attempts_json 的最后一条。
    - adapter：仅供测试注入固定响应；生产走 registry.build()，复用 A8 适配器与 API Key 配置。
    - data_files：本次执行工作目录里的实际文件清单（name/format/rows/cols），由 runner 传入。
    - 无论成功失败都返回 DecisionResult，不抛异常，不写数据库（落库由 runner 负责）。
    """
    attempts = list(run.attempts_json or [])
    if attempt is None:
        if not attempts:
            return _fail(
                DecisionResult(model_id=run.model_id, model_name=run.model_name or ""),
                ERROR_NO_CODE,
                "该模型没有执行记录，没有执行日志可以判断",
            )
        attempt = attempts[-1]

    code = str(attempt.get("code") or "")
    result = DecisionResult(
        model_id=run.model_id,
        model_name=run.model_name or run.model_id,
        decided_at=now_iso(),
    )
    if not code.strip():
        return _finish(
            _fail(result, ERROR_NO_CODE, "该模型没有生成可执行代码，没有执行日志可以判断"),
        )

    # 题目：文本 + 题目文件正文，和代码生成阶段用的是同一份解析结果。
    # 题目读不出来时**明确失败**，绝不拿空题目让模型判“已完成”。
    question = question_context.load_question_context(db, experiment)
    result.warnings = list(question.warnings)
    if not question.has_content:
        logger.warning(
            "决策前置检查失败：题目缺失 experiment=%s model=%s code=%s",
            experiment.experiment_id,
            run.model_id,
            question.error_code,
        )
        return _finish(
            _fail(
                result,
                question.error_code or question_context.ERR_QUESTION_MISSING,
                question.error_message or "本题没有可用的题目内容，无法判断任务是否完成",
            )
        )

    cfg = model_service.get(db, run.model_id)
    if cfg is None:
        return _finish(_fail(result, ERROR_UNCONFIGURED, f"模型 {run.model_id} 不在模型目录中"))
    if not cfg.enabled:
        return _finish(_fail(result, ERROR_UNCONFIGURED, f"模型 {cfg.name} 已被管理员停用"))

    result.provider = cfg.provider or ""
    api_key = settings.model_api_key(cfg.id)
    api_model = registry.api_model_for(cfg.id)
    base_url = registry.base_url_for(cfg.id, cfg.base_url)
    result.api_model = api_model

    # 测试注入 adapter 时跳过“配置是否完整”的前置检查（适配器已经构造好了）；
    # 生产链路必须先确认密钥/模型名/地址齐全，绝不发空请求。
    if adapter is None:
        if not api_key:
            return _finish(
                _fail(
                    result,
                    ERROR_UNCONFIGURED,
                    f"模型 {cfg.name} 未配置 API Key（请在 .env 中设置 {registry.env_key_name(cfg.id)}）",
                )
            )
        if not api_model:
            return _finish(
                _fail(
                    result,
                    ERROR_UNCONFIGURED,
                    f"模型 {cfg.name} 未配置 API 模型名（{registry.env_model_name(cfg.id)}）",
                )
            )
        if not base_url:
            return _finish(
                _fail(result, ERROR_UNCONFIGURED, f"模型 {cfg.name} 未配置 API 地址（{registry.env_prefix(cfg.id)}_BASE_URL）")
            )

    messages = build_messages_for(
        experiment=experiment,
        rules=rules,
        attempt=attempt,
        code=code,
        question=question,
        data_files=data_files,
        rule_block=rule_block,
        context_block=context_block,
    )

    if adapter is None:
        try:
            adapter = registry.build(cfg.id, base_url=cfg.base_url, api_key=api_key)
        except Exception as exc:  # pragma: no cover - 适配器构造失败属基础设施问题
            logger.exception("构造模型适配器失败 model=%s", cfg.id)
            return _finish(_fail(result, ERROR_UNKNOWN, f"无法初始化模型适配器：{exc}"))
        # 决策请求单独控制重试次数（默认 0 次）：一次判断不值得把 60s 超时叠加成好几分钟。
        try:
            adapter.max_retries = max(0, int(settings.decision_max_retries))
        except Exception:  # pragma: no cover
            pass

    try:
        llm = adapter.chat(
            LLMRequest(
                messages=messages,
                temperature=settings.decision_temperature,
                max_tokens=settings.decision_max_tokens,
                timeout=settings.decision_timeout_seconds,
                # 严格参数：请求里明确给的 temperature / max_tokens 优先于厂商默认值
                # （否则 Kimi 默认 temperature=1.0、豆包默认 max_tokens=8192 会把决策参数盖掉）
                strict_params=True,
            )
        )
    except Exception as exc:  # pragma: no cover - 适配器约定不抛异常，这里只兜底
        logger.exception("决策调用异常 model=%s", cfg.id)
        return _finish(_fail(result, ERROR_UNKNOWN, f"决策调用异常：{exc}"))

    result.latency_ms = int(getattr(llm, "latency_ms", 0) or 0)
    result.usage = dict(getattr(llm, "usage", None) or {})
    result.http_status = getattr(llm, "http_status", None)
    result.finish_reason = getattr(llm, "finish_reason", "") or ""
    # 验收修复 P2-4：本次调用实际使用的参数（含厂商强制覆盖）
    result.request_params = dict(getattr(llm, "request_params", None) or {})
    # 适配器的告警（例如厂商强制固定 temperature）也要留进决策记录
    result.warnings.extend(getattr(llm, "warnings", None) or [])
    text = getattr(llm, "text", "") or ""
    result.raw_text = _scrub(text or getattr(llm, "raw_text", "") or "", api_key)

    # ---------- 调用本身失败 ----------
    if not llm.ok:
        result.call_status = CALL_ERROR
        result.parse_status = PARSE_INVALID
        err_code = getattr(llm, "error_code", "") or ERROR_UNKNOWN
        detail = _scrub(getattr(llm, "error_message", "") or "", api_key)
        message = _call_error_message(cfg.name, err_code, detail)
        _fail(result, err_code, message)
        _record_call(db, experiment, run, result, messages, status="error")
        # 只有鉴权失败才动模型在线状态：超时/限流是临时问题
        model_service.mark_call_result(
            db, cfg.id, ok=False, offline=(err_code == "auth"),
            note=f"最近一次决策调用失败：{message[:120]}",
        )
        return _finish(result)

    if not text.strip():
        result.call_status = CALL_ERROR
        message = f"模型 {cfg.name} 决策响应内容为空（可能被内容安全策略拦截或输出被截断）"
        _fail(result, ERROR_NO_CONTENT, message)
        _record_call(db, experiment, run, result, messages, status="error")
        model_service.mark_call_result(db, cfg.id, ok=False, note=message[:120])
        return _finish(result)

    result.call_status = CALL_OK

    # ---------- 解析与校验 ----------
    try:
        payload, meta = parse_decision(text)
    except DecisionFormatError as exc:
        result.parse_status = PARSE_INVALID
        result.error_code = exc.code
        result.error_message = (
            f"模型 {cfg.name} 未返回合法的决策 JSON（{exc.message}）；"
            "本阶段不猜测模型判断，按“决策失败”记录"
        )
        result.ok = False
        _record_call(db, experiment, run, result, messages, status="error")
        logger.warning(
            "决策解析失败 experiment=%s model=%s code=%s raw=%s",
            experiment.experiment_id,
            run.model_id,
            exc.code,
            (text or "")[:200].replace("\n", " "),
        )
        return _finish(result)

    result.parse_status = PARSE_OK
    result.decision = payload["decision"]
    result.reason = payload["reason"]
    result.evidence = payload["evidence"]
    result.missing_requirements = payload["missing_requirements"]
    result.confidence = payload["confidence"]
    result.ok = True
    result.error_code = ""
    result.error_message = ""

    _record_call(db, experiment, run, result, messages, status="ok")
    model_service.mark_call_result(
        db, cfg.id, ok=True, latency_ms=result.latency_ms,
        note=f"最近一次决策调用成功：{result.decision}（{result.confidence}）",
    )
    logger.info(
        "决策完成 experiment=%s model=%s decision=%s confidence=%s %s ms token=%s",
        experiment.experiment_id,
        run.model_id,
        result.decision,
        result.confidence,
        result.latency_ms,
        result.usage.get("total_tokens"),
    )
    return _finish(result)


def build_messages_for(
    *,
    experiment: Experiment,
    rules: list[dict],
    attempt: dict,
    code: str,
    question: "question_context.QuestionContext | None" = None,
    data_files: list[dict] | None = None,
    rule_block: str = "",
    context_block: str = "",
) -> list[ChatMessage]:
    """按一条执行记录拼决策提示词（单独拆出来，方便测试断言"只含本模型的信息"）。

    question 必须传 load_question_context() 的结果（生产链路由 decide_for_run 传入）；
    不传时退化为只用 experiment.question_text，仅用于兼容旧调用与单元测试。
    """
    exec_status = str(attempt.get("status") or "")
    stdout = str(attempt.get("stdout") or "")
    stderr = str(attempt.get("stderr") or "")
    exit_code = attempt.get("exit_code")
    if question is None:
        question_text = experiment.question_text or ""
        question_doc = ""
        question_file = ""
    else:
        question_text = question.text
        question_doc = question.doc
        question_file = question.file_name
    return prompts.build_decision_messages(
        question_text=question_text,
        question_doc=question_doc,
        question_file=question_file,
        data_files=data_files,
        code=code,
        exec_status=exec_status or "未知",
        exit_code=exit_code if isinstance(exit_code, int) else None,
        duration_ms=attempt.get("exec_duration_ms") or attempt.get("duration_ms"),
        exec_mode=str(attempt.get("exec_mode") or ""),
        stdout=stdout,
        stderr=stderr,
        result_json=extract_result_json(stdout),
        timed_out=(exec_status == "timeout"),
        exec_error=str(attempt.get("error") or ""),
        rules=rules,
        rule_block=rule_block,
        context_block=context_block,
    )


# --------------------------------------------------------------------------
# 内部工具
# --------------------------------------------------------------------------
def _fail(result: DecisionResult, code: str, message: str) -> DecisionResult:
    result.ok = False
    result.error_code = code
    result.error_message = message
    return result


def _finish(result: DecisionResult) -> DecisionResult:
    if not result.decided_at:
        result.decided_at = now_iso()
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
    base = f"模型 {model_name} 的完成度判断调用失败（{labels.get(code, code or '未知错误')}）"
    if detail:
        base += f"｜服务端说明：{detail[:180]}"
    return base


def _record_call(
    db: Session,
    experiment: Experiment,
    run: ModelRun,
    result: DecisionResult,
    messages: list[ChatMessage],
    *,
    status: str,
) -> None:
    """写一条 model_calls（purpose=decide），与代码生成调用分开留痕。失败不影响主流程。"""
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
                purpose="decide",
                attempt_no=int((run.attempts_json or [{}])[-1].get("index") or 1),
                status=status,
                provider=result.provider,
                api_model=result.api_model,
                prompt_version=result.prompt_version,
                prompt_text=prompt_text[:MAX_STORE_TEXT],
                code="",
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
                temperature=param_float(result.request_params.get("temperature"), settings.decision_temperature),
                max_tokens=param_int(result.request_params.get("max_tokens"), settings.decision_max_tokens),
                top_p=param_float(result.request_params.get("top_p"), None),
                max_retries=param_int(result.request_params.get("max_retries"), None),
                params_json=dict(result.request_params or {}),
                request_id="",
                base_url=base_url,
            )
        )
        db.commit()
    except Exception:  # pragma: no cover - 留痕失败不能影响任务状态机
        db.rollback()
        logger.exception("写入决策调用记录失败 experiment=%s model=%s", experiment.experiment_id, run.model_id)
