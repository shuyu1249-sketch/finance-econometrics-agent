"""代码生成编排：任务 + 数据画像 + 规则 → 提示词 → 适配器 → 抽取 → 落库 → 统一结果。

这是 llm/ 层与数据库之间**唯一**的桥：
- llm/ 只负责"把 messages 发出去、把文本拿回来"，不碰 ORM；
- 本模块负责取模型配置、拼提示词、调适配器、抽代码、写 model_calls、回写模型状态。

两条硬约束：
1. **失败也返回 GeneratedCode（ok=False），不抛异常**——保证后台任务一定进入终止状态；
2. **不伪造结果**：只有真正通过语法检查的代码才会填进 code，文字说明绝不会被当成代码。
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
from app.services import code_extract, data_profile, file_service, model_service, question_context
from app.services.llm import prompts, registry
from app.services.llm.base import (
    ERROR_AUTH,
    ERROR_BAD_REQUEST,
    ERROR_BAD_RESPONSE,
    ERROR_NETWORK,
    ERROR_NO_CODE,
    ERROR_NO_CONTENT,
    ERROR_RATE_LIMIT,
    ERROR_SERVER,
    ERROR_TIMEOUT,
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

MAX_STORE_TEXT = 200_000   # 单次落库的原文上限，防止脏数据把库撑爆
MAX_LOG_TEXT = 600         # 日志里最多打这么多字符


@dataclass
class GeneratedCode:
    """模型调用模块对外返回的统一结构（第五节的“统一返回结构”）。"""

    model_id: str
    model_name: str = ""
    provider: str = ""
    api_model: str = ""
    ok: bool = False
    code: str = ""
    code_lines: int = 0
    explanation: str = ""
    raw_text: str = ""
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0
    finish_reason: str = ""
    http_status: int | None = None
    attempts: int = 0
    prompt_version: str = prompts.PROMPT_VERSION
    error_code: str = ""
    error_message: str = ""
    warnings: list[str] = field(default_factory=list)
    # 验收修复 P2-4：本次调用**实际使用**的采样参数（temperature / max_tokens / top_p / max_retries）
    request_params: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "provider": self.provider,
            "api_model": self.api_model,
            "ok": self.ok,
            "code": self.code,
            "code_lines": self.code_lines,
            "explanation": self.explanation,
            "raw_text": self.raw_text,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
            "finish_reason": self.finish_reason,
            "http_status": self.http_status,
            "attempts": self.attempts,
            "prompt_version": self.prompt_version,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "warnings": self.warnings,
        }

    def user_message(self) -> str:
        """给任务快照 / 步骤 message 用的一句中文说明（不含任何密钥）。"""
        name = self.model_name or self.model_id
        if not self.ok:
            return self.error_message or f"模型 {name} 调用失败"
        tokens = self.usage.get("total_tokens") if isinstance(self.usage, dict) else None
        extra = f"，{tokens} tokens" if tokens else ""
        return (
            f"已生成 Python 代码：{self.code_lines} 行，耗时 {self.latency_ms} ms{extra}"
            f"（api_model={self.api_model or '未配置'}）"
        )


# --------------------------------------------------------------------------
# 对外入口
# --------------------------------------------------------------------------
def generate_for_run(
    db: Session,
    *,
    run: ModelRun,
    experiment: Experiment,
    rules: list[dict],
    files_profile: list[dict] | None = None,
    rule_block: str = "",
    context_block: str = "",
) -> GeneratedCode:
    """为一个 ModelRun 真实调用一次大模型，生成 Python 代码。

    无论成功失败都返回 GeneratedCode；不抛异常。
    """
    cfg = model_service.get(db, run.model_id)
    result = GeneratedCode(
        model_id=run.model_id,
        model_name=(cfg.name if cfg else (run.model_name or run.model_id)),
        provider=(cfg.provider if cfg else ""),
    )

    if cfg is None:
        return _fail(result, ERROR_UNCONFIGURED, f"模型 {run.model_id} 不在模型目录中")
    if not cfg.enabled:
        return _fail(result, ERROR_UNCONFIGURED, f"模型 {cfg.name} 已被管理员停用")

    api_key = settings.model_api_key(cfg.id)
    api_model = registry.api_model_for(cfg.id)
    base_url = registry.base_url_for(cfg.id, cfg.base_url)
    result.api_model = api_model

    # 下面三种“没配好”的情况在真正发请求之前就返回，绝不发空请求
    if not api_key:
        return _fail(
            result,
            ERROR_UNCONFIGURED,
            f"模型 {cfg.name} 未配置 API Key（请在 .env 中设置 {registry.env_key_name(cfg.id)}）",
        )
    if not api_model:
        return _fail(
            result,
            ERROR_UNCONFIGURED,
            f"模型 {cfg.name} 未配置 API 模型名（请在 .env 中设置 {registry.env_model_name(cfg.id)}，"
            "豆包需要填写 Ark 推理接入点 ID，例如 ep-2024xxxx）",
        )
    if not base_url:
        return _fail(result, ERROR_UNCONFIGURED, f"模型 {cfg.name} 未配置 API 地址（{registry.env_prefix(cfg.id)}_BASE_URL）")

    if files_profile is None:
        files_profile = data_profile.profile_experiment_files(db, experiment)

    question = question_context.load_question_context(db, experiment)
    if not question.has_content:
        # 与决策阶段保持一致的判据：没有题目就不该生成“答案”，必须明确失败
        logger.warning(
            "代码生成前置检查失败：题目缺失 experiment=%s model=%s code=%s",
            experiment.experiment_id,
            run.model_id,
            question.error_code,
        )
        return _fail(
            result,
            question.error_code or question_context.ERR_QUESTION_MISSING,
            question.error_message or "本题没有可用的题目内容，无法生成分析代码",
        )

    messages = prompts.build_messages(
        question_text=question.text,
        question_doc=question.doc,
        files=files_profile,
        rules=rules,
        max_retries=(experiment.options_json or {}).get("max_retries"),
        rule_block=rule_block,
        context_block=context_block,
    )

    adapter = registry.build(cfg.id, base_url=cfg.base_url, api_key=api_key)
    llm = adapter.chat(
        LLMRequest(
            messages=messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.codegen_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )
    )

    result.raw_text = _raw_text_of(llm, api_key)
    result.usage = dict(llm.usage or {})
    result.latency_ms = int(llm.latency_ms or 0)
    result.finish_reason = llm.finish_reason or ""
    result.http_status = llm.http_status
    result.attempts = int(llm.attempts or 0)
    result.warnings = list(llm.warnings or [])
    result.request_params = dict(getattr(llm, "request_params", None) or {})

    # ---------- 调用本身失败 ----------
    if not llm.ok:
        message = _message_for(cfg.name, cfg.id, llm.error_code, llm.error_message, llm.attempts)
        _fail(result, llm.error_code or ERROR_UNKNOWN, message)
        _record(db, experiment, run, result, messages, status="error")
        # 鉴权失败才把模型状态置为 offline：超时/限流是临时问题，不改状态
        model_service.mark_call_result(
            db,
            cfg.id,
            ok=False,
            offline=(llm.error_code == ERROR_AUTH),
            note=f"最近一次调用失败：{result.error_message[:120]}",
        )
        _log_raw(cfg.name, result)
        return result

    # ---------- 调用成功，抽取代码 ----------
    extracted = code_extract.extract_python(llm.text)
    result.explanation = extracted.explanation
    result.warnings.extend(extracted.warnings)

    if not extracted.ok:
        result.ok = False
        result.code = extracted.code            # 仅用于落库排查，不写进 attempts
        result.code_lines = 0
        result.error_code = ERROR_NO_CODE
        result.error_message = f"模型 {cfg.name} 未返回可执行的 Python 代码：{extracted.error}"
        _record(db, experiment, run, result, messages, status="error")
        model_service.mark_call_result(
            db, cfg.id, ok=False, note=f"最近一次调用未返回有效代码：{extracted.error[:120]}"
        )
        _log_raw(cfg.name, result)
        return result

    result.ok = True
    result.code = extracted.code
    result.code_lines = extracted.code_lines
    if llm.truncated:
        result.warnings.append("输出可能因 max_tokens 被截断，请检查代码完整性")

    _record(db, experiment, run, result, messages, status="ok")
    model_service.mark_call_result(
        db,
        cfg.id,
        ok=True,
        latency_ms=result.latency_ms,
        note=f"最近一次调用成功（{result.code_lines} 行代码，{result.latency_ms} ms）",
    )
    logger.info(
        "模型 %s 生成代码成功：%s 行，%s ms，tokens=%s",
        cfg.id,
        result.code_lines,
        result.latency_ms,
        result.usage.get("total_tokens"),
    )
    return result


# --------------------------------------------------------------------------
# 内部工具
# --------------------------------------------------------------------------
def _fail(result: GeneratedCode, code: str, message: str) -> GeneratedCode:
    result.ok = False
    result.error_code = code
    result.error_message = message
    return result


def _question_doc(db: Session, experiment: Experiment) -> str:
    """题目附件（PDF/DOCX/TXT）在上传时已抽出正文，取前 4000 字。

    实际解析统一放在 question_context（决策阶段也用同一份），这里只是兼容旧调用。
    """
    return question_context.load_question_context(db, experiment).doc


def _raw_text_of(llm, api_key: str) -> str:
    """优先存原始 JSON（便于排查格式异常），其次存失败响应原文，最后存文本。"""
    if llm.raw is not None:
        try:
            text = json.dumps(llm.raw, ensure_ascii=False)
        except (TypeError, ValueError):
            text = llm.text or ""
    elif getattr(llm, "raw_text", ""):
        text = llm.raw_text
    else:
        text = llm.text or ""
    if not text:
        text = llm.error_message or ""
    return _scrub(text, api_key)[:MAX_STORE_TEXT]


def _scrub(text: str, api_key: str) -> str:
    """统一脱敏入口（P2-3）：API Key / Bearer / ak- org- proj- ep- sk- 标识一律替换。"""
    if not text:
        return ""
    return redact.redact_secrets(text, extra=[api_key] if api_key else [])


def _log_raw(model_name: str, result: GeneratedCode) -> None:
    """把失败原文的前几百字打进日志（已脱敏），方便当场定位。"""
    snippet = (result.raw_text or "").replace("\n", " ")[:MAX_LOG_TEXT]
    logger.warning(
        "模型 %s 未产出可用代码（%s）：%s | 原文节选：%s",
        model_name,
        result.error_code,
        result.error_message,
        snippet,
    )


def _message_for(model_name: str, model_id: str, code: str, detail: str, attempts: int) -> str:
    """把错误码翻译成用户能看懂、且能指导下一步操作的中文。"""
    prefix = registry.env_prefix(model_id)
    detail = (detail or "").strip()
    # 适配器已经写过一段中文说明，这里只取它后面的“服务端说明”，避免同一句话出现两遍
    if "｜服务端说明：" in detail:
        detail = detail.split("｜服务端说明：", 1)[1].strip()
    if code == ERROR_AUTH:
        base = f"模型 {model_name} 鉴权失败（API Key 无效、过期或无权访问该模型），请检查 .env 中的 {prefix}_API_KEY"
    elif code == ERROR_RATE_LIMIT:
        base = f"模型 {model_name} 被限流（已尝试 {attempts or 1} 次），请稍后再试"
    elif code == ERROR_TIMEOUT:
        base = f"模型 {model_name} 调用超时（超过 {settings.llm_timeout_seconds} 秒）"
    elif code == ERROR_NETWORK:
        base = f"无法连接模型 {model_name} 的服务（网络不可达或 API 地址不可用）"
    elif code == ERROR_SERVER:
        base = f"模型 {model_name} 服务端错误（HTTP 5xx），可稍后重试"
    elif code == ERROR_BAD_REQUEST:
        base = (
            f"模型 {model_name} 拒绝了本次请求，常见原因是 API 模型名填错，"
            f"请检查 .env 中的 {prefix}_MODEL"
        )
    elif code == ERROR_BAD_RESPONSE:
        base = f"模型 {model_name} 返回格式异常（不是合法的对话响应）"
    elif code == ERROR_NO_CONTENT:
        base = f"模型 {model_name} 返回内容为空（可能被内容安全策略拦截）"
    elif code == ERROR_UNCONFIGURED:
        base = f"模型 {model_name} 未配置完成"
    else:
        base = f"模型 {model_name} 调用失败"
    if detail:
        base += f"｜服务端说明：{detail[:180]}"
    return base


def _record(
    db: Session,
    experiment: Experiment,
    run: ModelRun,
    result: GeneratedCode,
    messages: list[ChatMessage],
    *,
    status: str,
) -> None:
    """写一条模型调用记录（失败也不影响主流程）。"""
    try:
        prompt_text = json.dumps([m.as_dict() for m in messages], ensure_ascii=False)
    except (TypeError, ValueError):  # pragma: no cover - 理论上不会发生
        prompt_text = ""

    # A14：记录本次提示词的哈希与字符数（内容本身已在下文落库），便于以后核对“当时用的是哪一版”
    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8", "replace")).hexdigest()
    # A14：服务地址只保留 scheme://host[:port]/path，去掉 userinfo 与 query（可能含签名参数）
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
    except Exception:  # noqa: BLE001 —— 取地址失败不影响记录
        base_url = ""

    try:
        db.add(
            ModelCall(
                experiment_id=experiment.experiment_id,
                model_id=run.model_id,
                purpose="generate_code",
                attempt_no=1,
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
                # A14 新增字段：调用参数与提示词指纹（都不含密钥）
                prompt_hash=prompt_hash,
                prompt_chars=len(prompt_text),
                # 验收修复 P2-4：记录该次调用**实际**使用的参数（含厂商强制覆盖后的值）
                temperature=param_float(result.request_params.get("temperature"), settings.llm_temperature),
                max_tokens=param_int(result.request_params.get("max_tokens"), settings.codegen_max_tokens),
                top_p=param_float(result.request_params.get("top_p"), None),
                max_retries=param_int(result.request_params.get("max_retries"), None),
                params_json=dict(result.request_params or {}),
                request_id="",
                base_url=base_url,
            )
        )
        db.commit()
    except Exception:  # pragma: no cover - 落库失败不能影响任务状态机
        db.rollback()
        logger.exception("写入模型调用记录失败 experiment=%s model=%s", experiment.experiment_id, run.model_id)
