"""OpenAI 兼容协议适配器（/chat/completions）。

豆包 Ark、Kimi(Moonshot)、DeepSeek、通义千问(兼容模式) 四家都是同一套协议，
差别只在 base_url、model 名和少量默认参数，所以共用这一份实现。

本文件负责：
- 组请求体（model / messages / temperature / max_tokens）；
- 超时控制（httpx）；
- **传输层重试**：429 / 5xx / 超时 / 网络不可达才重试，401/403/400 绝不重试；
- 把 HTTP 状态与异常翻译成统一错误码；
- 解析 choices[0].message.content，并做 Key 脱敏。

注意：这里的重试与“代码错误后让模型改代码（最多 3 次）”完全无关，
后者属于第四阶段的决策循环，本文件不涉及。
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any

import httpx

from app.services.llm.base import (
    ERROR_AUTH,
    ERROR_BAD_REQUEST,
    ERROR_BAD_RESPONSE,
    ERROR_NETWORK,
    ERROR_NO_CONTENT,
    ERROR_RATE_LIMIT,
    ERROR_SERVER,
    ERROR_TIMEOUT,
    ERROR_UNKNOWN,
    RETRYABLE_CODES,
    BaseAdapter,
    LLMError,
    LLMRequest,
    LLMResult,
    fail,
)

logger = logging.getLogger(__name__)

MASK = "****"
_MAX_BACKOFF = 15.0
_MAX_RETRY_AFTER = 30.0
MAX_KEEP_BODY = 4000          # 失败响应原文的保留上限（排查用）
_CONNECT_TIMEOUT = 10.0
_WRITE_TIMEOUT = 30.0
_REASON_LABELS = {
    ERROR_AUTH: "鉴权失败",
    ERROR_RATE_LIMIT: "被限流",
    ERROR_TIMEOUT: "调用超时",
    ERROR_NETWORK: "网络不可达",
    ERROR_SERVER: "服务端错误",
    ERROR_BAD_REQUEST: "请求被拒绝",
    ERROR_BAD_RESPONSE: "返回格式异常",
    ERROR_NO_CONTENT: "返回内容为空",
    ERROR_UNKNOWN: "调用异常",
}


class OpenAICompatAdapter(BaseAdapter):
    """一份实现覆盖所有 OpenAI 兼容接口。"""

    # 允许子类追加固定请求参数（例如某些厂商要求额外的 header 或参数）
    extra_payload: dict[str, Any] = {}

    def __init__(self, *args: Any, client: httpx.Client | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # 仅测试时注入（httpx.MockTransport），生产为 None，每次调用自建客户端
        self._injected_client = client

    # ---------------- 对外入口 ----------------
    def chat(self, request: LLMRequest) -> LLMResult:
        started = time.time()
        max_attempts = 1 + self.max_retries
        attempt = 0
        result = fail(ERROR_UNKNOWN, "未发起调用")
        # 本次调用实际使用的参数（验收修复 P2-4）：重试次数、采样参数一次算清
        params = self.resolve_params(request)
        params["max_attempts"] = max_attempts

        while attempt < max_attempts:
            attempt += 1
            result = self._attempt(request, attempt)
            result.latency_ms = int((time.time() - started) * 1000)
            result.attempts = attempt
            result.api_model = result.api_model or self.api_model
            result.request_params = dict(params, attempts_used=attempt)

            if result.ok:
                return result
            if result.error_code not in RETRYABLE_CODES or attempt >= max_attempts:
                return result

            wait = self._wait_seconds(attempt, result)
            logger.warning(
                "模型 %s 第 %s/%s 次调用失败（%s），%.1fs 后重试",
                self.model_id,
                attempt,
                max_attempts,
                result.error_code,
                wait,
            )
            time.sleep(wait)

        result.request_params = dict(params, attempts_used=attempt)
        return result

    # ---------------- 参数解析 ----------------
    def _resolve_params(self, request: LLMRequest) -> tuple[float, int, str]:
        """返回本次请求真正会发出去的 (temperature, max_tokens, 警告)。"""
        locked = getattr(self, "default_temperature", None)
        if request.strict_params:
            # 决策等“参数有明确要求”的请求：请求值优先。
            # 唯一的例外是厂商强制固定的温度（例如 Kimi k3 只接受 1.0，传 0.0 会 400），
            # 这种情况下用厂商值，并在 warnings 里说明，绝不静默改参数。
            if locked is not None:
                return locked, request.max_tokens or (getattr(self, "default_max_tokens", None) or 4096), (
                    f"{self.provider_id} 要求 temperature 固定为 {locked}，"
                    f"本次请求的 temperature={request.temperature} 被厂商约束覆盖"
                )
            return request.temperature, request.max_tokens or (getattr(self, "default_max_tokens", None) or 4096), ""
        temperature = locked if locked is not None else request.temperature
        # 输出预算：适配器声明了最小预算就用它（思考型模型），否则用请求/全局配置
        max_tokens = getattr(self, "default_max_tokens", None) or request.max_tokens
        return temperature, max_tokens, ""

    def resolve_params(self, request: LLMRequest) -> dict:
        """对外暴露的“实际参数快照”（不含任何密钥），供 A14 落库。"""
        temperature, max_tokens, warning = self._resolve_params(request)
        extra = request.extra if isinstance(request.extra, dict) else {}
        params = {
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "top_p": extra.get("top_p"),
            "max_retries": int(self.max_retries),
            "strict_params": bool(request.strict_params),
            "timeout_seconds": int(request.timeout or self.timeout),
            "api_model": self.api_model,
        }
        if warning:
            params["temperature_note"] = warning
        return params

    # ---------------- 单次尝试 ----------------
    def _attempt(self, request: LLMRequest, attempt: int) -> LLMResult:
        temperature, max_tokens, temp_warning = self._resolve_params(request)

        payload = {
            "model": self.api_model,
            "messages": [m.as_dict() for m in request.messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if self.extra_payload:
            payload.update(self.extra_payload)
        if request.extra:
            payload.update(request.extra)

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(
            connect=_CONNECT_TIMEOUT,
            read=float(request.timeout or self.timeout),
            write=_WRITE_TIMEOUT,
            pool=_CONNECT_TIMEOUT,
        )

        try:
            if self._injected_client is not None:
                response = self._injected_client.post(url, json=payload, headers=headers, timeout=timeout)
            else:
                with httpx.Client(timeout=timeout) as client:
                    response = client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException:
            return fail(ERROR_TIMEOUT, f"调用超时（超过 {request.timeout or self.timeout} 秒）")
        except httpx.HTTPError as exc:
            return fail(ERROR_NETWORK, f"无法连接模型服务（{type(exc).__name__}）")
        except LLMError as exc:
            return fail(exc.code, exc.message, http_status=exc.http_status)
        except Exception as exc:  # 兜底：绝不把异常抛给后台任务
            logger.exception("模型 %s 调用出现未预期异常", self.model_id)
            return fail(ERROR_UNKNOWN, f"调用异常（{type(exc).__name__}）")

        result = self._parse(response, attempt)
        if temp_warning and getattr(result, "ok", False):
            # 参数被厂商约束覆盖时必须留痕，绝不静默改参数
            result.warnings.append(temp_warning)
        return result

    # ---------------- 响应解析 ----------------
    def _parse(self, response: httpx.Response, attempt: int) -> LLMResult:
        status = response.status_code
        body_text = self._safe_text(response)
        # 失败时把响应原文留下来（已脱敏、限长），否则“原文已留存”只是一句空话
        kept = self._sanitize(body_text)[:MAX_KEEP_BODY]

        if status == 200:
            return self._parse_ok(response, body_text)

        detail = self._detail_of(body_text)
        if status in (401, 403):
            # 保留服务端说明（已脱敏、限长），否则“Key 无效”和“无权访问该接入点”分不清
            return fail(
                ERROR_AUTH,
                f"鉴权失败（HTTP {status}），请检查 API Key 是否有效或已过期"
                f"{('｜服务端说明：' + detail) if detail else ''}",
                http_status=status,
                raw_text=kept,
            )
        if status == 429:
            return fail(
                ERROR_RATE_LIMIT,
                f"被限流（HTTP 429）{('：' + detail) if detail else ''}",
                http_status=status,
                retry_after=self._retry_after(response),
                raw_text=kept,
            )
        if status >= 500:
            return fail(
                ERROR_SERVER,
                f"模型服务端错误（HTTP {status}）{('：' + detail) if detail else ''}",
                http_status=status,
                raw_text=kept,
            )
        if status in (400, 404, 422):
            return fail(
                ERROR_BAD_REQUEST,
                f"请求被拒绝（HTTP {status}）{('：' + detail) if detail else ''}",
                http_status=status,
                raw_text=kept,
            )
        return fail(
            ERROR_UNKNOWN,
            f"未预期的 HTTP 状态 {status}{('：' + detail) if detail else ''}",
            http_status=status,
            raw_text=kept,
        )

    def _parse_ok(self, response: httpx.Response, body_text: str) -> LLMResult:
        kept = self._sanitize(body_text)[:MAX_KEEP_BODY]
        try:
            data = response.json()
        except (ValueError, json.JSONDecodeError):
            return fail(ERROR_BAD_RESPONSE, "返回内容不是合法 JSON（原文已留存）",
                        http_status=200, raw_text=kept)

        if not isinstance(data, dict):
            return fail(ERROR_BAD_RESPONSE, "返回结构不是 JSON 对象（原文已留存）",
                        http_status=200, raw_text=kept)

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return fail(ERROR_BAD_RESPONSE, "返回中没有 choices 字段（原文已留存）",
                        http_status=200, raw_text=kept)

        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        content = message.get("content")

        # 少数厂商把 content 返回成分段数组
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        text = (content or "").strip() if isinstance(content, str) else ""

        usage = self._usage_of(data)
        finish = str(first.get("finish_reason") or data.get("finish_reason") or "")

        if not text:
            return LLMResult(
                ok=False,
                http_status=200,
                finish_reason=finish,
                usage=usage,
                raw=data,
                error_code=ERROR_NO_CONTENT,
                error_message="模型返回内容为空（可能被内容策略拦截，原文已留存）",
            )

        result = LLMResult(
            ok=True,
            text=text,
            http_status=200,
            finish_reason=finish,
            usage=usage,
            raw=data,
        )
        if result.truncated:
            result.warnings.append("输出被 max_tokens 截断（finish_reason=length），代码可能不完整")
        return result

    # ---------------- 小工具 ----------------
    def _safe_text(self, response: httpx.Response) -> str:
        try:
            return response.text or ""
        except Exception:  # pragma: no cover - 极端编码问题
            return ""

    def _detail_of(self, body: str) -> str:
        """从错误响应里挖出可读的 message，并脱敏、限长。"""
        if not body:
            return ""
        detail = ""
        try:
            data = json.loads(body)
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    detail = str(err.get("message") or err.get("code") or "")
                elif isinstance(err, str):
                    detail = err
                if not detail:
                    detail = str(data.get("message") or data.get("detail") or "")
        except (ValueError, TypeError):
            detail = body
        return self._sanitize(detail)[:200]

    def _sanitize(self, text: str) -> str:
        """把 Key 从任何要落库/记日志的文本里抹掉。"""
        if not text:
            return ""
        out = text
        if self.api_key:
            out = out.replace(self.api_key, MASK)
        out = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}", r"\1" + MASK, out)
        out = re.sub(r"(?i)(api[_-]?key\"?\s*[:=]\s*\"?)[A-Za-z0-9._\-]{8,}", r"\1" + MASK, out)
        return out

    def _retry_after(self, response: httpx.Response) -> float | None:
        raw = response.headers.get("retry-after")
        if not raw:
            return None
        try:
            value = float(raw.strip())
        except (TypeError, ValueError):
            return None
        if value < 0:
            return None
        return min(value, _MAX_RETRY_AFTER)

    def _wait_seconds(self, attempt: int, result: LLMResult) -> float:
        if result.retry_after is not None:
            return min(result.retry_after, _MAX_RETRY_AFTER)
        base = self.backoff * (2 ** (attempt - 1))
        jitter = random.uniform(0, self.backoff)  # noqa: S311 - 只为打散并发，不用于安全场景
        return min(base + jitter, _MAX_BACKOFF)

    def _usage_of(self, data: dict[str, Any]) -> dict[str, int]:
        raw = data.get("usage")
        if not isinstance(raw, dict):
            return {}
        usage: dict[str, int] = {}
        for source, target in (
            ("prompt_tokens", "prompt_tokens"),
            ("completion_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
        ):
            value = raw.get(source)
            if isinstance(value, (int, float)):
                usage[target] = int(value)
        return usage


def reason_label(code: str) -> str:
    return _REASON_LABELS.get(code, code or "成功")
