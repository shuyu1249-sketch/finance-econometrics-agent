"""模型适配层：公共数据结构 + 抽象基类。

三条硬约束（改这个文件前请先看）：
1. 本模块及 llm/ 下的其他模块**不 import 数据库、不 import FastAPI**。
   适配层只做一件事：把 messages 发出去，把文本拿回来。
   提示词拼装、数据画像、结果落库都在 app/services/codegen_service.py。
2. 失败一律用 LLMResult(ok=False, error_code=...) 返回，**不往外抛异常**，
   保证后台任务一定会进入终止状态，不会永远停在 running。
3. 错误信息里绝不允许出现 API Key（脱敏在 openai_compat 里统一做）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------
# 错误码：第二阶段对外只暴露这一套，文案在 codegen_service 里映射成中文
# --------------------------------------------------------------------------
ERROR_UNCONFIGURED = "unconfigured"      # 没有密钥 / 没有地址 / 没有模型名
ERROR_AUTH = "auth"                      # 401 / 403，密钥无效或过期
ERROR_RATE_LIMIT = "rate_limit"          # 429
ERROR_TIMEOUT = "timeout"                # 读超时
ERROR_NETWORK = "network"                # 连不上（DNS / 代理 / 断网）
ERROR_SERVER = "server"                  # 5xx
ERROR_BAD_REQUEST = "bad_request"        # 400 / 404 / 422，请求本身有问题
ERROR_BAD_RESPONSE = "bad_response"      # 不是 JSON / 没有 choices
ERROR_NO_CONTENT = "no_content"          # content 为空
ERROR_NO_CODE = "no_code"                # 有文字，但抽不出可执行 Python
ERROR_UNKNOWN = "unknown"                # 兜底

# 只有这几类值得重试：它们通常是暂时的
RETRYABLE_CODES = frozenset({ERROR_RATE_LIMIT, ERROR_SERVER, ERROR_TIMEOUT, ERROR_NETWORK})

ERROR_LABELS = {
    ERROR_UNCONFIGURED: "未配置",
    ERROR_AUTH: "鉴权失败",
    ERROR_RATE_LIMIT: "被限流",
    ERROR_TIMEOUT: "调用超时",
    ERROR_NETWORK: "网络不可达",
    ERROR_SERVER: "服务端错误",
    ERROR_BAD_REQUEST: "请求被拒绝",
    ERROR_BAD_RESPONSE: "返回格式异常",
    ERROR_NO_CONTENT: "返回内容为空",
    ERROR_NO_CODE: "未返回可执行代码",
    ERROR_UNKNOWN: "未知错误",
}


@dataclass
class ChatMessage:
    """一条对话消息。role 只允许 system / user / assistant。"""

    role: str
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMRequest:
    messages: list[ChatMessage]
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout: int = 90
    extra: dict[str, Any] = field(default_factory=dict)
    # True 表示「请求里给的 temperature / max_tokens 是硬要求，优先级高于厂商默认值」。
    # 决策请求用 True（要 0.0 温度、短预算）；代码生成用 False（保留厂商默认，
    # 例如豆包 Seed 的深度思考需要更大的 max_tokens 才不会正文为空）。
    strict_params: bool = False


@dataclass
class LLMResult:
    """一次调用的结果。无论成功失败都返回这个对象，调用方不需要 try/except。"""

    ok: bool
    text: str = ""
    api_model: str = ""
    http_status: int | None = None
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    attempts: int = 0
    retry_after: float | None = None
    raw: dict[str, Any] | None = None
    # 非 JSON / 结构异常的响应原文（例如厂商返回了一段 HTML 502），
    # 只用于排查与落库，绝不参与代码抽取
    raw_text: str = ""
    error_code: str = ""
    error_message: str = ""
    warnings: list[str] = field(default_factory=list)
    # 本次调用**实际使用**的请求参数（temperature / max_tokens / top_p / max_retries …），
    # 由适配器在发请求时填入，供 A14 运行记录追溯（验收修复 P2-4，永不含密钥）
    request_params: dict[str, Any] = field(default_factory=dict)

    @property
    def truncated(self) -> bool:
        """输出被 max_tokens 截断（代码通常就不完整了）。"""
        return (self.finish_reason or "").lower() == "length"

    @property
    def label(self) -> str:
        return ERROR_LABELS.get(self.error_code, self.error_code or "成功")


def fail(
    code: str,
    message: str,
    *,
    http_status: int | None = None,
    retry_after: float | None = None,
    raw_text: str = "",
) -> LLMResult:
    """构造一个失败结果。所有适配器都用它，保证字段齐全。"""
    return LLMResult(
        ok=False,
        http_status=http_status,
        retry_after=retry_after,
        error_code=code,
        error_message=message,
        raw_text=raw_text or "",
    )


def param_float(value: Any, default: float | None = None) -> float | None:
    """把参数值转成 float（None/非法值返回 default），供 A14 记录实际调用参数。"""
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def param_int(value: Any, default: int | None = None) -> int | None:
    """把参数值转成 int（None/非法值返回 default）。"""
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class LLMError(Exception):
    """适配器内部主动中止时用（例如缺少模型名），会被 chat() 转成 LLMResult。"""

    def __init__(self, code: str, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


class BaseAdapter(ABC):
    """所有模型适配器的基类。

    新增一家模型只需要：
    1. 继承本类（或继承 OpenAICompatAdapter）并给出 provider_id / env_prefix / 默认值；
    2. 在 registry.py 里 register("模型ID", 类)。
    runner / prompts / codegen_service 一行都不用改。
    """

    provider_id: str = "generic"
    # 环境变量前缀，例如 DOUBAO → DOUBAO_API_KEY / DOUBAO_BASE_URL / DOUBAO_MODEL
    env_prefix: str = ""
    # 该家厂商的默认 API 模型名；留空表示“必须由环境变量指定”
    default_api_model: str = ""
    # 该家厂商的默认接口地址
    default_base_url: str = ""
    # 该家厂商要求的固定 temperature；None 表示沿用全局 LLM_TEMPERATURE
    # （例如 Kimi 的 k3 系列只接受 temperature=1，传 0.2 会被 400 拒绝）
    default_temperature: float | None = None
    # 该家厂商要求的最小输出预算；None 表示沿用全局 LLM_MAX_TOKENS
    # （例如豆包 Seed 系列带“深度思考”，思考 token 与正文共用 max_tokens，
    #   4096 会被思考过程吃光，正文为空、finish_reason=length）
    default_max_tokens: int | None = None

    def __init__(
        self,
        *,
        model_id: str,
        api_model: str,
        base_url: str,
        api_key: str,
        timeout: int = 90,
        max_retries: int = 2,
        backoff: float = 1.5,
    ) -> None:
        self.model_id = model_id
        self.api_model = api_model
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key
        self.timeout = int(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff = max(0.0, float(backoff))

    @abstractmethod
    def chat(self, request: LLMRequest) -> LLMResult:
        """发送一次对话请求，返回 LLMResult（不抛异常）。"""

    def resolve_params(self, request: LLMRequest) -> dict:
        """本次请求实际使用的参数快照（供 A14 追溯，不含密钥）。

        OpenAI 兼容适配器会覆盖它，把厂商强制约束（如 Kimi temperature=1、
        豆包 Seed 的 max_tokens 预算）算进去；桩/自定义适配器至少记下请求值。
        """
        extra = request.extra if isinstance(request.extra, dict) else {}
        return {
            "temperature": float(request.temperature),
            "max_tokens": int(request.max_tokens),
            "top_p": extra.get("top_p"),
            "max_retries": int(getattr(self, "max_retries", 0)),
            "strict_params": bool(request.strict_params),
            "timeout_seconds": int(request.timeout or getattr(self, "timeout", 0) or 0),
            "api_model": getattr(self, "api_model", ""),
        }
