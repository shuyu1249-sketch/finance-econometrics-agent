"""模型注册表：模型 ID → 适配器。

四家预置模型各是一个很薄的子类，只声明三件事：
- provider_id：写进数据库的 provider 字段，用于展示；
- env_prefix：环境变量前缀（DOUBAO_API_KEY / DOUBAO_BASE_URL / DOUBAO_MODEL）；
- 默认 API 模型名与默认接口地址。

新增一家模型（例如 later 的“智谱”）只需要：
    class ZhipuAdapter(OpenAICompatAdapter):
        provider_id = "zhipu"
        env_prefix = "ZHIPU"
        default_api_model = "glm-4"
        default_base_url = "https://open.bigmodel.cn/api/paas/v4"
    register("zhipu", ZhipuAdapter)
再在 .env 里加 ZHIPU_API_KEY，即可被用户选中；
runner.py / prompts.py / codegen_service.py 一行都不用改。

未注册的模型 ID 会回落到“通用 OpenAI 兼容适配器”，
只要 .env 里给了 <ID>_API_KEY 与 <ID>_BASE_URL 就能用。
"""

from __future__ import annotations

import logging
from typing import Type

from app.config import settings
from app.services.llm.base import BaseAdapter, ChatMessage, LLMRequest, LLMResult
from app.services.llm.openai_compat import OpenAICompatAdapter
from app.utils import redact

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# 四家预置适配器
# --------------------------------------------------------------------------
class DoubaoAdapter(OpenAICompatAdapter):
    provider_id = "doubao"
    env_prefix = "DOUBAO"
    # Ark 的 model 必须是推理接入点 ID（ep-xxxx）或具体模型 ID，
    # 没有通用默认值，所以留空：未配置时由 codegen_service 明确报错。
    default_api_model = ""
    default_base_url = "https://ark.cn-beijing.volces.com/api/v3"
    # Seed 2.x 默认开启“深度思考”，思考 token 与正文共用 max_tokens。
    # 实测 4096 全部被思考吃掉 -> content 为空、finish_reason=length。
    # 代码生成不需要长思考，这里关掉思考并把预算抬到 8192。
    default_max_tokens = 8192
    extra_payload = {"thinking": {"type": "disabled"}}


class KimiAdapter(OpenAICompatAdapter):
    provider_id = "kimi"
    env_prefix = "KIMI"
    # 新账号（sk-ms- 形态）只开放 k3 系列，moonshot-v1-8k 会 404
    default_api_model = "kimi-k3"
    default_base_url = "https://api.moonshot.cn/v1"
    # k3 系列只接受 temperature=1，传 0.2 会被 400「invalid temperature」拒绝
    default_temperature = 1.0


class DeepSeekAdapter(OpenAICompatAdapter):
    provider_id = "deepseek"
    env_prefix = "DEEPSEEK"
    default_api_model = "deepseek-chat"
    default_base_url = "https://api.deepseek.com/v1"


class QwenAdapter(OpenAICompatAdapter):
    provider_id = "qwen"
    env_prefix = "QWEN"
    default_api_model = "qwen-max"
    default_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class FakeAdapter(BaseAdapter):
    """仅测试用假适配器：不联网、不消耗额度。

    只有 .env 里 LLM_FAKE=true 时才会被注册（生产必须保持 false）。
    通过 LLM_FAKE_MODE 模拟各种异常，用来验证错误处理链路：
    ok / auth / rate_limit / timeout / bad_response / no_code

    A10 起同一适配器还要接“决策”请求：靠 system 提示词里的标识区分，
    行为由 LLM_FAKE_DECISION 决定：
    completed / needs_revision / bad_json / missing_field / empty / fail
    """

    provider_id = "fake"
    env_prefix = "FAKE"
    default_api_model = "fake-codegen-v1"
    default_base_url = "http://127.0.0.1:1/fake"

    SAMPLE_CODE = '''import json
import pandas as pd

df = pd.read_csv("capm_monthly.csv")
df = df.dropna()
result = {"rows": int(len(df)), "columns": list(df.columns)}
print("RESULT_JSON: " + json.dumps(result, ensure_ascii=False))
'''

    DECISION_MARK = "任务完成判断器"

    DECISION_COMPLETED = {
        "decision": "completed",
        "reason": "假适配器：代码正常结束且输出了结果",
        "evidence": ["exit_code=0", "stdout 里有 RESULT_JSON"],
        "missing_requirements": [],
        "confidence": "high",
    }
    DECISION_REVISE = {
        "decision": "needs_revision",
        "reason": "假适配器：输出里没有题目要求的关键检验结果",
        "evidence": ["exit_code=0", "stdout 只有数据行数"],
        "missing_requirements": ["尚未给出 beta 的 t 检验结果"],
        "confidence": "medium",
    }

    def _is_decision(self, request: LLMRequest) -> bool:
        return any(
            m.role == "system" and self.DECISION_MARK in (m.content or "") for m in request.messages
        )

    def _decision_result(self) -> LLMResult:
        import json

        mode = (settings.llm_fake_decision or "completed").strip().lower()
        if mode == "fail":
            return LLMResult(ok=False, error_code="server", error_message="决策调用失败（HTTP 500，假适配器）")
        if mode == "empty":
            return LLMResult(ok=True, text="", finish_reason="stop")
        if mode == "bad_json":
            return LLMResult(ok=True, text="我觉得这次跑得差不多了吧。", finish_reason="stop")
        if mode == "missing_field":
            payload = {"decision": "completed", "reason": "假适配器：只给了两个字段"}
        elif mode == "needs_revision":
            payload = self.DECISION_REVISE
        else:
            payload = self.DECISION_COMPLETED
        return LLMResult(
            ok=True,
            text=json.dumps(payload, ensure_ascii=False),
            finish_reason="stop",
            usage={"prompt_tokens": 1500, "completion_tokens": 90, "total_tokens": 1590},
        )

    def chat(self, request: LLMRequest) -> LLMResult:
        import time

        started = time.time()
        mode = (settings.llm_fake_mode or "ok").strip().lower()

        if mode == "auth":
            result = LLMResult(ok=False, error_code="auth", error_message="鉴权失败（HTTP 401），请检查 API Key")
        elif mode == "rate_limit":
            result = LLMResult(ok=False, error_code="rate_limit", error_message="被限流（HTTP 429）", retry_after=0.01)
        elif mode == "timeout":
            result = LLMResult(ok=False, error_code="timeout", error_message=f"调用超时（超过 {self.timeout} 秒）")
        elif mode == "bad_response":
            result = LLMResult(ok=False, error_code="bad_response", error_message="返回中没有 choices 字段（原文已留存）")
        elif mode == "no_code":
            result = LLMResult(ok=True, text="抱歉，我无法完成这个任务。", finish_reason="stop")
        elif self._is_decision(request):
            result = self._decision_result()
        else:
            result = LLMResult(
                ok=True,
                text="下面是分析代码：\n\n```python\n" + self.SAMPLE_CODE + "```\n",
                finish_reason="stop",
                usage={"prompt_tokens": 1200, "completion_tokens": 180, "total_tokens": 1380},
            )
            result.raw = {"fake": True}

        result.latency_ms = int((time.time() - started) * 1000)
        result.attempts = 1
        result.api_model = self.api_model
        return result


# --------------------------------------------------------------------------
# 注册与构造
# --------------------------------------------------------------------------
# 注意这里有两张表，不能合并：
# - _PROVIDERS：厂商定义（环境变量前缀、默认模型名、默认地址）——永远指向真实厂商；
# - _ADAPTERS：实际用来发请求的类——测试时会被假适配器整体替换。
# 分开的好处：即使开了 LLM_FAKE，报错文案里出现的仍然是 DOUBAO_API_KEY，
# 而不是 FAKE_API_KEY。
_PROVIDERS: dict[str, Type[BaseAdapter]] = {
    "doubao": DoubaoAdapter,
    "kimi": KimiAdapter,
    "deepseek": DeepSeekAdapter,
    "qwen": QwenAdapter,
}
_ADAPTERS: dict[str, Type[BaseAdapter]] = dict(_PROVIDERS)

if settings.llm_fake:
    # 假适配器覆盖全部已注册模型，测试时不用改 .env 里的模型选择
    logger.warning("已启用假模型适配器（LLM_FAKE=true），不会发起真实网络调用")
    for _mid in list(_ADAPTERS):
        _ADAPTERS[_mid] = FakeAdapter


def register(model_id: str, adapter_cls: Type[BaseAdapter]) -> None:
    """注册/覆盖一家模型。"""
    _PROVIDERS[str(model_id)] = adapter_cls
    _ADAPTERS[str(model_id)] = adapter_cls


def adapter_class(model_id: str) -> Type[BaseAdapter]:
    """实际用于发请求的类（可能是假适配器）。"""
    return _ADAPTERS.get(model_id, OpenAICompatAdapter)


def provider_class(model_id: str) -> Type[BaseAdapter]:
    """厂商定义（环境变量前缀、默认模型的来源，与是否测试无关）。"""
    return _PROVIDERS.get(model_id, OpenAICompatAdapter)


def is_registered(model_id: str) -> bool:
    return model_id in _ADAPTERS


def env_prefix(model_id: str) -> str:
    return getattr(provider_class(model_id), "env_prefix", "") or model_id.upper()


def env_key_name(model_id: str) -> str:
    return f"{env_prefix(model_id)}_API_KEY"


def env_model_name(model_id: str) -> str:
    return f"{env_prefix(model_id)}_MODEL"


def api_model_for(model_id: str) -> str:
    """确定真正发给 API 的 model：.env 优先，其次适配器默认值。"""
    configured = settings.model_api_name(model_id)
    if configured:
        return configured
    return getattr(provider_class(model_id), "default_api_model", "") or ""


def base_url_for(model_id: str, override: str | None = None) -> str:
    """.env 优先，其次默认值；override 用于传数据库里管理员改过的地址。"""
    if (override or "").strip():
        return override.strip()
    configured = settings.model_base_url(model_id)
    if configured:
        return configured
    return getattr(provider_class(model_id), "default_base_url", "") or ""


def build(model_id: str, *, base_url: str | None = None, api_key: str | None = None) -> BaseAdapter:
    """按模型 ID 造一个可调用的适配器实例。"""
    cls = adapter_class(model_id)
    key = api_key if api_key is not None else settings.model_api_key(model_id)
    # 验收修复 P2-3：把真正在用的 Key 登记到统一脱敏入口，
    # 这样即使供应商报错里原样回显 Key（没有 ak-/sk- 前缀）也能被替换掉
    redact.register_secret(key)
    return cls(
        model_id=model_id,
        api_model=api_model_for(model_id),
        base_url=base_url_for(model_id, base_url),
        api_key=key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        backoff=settings.llm_retry_backoff_seconds,
    )
