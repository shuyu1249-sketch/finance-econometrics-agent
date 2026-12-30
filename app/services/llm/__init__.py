"""在线大模型适配层（第二阶段）。

对外只需要记住两个入口：
- registry.build(model_id)   → 造一个适配器（不联网、不碰数据库）
- adapter.chat(LLMRequest)   → 发一次请求，返回 LLMResult（不抛异常）

提示词拼装、数据画像、结果落库都在 app/services/codegen_service.py，
本包只负责「把 messages 发出去，把文本拿回来」。
"""

from app.services.llm import registry  # noqa: F401
from app.services.llm.base import (  # noqa: F401
    ERROR_AUTH,
    ERROR_BAD_REQUEST,
    ERROR_BAD_RESPONSE,
    ERROR_LABELS,
    ERROR_NETWORK,
    ERROR_NO_CODE,
    ERROR_NO_CONTENT,
    ERROR_RATE_LIMIT,
    ERROR_SERVER,
    ERROR_TIMEOUT,
    ERROR_UNCONFIGURED,
    ERROR_UNKNOWN,
    BaseAdapter,
    ChatMessage,
    LLMRequest,
    LLMResult,
)
