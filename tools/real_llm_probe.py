r"""真实网络连通性与鉴权分支探测（不消耗额度、不需要真 Key）。

它做的是：拿一个明显无效的 Key，向四家厂商的**真实** /chat/completions 端点发一次请求，
看我们的适配器能不能正确识别 401/403 并翻译成“鉴权失败”。
用途：确认这台机器能连上这些域名（TLS/代理正常）、错误映射在真实流量下成立。

⚠️ 它不会、也不能证明“模型真的生成了代码”。要拿到真实代码请用：
    .\.venv\Scripts\python.exe tools\real_llm_check.py --model kimi

运行：
    .\.venv\Scripts\python.exe tools\real_llm_probe.py
    .\.venv\Scripts\python.exe tools\real_llm_probe.py --model kimi
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.llm import registry  # noqa: E402
from app.services.llm.base import ChatMessage, LLMRequest  # noqa: E402

DUMMY_KEY = "sk-invalid-probe-0000000000000000"


def probe(model_id: str) -> None:
    api_model = registry.api_model_for(model_id)
    base_url = registry.base_url_for(model_id)
    prefix = registry.env_prefix(model_id)
    print(f"\n[{model_id}] base_url={base_url}")
    print(f"[{model_id}] api_model={api_model or '(未配置，用 ' + prefix + '_MODEL 指定)'}")

    if not api_model:
        # 豆包必须显式配置模型名，没有就用一个占位值，只为打到鉴权层
        api_model = "probe-placeholder"

    adapter = registry.build(model_id, api_key=DUMMY_KEY)
    result = adapter.chat(
        LLMRequest(messages=[ChatMessage("user", "ping")], max_tokens=8, timeout=20)
    )
    print(f"[{model_id}] ok={result.ok} error_code={result.error_code} http={result.http_status} attempts={result.attempts}")
    print(f"[{model_id}] message={result.error_message[:220]}")
    verdict = "鉴权分支正确（真实网络可达）" if result.error_code == "auth" else f"实际返回 {result.error_code}（可能是网络限制/地址变更）"
    print(f"[{model_id}] 判定：{verdict}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="", help="只探测某一个模型；留空则四家全测")
    args = parser.parse_args()
    targets = [args.model] if args.model else ["kimi", "deepseek", "qwen", "doubao"]
    print("说明：本脚本使用无效密钥，只会得到 401/403，不消耗任何额度，也不代表模型调用成功。")
    for model_id in targets:
        try:
            probe(model_id)
        except Exception as exc:  # noqa: BLE001 - 探测脚本，异常要打印出来
            print(f"[{model_id}] 探测异常：{type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
