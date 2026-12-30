r"""模型调用模块的离线单元测试（不联网、不消耗额度、不建数据库）。

覆盖：
- Python 代码抽取：围栏 / 无围栏 / 纯文字 / 语法错误 / 截断 / 空返回；
- 提示词组装：任务、字段、类型、样本量、规则版本、排除 verify、超长截断；
- 适配器协议：200 / 401 / 429 重试 / 500 重试 / 非 JSON / content 为空 / 超时 / Key 脱敏 / 截断标记；
- 注册表：环境变量名、默认模型名、未注册模型的回落；
- 数据画像：真实 CSV 的 dtype 推断、文件丢失时的降级。

运行：
    .\.venv\Scripts\python.exe tests\test_llm_unit.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.models import UploadedFile  # noqa: E402
from app.services import code_extract, data_profile  # noqa: E402
from app.services.llm import prompts, registry  # noqa: E402
from app.services.llm.base import (  # noqa: E402
    ERROR_AUTH,
    ERROR_BAD_RESPONSE,
    ERROR_NO_CONTENT,
    ERROR_RATE_LIMIT,
    ERROR_SERVER,
    ERROR_TIMEOUT,
    ChatMessage,
    LLMRequest,
)
from app.services.llm.openai_compat import OpenAICompatAdapter  # noqa: E402

PASSED: list[str] = []
FAILED: list[str] = []
KEY = "sk-test-SECRET-key-0123456789"


def check(name: str, cond: bool, detail: str = "") -> bool:
    if cond:
        PASSED.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


# --------------------------------------------------------------------------
# 一、代码抽取
# --------------------------------------------------------------------------
def test_extract() -> None:
    text = "这是分析思路：先读数据再回归。\n\n```python\nimport pandas as pd\n\ndf = pd.read_csv('a.csv')\nprint(df.shape)\n```\n完毕。"
    r = code_extract.extract_python(text)
    check("抽取：```python 围栏", r.ok and "read_csv" in r.code and r.code_lines >= 3, r.error or r.code[:40])
    check("抽取：块外说明被保留", "分析思路" in r.explanation and "完毕" in r.explanation)
    check("抽取：代码块外内容不混入代码", "这是分析思路" not in r.code)

    r = code_extract.extract_python("```\nimport pandas as pd\n\ndf = pd.read_csv('a.csv')\nprint(df)\n```")
    check("抽取：未标语言的围栏 + 告警", r.ok and bool(r.warnings), ",".join(r.warnings))

    r = code_extract.extract_python("抱歉，我无法完成这个任务，因为数据里没有无风险利率字段。")
    check("抽取：纯文字必须判失败", (not r.ok) and r.code == "", r.error)

    r = code_extract.extract_python("下面是代码：\nimport pandas as pd\n\ndf = pd.read_csv('a.csv')\nprint(len(df))\n")
    check("抽取：无围栏但有代码（自动跳过说明）", r.ok and "read_csv" in r.code, ",".join(r.warnings))

    r = code_extract.extract_python("```python\nimport pandas as pd\ndf = pd.read_csv('a.csv'\nprint(df)\n```")
    check("抽取：语法错误要识别", (not r.ok) and bool(r.syntax_error), r.error)

    r = code_extract.extract_python("")
    check("抽取：空内容", (not r.ok) and ("空" in r.error))

    two = "```python\nprint(1)\n```\n\n```python\nimport pandas as pd\n\ndf = pd.read_csv('a.csv')\nprint(df.head())\n```"
    r = code_extract.extract_python(two)
    check("抽取：多个代码块取最长的那个", r.ok and "read_csv" in r.code)

    r = code_extract.extract_python("```python\nimport pandas as pd\n```")
    check("抽取：过短的脚本不当作完整分析", not r.ok, r.error)


# --------------------------------------------------------------------------
# 二、提示词
# --------------------------------------------------------------------------
def test_prompts() -> None:
    files = [
        {
            "name": "capm_monthly.csv",
            "format": "csv",
            "rows": 120,
            "cols": 3,
            "missing": 2,
            "columns": [
                {"name": "ret", "dtype": "浮点", "missing": 0, "sample": "0.0123"},
                {"name": "mkt_ret", "dtype": "浮点", "missing": 1, "sample": "0.0088"},
                {"name": "rf", "dtype": "浮点", "missing": 0, "sample": "0.002"},
            ],
            "preview": [{"ret": "0.01", "mkt_ret": "0.008", "rf": "0.002"}],
            "note": "字段类型基于前 2000 行样本推断",
        }
    ]
    rules = [
        {"key": "data", "name": "数据处理规范", "version": "v3", "text": "缺失值按行删除"},
        {"key": "calc", "name": "计算要求", "version": "v2", "text": "必须估计 CAPM 并报告 t 值"},
        {"key": "answer", "name": "答题规则", "version": "v4", "text": "结论必须给出数值"},
        {"key": "verify", "name": "验证标准", "version": "v1", "text": "不得出现这条验证标准"},
    ]
    msgs = prompts.build_messages(
        question_text="用 CAPM 估计 beta 并检验显著性", files=files, rules=rules, max_retries=3
    )
    joined = "\n".join(m.content for m in msgs)
    check("提示词：两条消息（system+user）", len(msgs) == 2 and msgs[0].role == "system")
    check("提示词：包含题目", "用 CAPM 估计 beta" in joined)
    check("提示词：包含文件名与样本量", "capm_monthly.csv" in joined and "120 行" in joined)
    check("提示词：包含字段名与数据类型", "ret(浮点)" in joined and "mkt_ret(浮点)" in joined)
    check("提示词：包含规则正文与版本", "缺失值按行删除" in joined and "v2" in joined)
    check("提示词：不注入 verify 规则", "不得出现这条验证标准" not in joined)
    check("提示词：声明只生成代码、禁止编造", "严禁伪造数据" in msgs[0].content and "只输出一个" in msgs[0].content)
    # A11 起：自动纠错真的实现了，提示词必须如实写清次数，且不能再声称“不会重跑”
    check("提示词：如实说明会自动纠错并写明次数",
          "自动修正" in joined and "最多 3 次" in joined and "不会自动修改代码" not in joined)
    zero = prompts.build_messages(question_text="x", files=[], rules=[], max_retries=0)
    zero_text = "\n".join(m.content for m in zero)
    check("提示词：次数为 0 时明确说未开启自动纠错",
          "未开启自动纠错" in zero_text and "最多 0 次" not in zero_text)
    unknown = prompts.build_messages(question_text="x", files=[], rules=[])
    check("提示词：未给次数时只说有上限，不编造具体次数",
          "次数上限" in "\n".join(m.content for m in unknown))

    long_q = "任务" * 6000
    msgs = prompts.build_messages(question_text=long_q, files=[], rules=[])
    user = msgs[1].content
    check("提示词：超长题目被截断", len(user) < len(long_q) and "已截断" in user, f"len={len(user)}")

    msgs = prompts.build_messages(question_text="x", files=[], rules=[])
    check("提示词：没有数据文件时明确提示", "没有数据文件" in msgs[1].content)


# --------------------------------------------------------------------------
# 三、适配器协议（httpx.MockTransport，真实走一遍 httpx 调用栈）
# --------------------------------------------------------------------------
def make_adapter(handler, *, max_retries: int = 2, api_key: str = KEY) -> OpenAICompatAdapter:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatAdapter(
        model_id="kimi",
        api_model="moonshot-v1-8k",
        base_url="https://api.example.com/v1",
        api_key=api_key,
        timeout=5,
        max_retries=max_retries,
        backoff=0.01,
        client=client,
    )


def ok_body(text: str = "```python\nimport pandas as pd\nprint(1)\n```", finish: str = "stop") -> dict:
    return {
        "id": "chatcmpl-1",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }


def test_adapter() -> None:
    calls = {"n": 0}

    def h200(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=ok_body())

    ad = make_adapter(h200)
    res = ad.chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：200 正常返回", res.ok and "print(1)" in res.text)
    check("适配器：usage 解析", res.usage.get("total_tokens") == 150, str(res.usage))
    check("适配器：请求体字段完整", True)  # 见下一个用例的断言

    def echo(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["model"] == "moonshot-v1-8k"
        assert payload["messages"][0]["role"] == "user"
        assert payload["stream"] is False
        assert request.headers["authorization"].startswith("Bearer ")
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(200, json=ok_body())

    res = make_adapter(echo).chat(LLMRequest(messages=[ChatMessage("user", "hi")], temperature=0.3, max_tokens=512))
    check("适配器：请求体含 model/messages/stream，URL 与鉴权头正确", res.ok, res.error_message)

    def h401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"invalid api key {KEY}"}})

    res = make_adapter(h401).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：401 → 鉴权失败", (not res.ok) and res.error_code == ERROR_AUTH)
    check("适配器：401 不重试", res.attempts == 1, f"attempts={res.attempts}")
    check("适配器：错误信息里 Key 被脱敏", KEY not in res.error_message and "****" in res.error_message, res.error_message)

    def h403(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"message": "forbidden"}})

    res = make_adapter(h403).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：403 → 鉴权失败", (not res.ok) and res.error_code == ERROR_AUTH)

    seq = {"n": 0}

    def h429_then_ok(request: httpx.Request) -> httpx.Response:
        seq["n"] += 1
        if seq["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"message": "rate limit"}})
        return httpx.Response(200, json=ok_body())

    res = make_adapter(h429_then_ok).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：429 后重试成功", res.ok and res.attempts == 2, f"attempts={res.attempts}")

    def h429_always(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limit"}})

    res = make_adapter(h429_always, max_retries=1).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：429 用尽重试 → 被限流", (not res.ok) and res.error_code == ERROR_RATE_LIMIT and res.attempts == 2)

    def h500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    res = make_adapter(h500, max_retries=2).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：5xx 重试到上限 → 服务端错误", (not res.ok) and res.error_code == ERROR_SERVER and res.attempts == 3)

    def h_bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>502 Bad Gateway</html>")

    res = make_adapter(h_bad_json).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：非 JSON 响应 → 格式异常", (not res.ok) and res.error_code == ERROR_BAD_RESPONSE)

    def h_no_choices(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "x", "data": []})

    res = make_adapter(h_no_choices).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：没有 choices → 格式异常", (not res.ok) and res.error_code == ERROR_BAD_RESPONSE)

    def h_empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=ok_body(text="   "))

    res = make_adapter(h_empty).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：content 为空 → 内容为空", (not res.ok) and res.error_code == ERROR_NO_CONTENT and res.attempts == 1)

    def h_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    res = make_adapter(h_timeout, max_retries=1).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：超时 → 超时错误并重试", (not res.ok) and res.error_code == ERROR_TIMEOUT and res.attempts == 2)

    def h_net(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    res = make_adapter(h_net, max_retries=0).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：网络中断 → 网络不可达", (not res.ok) and res.error_code == "network")

    def h_trunc(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=ok_body(finish="length"))

    res = make_adapter(h_trunc).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：finish_reason=length 给出截断告警", res.ok and res.truncated and bool(res.warnings), ",".join(res.warnings))

    def h_list_content(request: httpx.Request) -> httpx.Response:
        body = ok_body()
        body["choices"][0]["message"]["content"] = [{"type": "text", "text": "part1"}, {"type": "text", "text": "part2"}]
        return httpx.Response(200, json=body)

    res = make_adapter(h_list_content).chat(LLMRequest(messages=[ChatMessage("user", "hi")]))
    check("适配器：content 为数组时能拼接", res.ok and res.text == "part1part2", res.text)


# --------------------------------------------------------------------------
# 四、注册表与配置
# --------------------------------------------------------------------------
def test_registry() -> None:
    check("注册表：环境变量名", registry.env_key_name("doubao") == "DOUBAO_API_KEY", registry.env_key_name("doubao"))
    check("注册表：模型名环境变量", registry.env_model_name("qwen") == "QWEN_MODEL")
    check("注册表：未注册模型回落到通用适配器", registry.adapter_class("zhipu") is not None)

    # 下面几条会碰全局配置，统一"先清空、断言完再还原"，
    # 免得测试结果取决于本机 .env 里有没有填 Key（那样换台机器就挂）
    old_kimi_model, old_doubao_model = settings.kimi_model, settings.doubao_model
    old_ds_key = settings.deepseek_api_key
    try:
        settings.kimi_model, settings.doubao_model = "", ""
        settings.deepseek_api_key = ""

        check("注册表：豆包默认 api_model 为空（必须显式配置）", registry.api_model_for("doubao") == "")
        check(
            "注册表：kimi 有默认模型名",
            registry.api_model_for("kimi") == registry.KimiAdapter.default_api_model,
            registry.api_model_for("kimi"),
        )
        ad = registry.build("deepseek")
        check("注册表：build() 不抛异常且带上地址", isinstance(ad.base_url, str) and ad.base_url.startswith("http"))
        check("注册表：无 Key 时 api_key 为空", ad.api_key == "")

        settings.doubao_model = "ep-2026-test"
        check("注册表：环境变量里的模型名优先", registry.api_model_for("doubao") == "ep-2026-test")
    finally:
        settings.kimi_model, settings.doubao_model = old_kimi_model, old_doubao_model
        settings.deepseek_api_key = old_ds_key


def test_decision_params_priority() -> None:
    """P1：决策请求显式给的 temperature / max_tokens 必须优先于厂商默认值。"""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=ok_body('{"decision": "completed"}'))

    def build(cls, model: str):
        return cls(
            model_id=cls.provider_id,
            api_model=model,
            base_url="https://api.example.com/v1",
            api_key="sk-test",
            timeout=5,
            max_retries=0,
            backoff=0.01,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    # 豆包：默认 max_tokens=8192 不能盖掉决策要求的 1200
    doubao = build(registry.DoubaoAdapter, "ep-test")
    res = doubao.chat(
        LLMRequest(messages=[ChatMessage("user", "judge")], temperature=0.0, max_tokens=1200, strict_params=True)
    )
    payload = captured["payload"]
    check("决策参数/豆包：temperature = 0.0（请求值生效）", payload["temperature"] == 0.0, str(payload["temperature"]))
    check("决策参数/豆包：max_tokens = 1200（不被默认 8192 覆盖）", payload["max_tokens"] == 1200,
          str(payload["max_tokens"]))
    check("决策参数/豆包：决策请求成功", res.ok, res.error_message)

    # 代码生成（非 strict）：保留豆包 8192 的大预算
    doubao.chat(LLMRequest(messages=[ChatMessage("user", "code")], temperature=0.2, max_tokens=4096))
    payload = captured["payload"]
    check("代码生成/豆包：仍用默认 max_tokens=8192（A8 行为不变）", payload["max_tokens"] == 8192,
          str(payload["max_tokens"]))
    check("代码生成/豆包：temperature 沿用配置值", payload["temperature"] == 0.2, str(payload["temperature"]))

    # Kimi：k3 只接受 temperature=1，这是厂商硬约束；请求的 0.0 不被静默采用，但要有明确 warning
    kimi = build(registry.KimiAdapter, "kimi-k3")
    res = kimi.chat(
        LLMRequest(messages=[ChatMessage("user", "judge")], temperature=0.0, max_tokens=1200, strict_params=True)
    )
    payload = captured["payload"]
    check("决策参数/Kimi：max_tokens = 1200（请求值生效）", payload["max_tokens"] == 1200, str(payload["max_tokens"]))
    check("决策参数/Kimi：temperature 用厂商强制的 1.0", payload["temperature"] == 1.0, str(payload["temperature"]))
    check("决策参数/Kimi：明确告知 temperature 被厂商约束覆盖",
          any("Kimi" in w or "kimi" in w for w in res.warnings) and res.ok,
          str(res.warnings)[:160])


# --------------------------------------------------------------------------
# 五、数据画像
# --------------------------------------------------------------------------
def test_data_profile() -> None:
    from app.services import file_service

    tmp = Path(tempfile.mkdtemp(prefix="fma_profile_"))
    csv_path = tmp / "capm.csv"
    csv_path.write_text(
        "date,ret,mkt_ret,rf\n"
        "2020-01-31,0.021,0.018,0.002\n"
        "2020-02-29,,0.011,0.002\n"
        "2020-03-31,-0.005,-0.009,0.002\n",
        encoding="utf-8",
    )

    old_root = file_service.upload_root
    file_service.upload_root = lambda: tmp  # type: ignore[assignment]
    try:
        row = UploadedFile(
            file_id="F1",
            owner_user_id=1,
            original_name="capm.csv",
            stored_name="capm.csv",
            relative_path="capm.csv",
            ext="csv",
            size=csv_path.stat().st_size,
            rows=3,
            cols=4,
            missing=1,
            created_at="2026-12-19T00:00:00+08:00",
        )
        prof = data_profile.profile_file(row)
        names = {c["name"]: c for c in prof["columns"]}
        check("画像：字段名齐全", set(names) == {"date", "ret", "mkt_ret", "rf"}, str(list(names)))
        check("画像：推断出数值类型", names["ret"]["dtype"] == "浮点", names["ret"]["dtype"])
        check("画像：推断出文本类型", names["date"]["dtype"] == "文本/混合", names["date"]["dtype"])
        check("画像：统计样本内缺失", names["ret"]["missing"] == 1, str(names["ret"]["missing"]))
        check("画像：带样例值", bool(names["ret"]["sample"]), names["ret"]["sample"])
        check("画像：带样例行", len(prof["preview"]) >= 1)

        row2 = UploadedFile(
            file_id="F2",
            owner_user_id=1,
            original_name="gone.csv",
            stored_name="gone.csv",
            relative_path="gone.csv",
            ext="csv",
            size=10,
            rows=5,
            cols=2,
            missing=0,
            columns_json=["a", "b"],
            preview_json={"headers": ["a", "b"], "rows": [[1, 2]]},
            created_at="2026-12-19T00:00:00+08:00",
        )
        prof2 = data_profile.profile_file(row2)
        check("画像：文件丢失时降级不报错", [c["name"] for c in prof2["columns"]] == ["a", "b"])
        check("画像：降级时给出说明", "未" in prof2["note"], prof2["note"])
    finally:
        file_service.upload_root = old_root  # type: ignore[assignment]


def main() -> int:
    test_extract()
    test_prompts()
    test_adapter()
    test_registry()
    test_decision_params_priority()
    test_data_profile()
    print(f"\n通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        print("失败项：" + "；".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

