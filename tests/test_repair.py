r"""A11 自动纠错模块的单元测试（不联网、不消耗额度、不碰真实数据库）。

覆盖：
- 重试额度：请求 10 / 配置 5 都会被钳到硬上限 3，只能调小；
- 修复响应解析：合法 repaired / cannot_repair / 整段围栏 / 代码再包一层围栏 /
  空响应 / 非 JSON / 非对象 / 缺字段 / status 非法 / 只给解释没给代码 / 代码语法不过 /
  changed_points 非数组；
- 闸门 gate：completed 不修、needs_revision 且代码报错才修、infra_error / docker_unavailable /
  数据文件缺失 / 决策失败 / 次数用尽 / 没有代码，一律不修；
- 修复提示词：含真实 stderr / exit_code / 题目 / 数据文件真名 / A10 结论 / 已试次数 /
  前几次失败摘要 / 库版本，且不含 API Key、不串别的模型的代码；
- 修复调用（固定响应适配器）：成功落库 model_calls(purpose=fix_code)、cannot_repair、
  非法 JSON、空内容、调用鉴权失败、无模型配置；
- 隔离：两个模型各自修复，代码与日志不串，model_calls 分模型独立。

⚠️ 本文件的模型响应全部是**固定响应桩**，不是真实模型调用。
真实模型自动纠错见 tests/test_fix_e2e.py（本地桩服务）与 tools/real_fix_check.py（真 API）。

运行：
    .\.venv\Scripts\python.exe tests\test_repair.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.database import Base  # noqa: E402
from app.models import Experiment, ModelCall, ModelConfig, ModelRun, User  # noqa: E402
from app.services import decision, repair_service  # noqa: E402
from app.services.llm.base import LLMRequest, LLMResult  # noqa: E402

PASSED: list[str] = []
FAILED: list[str] = []

CODE_BAD = 'import pandas as pd\n\ndf = pd.read_csv("capm_monthly.csv"\nprint(df.head())\n'
CODE_GOOD = (
    'import json\nimport pandas as pd\n\n'
    'df = pd.read_csv("capm_monthly.csv")\n'
    'print("rows", len(df))\n'
    'print("RESULT_JSON: " + json.dumps({"rows": len(df)}, ensure_ascii=False))\n'
)
STDERR_SYNTAX = (
    '  File "/tmp/w/main.py", line 4\n'
    '    df = pd.read_csv("capm_monthly.csv"\n'
    "                                        ^\n"
    "SyntaxError: '(' was never closed\n"
)


def check(name: str, cond: bool, detail: str = "") -> bool:
    if cond:
        PASSED.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


class FixedAdapter:
    """按预设返回一段文本；把收到的请求存下来供断言，并允许直接构造调用失败。"""

    def __init__(self, text: str = "", *, ok: bool = True, error_code: str = "",
                 error_message: str = "", http_status: int | None = None,
                 finish_reason: str = "stop") -> None:
        self.text = text
        self.ok = ok
        self.error_code = error_code
        self.error_message = error_message
        self.http_status = http_status
        self.finish_reason = finish_reason
        self.max_retries = 2
        self.requests: list[LLMRequest] = []

    def chat(self, request: LLMRequest) -> LLMResult:
        self.requests.append(request)
        return LLMResult(
            ok=self.ok,
            text=self.text,
            api_model="fixed-fix",
            http_status=self.http_status,
            latency_ms=42,
            attempts=1,
            usage={"prompt_tokens": 900, "completion_tokens": 300, "total_tokens": 1200},
            finish_reason=self.finish_reason if self.ok else "",
            error_code=self.error_code,
            error_message=self.error_message,
        )

    @property
    def prompt_text(self) -> str:
        return "\n".join(m.content for m in (self.requests[-1].messages if self.requests else []))


def repaired_json(code: str = CODE_GOOD, **over) -> str:
    payload = {
        "status": "repaired",
        "code": code,
        "explanation": "第 4 行 read_csv 少了一个右括号，导致 SyntaxError",
        "changed_points": ["补上 read_csv(...) 的右括号", "其余分析步骤未改动"],
        "unresolved_issues": [],
    }
    payload.update(over)
    return json.dumps(payload, ensure_ascii=False)


def cannot_json(**over) -> str:
    payload = {
        "status": "cannot_repair",
        "code": "",
        "explanation": "数据文件 capm_monthly.csv 里没有 mkt_ret 列，改代码无法创造缺失的数据",
        "changed_points": [],
        "unresolved_issues": ["缺少 mkt_ret 列，需要用户补充数据"],
    }
    payload.update(over)
    return json.dumps(payload, ensure_ascii=False)


# --------------------------------------------------------------------------
# 临时数据库与记录
# --------------------------------------------------------------------------
def make_db():
    tmp = Path(tempfile.mkdtemp(prefix="fma_fix_"))
    engine = create_engine(
        "sqlite:///" + (tmp / "app.db").as_posix(),
        connect_args={"check_same_thread": False, "timeout": 10},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    db = Session()
    db.add(User(id=1, public_id="u1", name="测试用户", role="user", created_at="2026-12-20T00:00:00+08:00"))
    for mid, name, provider in [
        ("deepseek", "DeepSeek", "deepseek"),
        ("qwen", "通义千问", "qwen"),
    ]:
        db.add(
            ModelConfig(
                id=mid, name=name, version="v1", provider=provider, enabled=True,
                status="online", note="", base_url="", sort=10,
                updated_at="2026-12-20T00:00:00+08:00",
            )
        )
    db.commit()
    return db, tmp


def make_exp(db, exp_id: str = "EXP-FIX-1", question: str | None = None) -> Experiment:
    exp = Experiment(
        experiment_id=exp_id,
        owner_user_id=1,
        status="running",
        question_text=question or "用 capm_monthly.csv 估计 CAPM 的 beta 并做 t 检验。",
        models_json=["deepseek"],
        options_json={"max_retries": 3},
        created_at="2026-12-20T09:57:00+08:00",
    )
    db.add(exp)
    db.commit()
    return exp


def make_attempt(code: str, *, status: str = "failed", exit_code: int | None = 1,
                 stderr: str = STDERR_SYNTAX, index: int = 1, error_type: str = "failed",
                 error: str = "代码执行失败") -> dict:
    return {
        "index": index,
        "code": code,
        "stdout": "",
        "stderr": stderr,
        "error": error,
        "error_type": error_type,
        "exit_code": exit_code,
        "status": status,
        "duration_ms": 2100,
        "exec_duration_ms": 2040,
        "exec_mode": "local",
        "exec_files": ["capm_monthly.csv"],
        "executed_at": "2026-12-20T10:00:00+08:00",
        "created_at": "2026-12-20T09:59:00+08:00",
    }


def make_run(db, exp, model_id: str = "deepseek", attempts: list | None = None) -> ModelRun:
    run = ModelRun(
        experiment_id=exp.experiment_id,
        model_id=model_id,
        model_name={"deepseek": "DeepSeek", "qwen": "通义千问"}.get(model_id, model_id),
        version="v1",
        provider=model_id,
        status="failed",
        steps_json=[],
        attempts_json=attempts or [make_attempt(CODE_BAD)],
        error="代码执行失败",
        duration_ms=2100,
        started_at="2026-12-20T09:58:00+08:00",
        finished_at="2026-12-20T10:00:00+08:00",
    )
    db.add(run)
    db.commit()
    return run


def needs_revision(reason: str = "代码执行报错，未得到分析结果") -> decision.DecisionResult:
    return decision.DecisionResult(
        model_id="deepseek", model_name="DeepSeek", ok=True,
        decision=decision.DECISION_NEEDS_REVISION, reason=reason,
        evidence=["exit_code=1"], missing_requirements=["未得到 beta 与 t 统计量"],
        confidence="high", call_status="ok", parse_status="ok", latency_ms=1500,
    )


def completed() -> decision.DecisionResult:
    return decision.DecisionResult(
        model_id="deepseek", model_name="DeepSeek", ok=True,
        decision=decision.DECISION_COMPLETED, reason="分析已完成",
        evidence=["exit_code=0"], confidence="high",
        call_status="ok", parse_status="ok", latency_ms=1200,
    )


RULES = [
    {"key": "data", "name": "数据处理规范", "version": "v1", "text": "缺失值按样本内剔除"},
    {"key": "calc", "name": "计算要求", "version": "v1", "text": "必须报告 t 统计量与 R2"},
    {"key": "answer", "name": "答题规则", "version": "v1", "text": "结论必须引用实际计算结果"},
    {"key": "verify", "name": "答案验证标准", "version": "v1", "text": "这条不该出现在修复提示词里"},
]


# --------------------------------------------------------------------------
# 一、重试额度
# --------------------------------------------------------------------------
def test_limits() -> None:
    old = settings.fix_max_retries
    try:
        check("额度：硬上限是 3", repair_service.HARD_MAX_RETRIES == 3)
        settings.fix_max_retries = 3
        check("额度：默认 3 次", repair_service.effective_max_retries() == 3)
        check("额度：请求 10 次被钳到 3", repair_service.effective_max_retries(10) == 3)
        check("额度：请求 1 次可以调小", repair_service.effective_max_retries(1) == 1)
        check("额度：请求 0 次即不纠错", repair_service.effective_max_retries(0) == 0)
        settings.fix_max_retries = 5
        check("额度：配置写 5 也只能到 3", repair_service.effective_max_retries() == 3)
        settings.fix_max_retries = 2
        check("额度：配置调小生效", repair_service.effective_max_retries(3) == 2)
        settings.fix_max_retries = -1
        check("额度：配置为负按 0 处理", repair_service.effective_max_retries() == 0)
        settings.fix_max_retries = "abc"  # 非法值不崩
        check("额度：配置非数字按 3 处理", repair_service.effective_max_retries() == 3)
    finally:
        settings.fix_max_retries = old


# --------------------------------------------------------------------------
# 二、解析
# --------------------------------------------------------------------------
def test_parse() -> None:
    payload, meta = repair_service.parse_repair(repaired_json())
    check("解析：合法 repaired 被接受", payload["status"] == "repaired" and "read_csv" in payload["code"])
    check("解析：解释与修改点被保留", "少了一个右括号" in payload["explanation"] and len(payload["changed_points"]) == 2)
    check("解析：meta 记录原文长度且未剥围栏", meta["raw_chars"] > 50 and meta["fence_stripped"] is False)

    payload, meta = repair_service.parse_repair("```json\n" + repaired_json() + "\n```")
    check("解析：整段 ```json 围栏被剥掉", payload["status"] == "repaired" and meta["fence_stripped"])

    nested = repaired_json(code="```python\n" + CODE_GOOD + "```")
    payload, _ = repair_service.parse_repair(nested)
    check("解析：code 字段里再包一层 ```python 也能取到干净代码",
          payload["code"].startswith("import json") and "```" not in payload["code"])

    payload, _ = repair_service.parse_repair(cannot_json())
    check("解析：cannot_repair 允许没有代码", payload["status"] == "cannot_repair" and payload["code"] == "")
    check("解析：cannot_repair 保留未解决问题", payload["unresolved_issues"])

    cases = [
        ("", repair_service.ERR_EMPTY, "空响应"),
        ("   ", repair_service.ERR_EMPTY, "全空白"),
        ("抱歉，我修不了。", repair_service.ERR_NOT_JSON, "非 JSON 文本"),
        ("[1, 2]", repair_service.ERR_NOT_OBJECT, "JSON 数组"),
        (json.dumps({"status": "repaired"}), repair_service.ERR_MISSING_FIELD, "缺字段"),
        (repaired_json(status="fixed"), repair_service.ERR_BAD_STATUS, "status 非法"),
        (repaired_json(status="repaired", code=""), repair_service.ERR_BAD_CODE, "声称修好却没给代码"),
        (repaired_json(explanation=""), repair_service.ERR_BAD_EXPLANATION, "解释为空"),
        (repaired_json(changed_points="补括号"), repair_service.ERR_BAD_LIST, "changed_points 非数组"),
        (repaired_json(unresolved_issues=None), repair_service.ERR_BAD_LIST, "unresolved 非数组"),
        (repaired_json(code="x = (\n"), repair_service.ERR_CODE_INVALID, "代码语法不过"),
        (repaired_json(code="print('只有一行，不是脚本')"), repair_service.ERR_CODE_INVALID, "代码过短不成脚本"),
    ]
    for text, code, label in cases:
        try:
            repair_service.parse_repair(text)
            check(f"解析：{label} 必须被拒绝", False, "竟然解析成功了")
        except repair_service.RepairFormatError as exc:
            check(f"解析：{label} 被拒绝（{code}）", exc.code == code, exc.message[:60])

    ok_payload, _ = repair_service.parse_repair(repaired_json(extra="ignored"))
    check("解析：多余字段不影响判定", ok_payload["status"] == "repaired")


# --------------------------------------------------------------------------
# 三、闸门
# --------------------------------------------------------------------------
def test_gate() -> None:
    old = settings.fix_enabled
    try:
        settings.fix_enabled = True
        a = [make_attempt(CODE_BAD)]

        g = repair_service.gate(attempts=a, decision=needs_revision(), max_retries=3)
        check("闸门：首次报错 + needs_revision 允许修", g.allow and g.code == "needs_revision")

        g = repair_service.gate(attempts=a, decision=completed(), max_retries=3)
        check("闸门：completed 不修", not g.allow and g.correction_status == repair_service.CORRECTION_NOT_NEEDED)

        infra = [make_attempt("", status="infra_error", exit_code=None, error_type="docker_unavailable",
                              stderr="", error="docker 不可用")]
        g = repair_service.gate(attempts=infra, decision=needs_revision(), max_retries=3)
        check("闸门：infra_error 不修", not g.allow and g.correction_status == repair_service.CORRECTION_INFRA)

        missing = [make_attempt(CODE_GOOD, status="failed", exit_code=1, error_type="file_missing",
                                stderr="FileNotFoundError: capm_monthly.csv")]
        g = repair_service.gate(attempts=missing, decision=needs_revision(), max_retries=3)
        check("闸门：数据文件缺失（file_missing）不修", not g.allow and g.code == "file_missing")

        disabled = [make_attempt("", status="disabled", exit_code=None, error_type="disabled", stderr="")]
        g = repair_service.gate(attempts=disabled, decision=needs_revision(), max_retries=3)
        check("闸门：执行器禁用不修", not g.allow and g.code == "executor_disabled")

        broken_dec = decision.DecisionResult(model_id="deepseek", ok=False,
                                             error_message="返回的不是合法 JSON")
        g = repair_service.gate(attempts=a, decision=broken_dec, max_retries=3)
        check("闸门：决策失败不修", not g.allow and g.correction_status == repair_service.CORRECTION_DECISION_FAILED)

        g = repair_service.gate(attempts=a, decision=None, max_retries=3)
        check("闸门：没有决策不修", not g.allow and g.code == "no_decision")

        four = [make_attempt(CODE_BAD, index=i) for i in range(1, 5)]
        g = repair_service.gate(attempts=four, decision=needs_revision(), max_retries=3)
        check("闸门：已执行 4 次（3 次重试用尽）不修",
              not g.allow and g.correction_status == repair_service.CORRECTION_MAX_RETRIES)

        three = [make_attempt(CODE_BAD, index=i) for i in range(1, 4)]
        g = repair_service.gate(attempts=three, decision=needs_revision(), max_retries=3)
        check("闸门：已执行 3 次仍允许第 3 次修复", g.allow)

        g = repair_service.gate(attempts=a, decision=needs_revision(), max_retries=0)
        check("闸门：max_retries=0 时首次失败即停", not g.allow and g.code == "max_retries")

        g = repair_service.gate(attempts=[], decision=needs_revision(), max_retries=3)
        check("闸门：没有执行记录不修", not g.allow and g.code == "no_attempt")

        no_code = [make_attempt("")]
        g = repair_service.gate(attempts=no_code, decision=needs_revision(), max_retries=3)
        check("闸门：没有代码不修", not g.allow and g.code == "no_code")

        settings.fix_enabled = False
        g = repair_service.gate(attempts=a, decision=needs_revision(), max_retries=3)
        check("闸门：配置关闭后一律不修", not g.allow and g.code == "fix_disabled")
    finally:
        settings.fix_enabled = old


# --------------------------------------------------------------------------
# 四、修复提示词
# --------------------------------------------------------------------------
def test_prompt() -> None:
    db, _tmp = make_db()
    exp = make_exp(db)
    run = make_run(db, exp, "deepseek")
    attempts = run.attempts_json
    dec = needs_revision("第 4 行语法错误，没有输出 beta")

    msgs = repair_service.build_messages_for(
        experiment=exp, rules=RULES, attempts=attempts, attempt=attempts[-1],
        decision=dec, data_files=[{"name": "capm_monthly.csv", "format": "csv", "rows": 72, "cols": 4}],
        attempt_no=2, max_retries=3,
    )
    system, user = msgs[0].content, msgs[1].content
    check("提示词：system 是修复器角色", "代码修复器" in system)
    check("提示词：system 要求只输出 JSON", "只输出一个 JSON" in system)
    check("提示词：system 禁止编造数据/结果", "编造" in system)
    check("提示词：system 禁止绕过执行器", "Docker" in system or "沙箱" in system)
    check("提示词：含用户原始题目", "估计 CAPM 的 beta" in user)
    check("提示词：含本次真实 stderr 与 traceback", "SyntaxError" in user and "line 4" in user)
    check("提示词：含 exit_code 与执行状态", "退出码：1" in user and "执行状态：failed" in user)
    check("提示词：含本次完整代码", "pd.read_csv" in user)
    check("提示词：含 A10 的判断与未完成清单", "needs_revision" in user and "未得到 beta 与 t 统计量" in user)
    check("提示词：含数据文件真名", "capm_monthly.csv" in user)
    check("提示词：含第几次尝试与总次数", "2" in user and "3" in user)
    check("提示词：含 Python 版本", "3.13" in user or "Python" in user)
    check("提示词：注入 calc/answer 规则", "必须报告 t 统计量与 R2" in user and "结论必须引用实际计算结果" in user)
    check("提示词：不注入 verify 规则（属 A12）", "这条不该出现在修复提示词里" not in user)
    check("提示词：不泄露 API Key", "sk-" not in user and "api_key" not in user.lower())

    # 历史尝试摘要：第 3 次修复时应能看到前两次的失败原因与上次的改动说明
    attempts3 = [
        make_attempt(CODE_BAD, index=1),
        make_attempt("import pandas as pd\nprint('第 2 次还是错的')\n", index=2,
                     stderr="NameError: name 'df' is not defined",
                     error_type="failed", error="代码执行失败"),
        make_attempt("import pandas as pd\nprint('第 3 次仍然错的')\n", index=3,
                     stderr="KeyError: 'beta'", error_type="failed", error="代码执行失败"),
    ]
    attempts3[1].update({"fix_explanation": "补了括号但删掉了读文件的语句", "generated_by": "fix"})
    msgs2 = repair_service.build_messages_for(
        experiment=exp, rules=RULES, attempts=attempts3, attempt=attempts3[-1],
        decision=dec, attempt_no=4, max_retries=3,
    )
    user2 = msgs2[1].content
    check("提示词：第 4 次修复带上历史失败原因", "NameError" in user2)
    check("提示词：历史里能看到上次的修改说明", "补了括号" in user2)

    # 超时：必须明确告知是超时，让模型区分“跑太久”
    to_attempt = make_attempt(CODE_GOOD, status="timeout", exit_code=None,
                              stderr="", error="执行超时（120s）", error_type="timeout")
    to_attempt["stdout"] = "处理第 1 个窗口…\n"
    msgs3 = repair_service.build_messages_for(
        experiment=exp, rules=RULES, attempts=[to_attempt], attempt=to_attempt,
        decision=needs_revision("执行超时"), attempt_no=2, max_retries=3,
    )
    check("提示词：超时有明确标记", "超时" in msgs3[1].content)

    # 隔离：qwen 的代码/日志不得出现在 deepseek 的修复提示词里
    run_q = make_run(db, exp, "qwen", attempts=[make_attempt(
        "import numpy as np\nprint('QWEN_SECRET_MARK')\n", index=1,
        stderr="ImportError: cannot import name 'QWEN_ONLY_ERR'\n",
    )])
    msgs4 = repair_service.build_messages_for(
        experiment=exp, rules=RULES, attempts=run.attempts_json, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3,
    )
    check("提示词：不混入其他模型的代码", "QWEN_SECRET_MARK" not in msgs4[1].content)
    check("提示词：不混入其他模型的错误日志", "QWEN_ONLY_ERR" not in msgs4[1].content)
    check("提示词：qwen 的修复提示词里也没有 deepseek 的代码",
          "pd.read_csv" not in repair_service.build_messages_for(
              experiment=exp, rules=RULES, attempts=run_q.attempts_json,
              attempt=run_q.attempts_json[-1], decision=dec, attempt_no=2, max_retries=3,
          )[1].content)


# --------------------------------------------------------------------------
# 五、修复调用
# --------------------------------------------------------------------------
def test_repair_call() -> None:
    db, _tmp = make_db()
    exp = make_exp(db, "EXP-FIX-CALL")
    run = make_run(db, exp, "deepseek")
    dec = needs_revision()

    adapter = FixedAdapter(repaired_json())
    res = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=adapter,
    )
    check("调用：真实拿到 repaired 结果", res.ok and res.repaired and res.status == "repaired")
    check("调用：代码是可执行的完整脚本", res.code.startswith("import json") and "read_csv" in res.code)
    check("调用：记录耗时与 token", res.latency_ms == 42 and res.usage.get("total_tokens") == 1200)
    check("调用：保留了解释与修改点", "右括号" in res.explanation and len(res.changed_points) == 2)
    check("调用：请求只发了一次", len(adapter.requests) == 1)
    check("调用：请求温度用修复配置", adapter.requests[0].temperature == settings.fix_temperature)
    check("调用：请求超时用修复配置", adapter.requests[0].timeout == settings.fix_timeout_seconds)
    check("调用：不强制覆盖厂商默认参数（strict_params=False）", adapter.requests[0].strict_params is False)
    check("调用：适配器重试次数被设为配置值", adapter.max_retries == settings.fix_llm_max_retries)

    calls = db.scalars(select(ModelCall).where(ModelCall.purpose == "fix_code")).all()
    check("落库：写入一条 purpose=fix_code 的调用记录", len(calls) == 1)
    if calls:
        c = calls[0]
        check("落库：记录模型与 attempt_no", c.model_id == "deepseek" and c.attempt_no == 2)
        check("落库：prompt_version 带 fix 版本号", str(c.prompt_version).startswith("fix-v"),
              str(c.prompt_version))
        check("落库：保存真实错误日志进提示词原文",
              "SyntaxError" in (c.prompt_text or "") and "估计 CAPM" in (c.prompt_text or ""))
        check("落库：状态 ok 且保存修复后代码", c.status == "ok" and "read_csv" in (c.code or ""))
        check("落库：保存原始响应", "repaired" in (c.raw_text or ""))

    # cannot_repair
    a2 = FixedAdapter(cannot_json())
    r2 = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=a2,
    )
    check("调用：cannot_repair 被如实识别", r2.ok and r2.status == "cannot_repair" and not r2.repaired)
    check("调用：cannot_repair 不返回任何代码", r2.code == "")
    check("调用：cannot_repair 保留未解决问题", r2.unresolved_issues)

    # 只给解释没给代码
    a3 = FixedAdapter(repaired_json(code=""))
    r3 = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=a3,
    )
    check("调用：只给解释没给代码 → 失败且不带代码", (not r3.ok) and r3.code == ""
          and r3.error_code == repair_service.ERR_BAD_CODE)

    # 非法 JSON
    a4 = FixedAdapter("我觉得应该补个括号。")
    r4 = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=a4,
    )
    check("调用：非 JSON 响应 → 解析失败", (not r4.ok) and r4.error_code == repair_service.ERR_NOT_JSON)
    check("调用：解析失败也要保存原始响应", "补个括号" in r4.raw_text)

    # 空内容
    a5 = FixedAdapter("   ")
    r5 = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=a5,
    )
    check("调用：空响应 → 明确失败", (not r5.ok) and r5.error_code in {"no_content", repair_service.ERR_EMPTY})

    # 响应被输出长度上限截断（真实联调中遇到过）：要给准确原因，而不是笼统的 JSON 解析失败
    a5b = FixedAdapter('{"status":"repaired","code":"import pandas as pd\\nprint(1)', finish_reason="length")
    r5b = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=a5b,
    )
    check("调用：finish_reason=length → 报截断", (not r5b.ok) and r5b.error_code == "truncated")
    check("调用：截断响应不产出代码", r5b.code == "")
    check("调用：截断的错误信息提示提高 FIX_MAX_TOKENS", "FIX_MAX_TOKENS" in r5b.error_message)

    # 鉴权失败：不得伪装成代码错误，模型被标 offline
    a6 = FixedAdapter("", ok=False, error_code="auth", error_message="401 invalid api key", http_status=401)
    r6 = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=a6,
    )
    check("调用：401 → 记录鉴权失败，不产出代码", (not r6.ok) and r6.error_code == "auth" and r6.code == "")
    check("调用：401 的错误信息里点明是模型调用失败", "鉴权失败" in r6.error_message)
    cfg = db.get(ModelConfig, "deepseek")
    check("调用：401 后模型被标 offline（避免反复撞墙）", cfg.status == "offline")

    # 限流：只记录，不把模型置灰
    db.get(ModelConfig, "deepseek").status = "online"
    db.commit()
    a7 = FixedAdapter("", ok=False, error_code="rate_limit", error_message="429 too many requests", http_status=429)
    r7 = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=a7,
    )
    check("调用：429 → 记录限流", (not r7.ok) and r7.error_code == "rate_limit")
    check("调用：429 不动模型在线状态", db.get(ModelConfig, "deepseek").status == "online")

    # 额度已用尽时再调用，直接拒绝且不请求模型
    a8 = FixedAdapter(repaired_json())
    r8 = repair_service.repair_for_run(
        db, run=run, experiment=exp, rules=RULES, attempt=run.attempts_json[-1],
        decision=dec, attempt_no=5, max_retries=3, adapter=a8,
    )
    check("调用：第 5 次执行不许再请求修复", (not r8.ok) and r8.error_code == "max_retries"
          and len(a8.requests) == 0)

    # 模型不存在 / 没有 API Key（临时把取 Key 置空，确保本测试绝不联网）
    run_x = make_run(db, exp, "qwen", attempts=[make_attempt(
        "import numpy as np\nprint('QWEN_FIX_ONLY')\n", index=1,
        stderr="ImportError: qwen only error\n",
    )])
    import unittest.mock as mock

    with mock.patch.object(type(settings), "model_api_key", staticmethod(lambda model_id: "")):
        r9 = repair_service.repair_for_run(
            db, run=run_x, experiment=exp, rules=RULES, attempt=run_x.attempts_json[-1],
            decision=dec, attempt_no=2, max_retries=3,
        )
    check("调用：没注入适配器且无 API Key → unconfigured", (not r9.ok) and r9.error_code == "unconfigured")
    check("调用：unconfigured 不产出代码", r9.code == "")

    # 多模型隔离：各写各的 model_calls
    a_q = FixedAdapter(repaired_json(code="import pandas as pd\n\nprint('qwen fixed')\nprint('done')\n"))
    repair_service.repair_for_run(
        db, run=run_x, experiment=exp, rules=RULES, attempt=run_x.attempts_json[-1],
        decision=dec, attempt_no=2, max_retries=3, adapter=a_q,
    )
    rows = db.scalars(select(ModelCall).where(ModelCall.purpose == "fix_code")).all()
    by_model = {(c.model_id, c.attempt_no) for c in rows}
    check("隔离：两个模型的修复调用各自独立落库",
          ("deepseek", 2) in by_model and ("qwen", 2) in by_model)
    check("隔离：qwen 的提示词里没有 deepseek 的代码",
          "pd.read_csv" not in (a_q.prompt_text))
    check("隔离：运行记录的 attempts 没有被 repair 改写", len(run.attempts_json) == 1)


def main() -> int:
    print("=" * 70)
    print("A11 自动纠错 · 单元测试（固定响应桩，不联网）")
    print("=" * 70)
    test_limits()
    test_parse()
    test_gate()
    test_prompt()
    test_repair_call()
    print("-" * 70)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        for name in FAILED:
            print("  失败：" + name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
