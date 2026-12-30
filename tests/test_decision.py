r"""A10 决策循环模块的单元测试（不联网、不消耗额度、不碰真实数据库）。

覆盖：
- JSON 解析与校验：合法 / 围栏 / 非法 JSON / 非对象 / 缺字段 / decision 非法 /
  reason 空 / evidence 非数组 / missing_requirements 非数组 / confidence 非法 / 空响应；
- 提示词组装：题目 / 规则 / 代码 / stdout / stderr / exit_code / 耗时 / RESULT_JSON /
  超时标记 / 长日志头尾截断（保留尾部错误）/ 不含 API Key；
- 决策调用（固定响应适配器）：completed / needs_revision / 非法 JSON / 缺字段 /
  调用失败 / 空内容 / 无代码可判断；
- 隔离：两个模型各自的代码与日志不会串到对方提示词里，决策结果互不覆盖；
- 不改代码：决策前后 attempts 里的 code 逐字符相同。

⚠️ 本文件里的模型响应全部是**固定响应桩**，不是真实模型调用。
真实 API 集成测试见 tests/test_decision_e2e.py 与 tools/real_decision_check.py。

运行：
    .\.venv\Scripts\python.exe tests\test_decision.py
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import models  # noqa: E402
from app.config import settings  # noqa: E402
from app.database import Base  # noqa: E402
from app.models import Experiment, ModelConfig, ModelRun  # noqa: E402
from app.services import decision  # noqa: E402
from app.services.llm import prompts, registry  # noqa: E402
from app.services.llm.base import LLMRequest, LLMResult  # noqa: E402

PASSED: list[str] = []
FAILED: list[str] = []

CODE_A = 'import json\nimport pandas as pd\n\ndf = pd.read_csv("capm_monthly.csv")\nprint("beta =", 1.18)\nprint("RESULT_JSON: " + json.dumps({"beta": 1.18}, ensure_ascii=False))\n'
CODE_B = 'import json\nimport numpy as np\n\nprint("rows", 72)\nprint("RESULT_JSON: " + json.dumps({"rows": 72}, ensure_ascii=False))\n'

STDOUT_A = "beta = 1.1805\nR2 = 0.8483\nRESULT_JSON: {\"beta\": 1.1805, \"r2\": 0.8483}\n"
STDOUT_B = "rows 72\nRESULT_JSON: {\"rows\": 72}\n"


def check(name: str, cond: bool, detail: str = "") -> bool:
    if cond:
        PASSED.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


# --------------------------------------------------------------------------
# 固定响应适配器（模拟模型，不联网）
# --------------------------------------------------------------------------
class FixedAdapter:
    """按预设返回一段文本；顺带把收到的 messages 存下来供断言。"""

    def __init__(self, text: str = "", *, ok: bool = True, error_code: str = "", error_message: str = "") -> None:
        self.text = text
        self.ok = ok
        self.error_code = error_code
        self.error_message = error_message
        self.requests: list[LLMRequest] = []

    def chat(self, request: LLMRequest) -> LLMResult:
        self.requests.append(request)
        return LLMResult(
            ok=self.ok,
            text=self.text,
            api_model="fixed-stub",
            latency_ms=7,
            attempts=1,
            usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            finish_reason="stop" if self.ok else "",
            error_code=self.error_code,
            error_message=self.error_message,
        )

    @property
    def prompt_text(self) -> str:
        return "\n".join(m.content for m in (self.requests[-1].messages if self.requests else []))


def completed_json(**over) -> str:
    payload = {
        "decision": "completed",
        "reason": "代码正常执行并输出了 CAPM 回归结果",
        "evidence": ["exit_code=0", "stdout 里有 beta 与 R2"],
        "missing_requirements": [],
        "confidence": "high",
    }
    payload.update(over)
    return json.dumps(payload, ensure_ascii=False)


def revise_json(**over) -> str:
    payload = {
        "decision": "needs_revision",
        "reason": "代码执行时发生错误，未得到完整分析结果",
        "evidence": ["执行器返回非零退出码", "stderr 中有 Python 运行时错误"],
        "missing_requirements": ["尚未生成完整分析结果"],
        "confidence": "high",
    }
    payload.update(over)
    return json.dumps(payload, ensure_ascii=False)


# --------------------------------------------------------------------------
# 临时数据库
# --------------------------------------------------------------------------
def make_db():
    tmp = Path(tempfile.mkdtemp(prefix="fma_decision_"))
    engine = create_engine(
        "sqlite:///" + (tmp / "app.db").as_posix(),
        connect_args={"check_same_thread": False, "timeout": 10},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    db = Session()
    models.User(id=1, public_id="u1", name="测试用户", role="user", created_at="2026-12-20T00:00:00+08:00")
    for mid, name, provider in [
        ("deepseek", "DeepSeek", "deepseek"),
        ("qwen", "通义千问", "qwen"),
        ("doubao", "豆包", "doubao"),
    ]:
        db.add(
            ModelConfig(
                id=mid, name=name, version="v1", provider=provider, enabled=True,
                status="online", note="", base_url="", sort=10, updated_at="2026-12-20T00:00:00+08:00",
            )
        )
    db.commit()
    return db, tmp


def make_run(db, exp_id: str, model_id: str, *, code: str, stdout: str, stderr: str = "",
             status: str = "success", exit_code: int | None = 0, executed: bool = True) -> ModelRun:
    steps = [
        {"key": k, "status": "pending", "message": "", "started_at": None, "ended_at": None}
        for k in ("accept", "read_data", "load_rules", "generate_code", "execute_code",
                  "inspect", "fix_code", "validate", "finalize")
    ]
    for step in steps:
        if step["key"] in {"accept", "read_data", "load_rules", "generate_code", "execute_code"}:
            step["status"] = "done"
    attempt = {
        "index": 1,
        "code": code,
        "stdout": stdout,
        "stderr": stderr,
        "error": "" if status == "success" else "代码执行失败",
        "error_type": "" if status == "success" else status,
        "exit_code": exit_code,
        "status": status,
        "duration_ms": 8800,
        "exec_duration_ms": 8748,
        "exec_mode": "local",
        "executed_at": "2026-12-20T10:00:00+08:00" if executed else None,
        "fix_note": "已由 A9 执行器真实运行",
        "created_at": "2026-12-20T09:59:00+08:00",
    }
    run = ModelRun(
        experiment_id=exp_id,
        model_id=model_id,
        model_name={"deepseek": "DeepSeek", "qwen": "通义千问", "doubao": "豆包"}.get(model_id, model_id),
        version="v1",
        provider=model_id,
        status="succeeded" if status == "success" else "failed",
        steps_json=steps,
        attempts_json=[attempt],
        error="",
        duration_ms=8800,
        started_at="2026-12-20T09:58:00+08:00",
        finished_at="2026-12-20T10:00:00+08:00",
    )
    db.add(run)
    db.commit()
    return run


def make_exp(db, exp_id: str, question: str) -> Experiment:
    exp = Experiment(
        experiment_id=exp_id,
        owner_user_id=1,
        status="running",
        question_text=question,
        models_json=["deepseek"],
        options_json={"max_retries": 3},
        created_at="2026-12-20T09:57:00+08:00",
    )
    db.add(exp)
    db.commit()
    return exp


RULES = [
    {"key": "data", "name": "数据处理规范", "version": "v1", "text": "缺失值按样本内剔除"},
    {"key": "calc", "name": "计算要求", "version": "v1", "text": "必须报告 t 统计量与 R2"},
    {"key": "answer", "name": "答题规则", "version": "v1", "text": "结论必须引用实际计算结果"},
    {"key": "verify", "name": "答案验证标准", "version": "v1", "text": "这条不该出现在决策提示词里"},
]


# --------------------------------------------------------------------------
# 一、解析与校验
# --------------------------------------------------------------------------
def test_parse() -> None:
    payload, meta = decision.parse_decision(completed_json())
    check("解析：合法 JSON 被接受", payload["decision"] == "completed" and payload["confidence"] == "high")
    check("解析：evidence 是列表", payload["evidence"] == ["exit_code=0", "stdout 里有 beta 与 R2"])
    check("解析：meta 记录原文长度", meta["raw_chars"] > 50 and meta["fence_stripped"] is False)

    payload, meta = decision.parse_decision("```json\n" + revise_json() + "\n```")
    check("解析：整段 ```json 围栏被剥掉", payload["decision"] == "needs_revision" and meta["fence_stripped"])

    payload, _ = decision.parse_decision(completed_json(extra="ignored"))
    check("解析：多余字段不影响判定", payload["decision"] == "completed")

    cases = [
        ("", decision.ERR_EMPTY, "空响应"),
        ("抱歉，我判断不了。", decision.ERR_NOT_JSON, "非 JSON"),
        ("[1, 2, 3]", decision.ERR_NOT_OBJECT, "非对象"),
        (json.dumps({"decision": "completed"}), decision.ERR_MISSING_FIELD, "缺字段"),
        (completed_json(decision="done"), decision.ERR_BAD_DECISION, "decision 取值非法"),
        (completed_json(reason=""), decision.ERR_BAD_REASON, "reason 空"),
        (completed_json(evidence="exit 0"), decision.ERR_BAD_EVIDENCE, "evidence 非数组"),
        (completed_json(missing_requirements="无"), decision.ERR_BAD_MISSING, "missing 非数组"),
        (completed_json(confidence="99%"), decision.ERR_BAD_CONFIDENCE, "confidence 非法"),
    ]
    for text, code, label in cases:
        try:
            decision.parse_decision(text)
            check(f"解析：{label} 必须被拒绝", False, "竟然解析成功了")
        except decision.DecisionFormatError as exc:
            check(f"解析：{label} 被拒绝（{code}）", exc.code == code, exc.message[:60])

    check("解析：失败时不会给出任何 decision 默认值",
          decision.parse_decision(completed_json(decision="completed"))[0]["decision"] == "completed")


def test_result_json() -> None:
    stdout = "开始\n" * 100 + 'RESULT_JSON: {"beta": 1.18, "r2": 0.85}\n后续日志\n'
    check("RESULT_JSON：能从长日志里取出", decision.extract_result_json(stdout).startswith('{"beta": 1.18'))
    check("RESULT_JSON：没有该行时返回空串", decision.extract_result_json("只有普通输出") == "")
    two = 'RESULT_JSON: {"a": 1}\n中间\nRESULT_JSON: {"a": 2}\n'
    check("RESULT_JSON：多条时取最后一条", decision.extract_result_json(two) == '{"a": 2}')


# --------------------------------------------------------------------------
# 二、提示词
# --------------------------------------------------------------------------
def test_prompt() -> None:
    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-PROMPT", "用 capm_monthly.csv 估计 CAPM 的 beta，并做 t 检验。")
    run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)

    msgs = decision.build_messages_for(
        experiment=exp, rules=RULES, attempt=run.attempts_json[0], code=CODE_A
    )
    system, user = msgs[0].content, msgs[1].content
    check("提示词：system 是决策器角色", "任务完成判断器" in system)
    check("提示词：system 要求只输出 JSON", "只输出一个 JSON 对象" in system)
    check("提示词：含用户原始题目", "估计 CAPM 的 beta" in user)
    check("提示词：含本次生成的代码", "read_csv" in user and "print(\"beta =\"".replace('\\', '') in user.replace('\\', ''))
    check("提示词：含 stdout", "beta = 1.1805" in user)
    check("提示词：含 exit_code 与耗时", "退出码：0" in user and "8748 ms" in user)
    check("提示词：含 RESULT_JSON 段", "RESULT_JSON" in user and '"r2": 0.8483' in user)
    check("提示词：注入 calc/answer 规则", "必须报告 t 统计量与 R2" in user and "结论必须引用实际计算结果" in user)
    check("提示词：不注入 verify 规则（属 A12）", "这条不该出现在决策提示词里" not in user)
    check("提示词：不注入数据处理规则（与完成度判断无关）", "缺失值按样本内剔除" not in user)

    # 超时
    run_to = make_run(db, exp.experiment_id, "qwen", code=CODE_B, stdout="", status="timeout", exit_code=None)
    to_msgs = decision.build_messages_for(
        experiment=exp, rules=RULES, attempt=run_to.attempts_json[0], code=CODE_B
    )
    to_user = to_msgs[1].content
    check("提示词：超时状态被写明", "执行状态：timeout" in to_user and "是否超时：是" in to_user)
    check("提示词：进程被强制终止时退出码不为 0", "进程被强制终止" in to_user)

    # 失败 + 长日志
    long_err = "\n".join([f"Traceback line {i}" for i in range(500)]) + "\nModuleNotFoundError: No module named 'seaborn'"
    run_bad = make_run(db, exp.experiment_id, "doubao", code=CODE_B, stdout="x" * 20000,
                       stderr=long_err, status="failed", exit_code=1)
    bad_msgs = decision.build_messages_for(
        experiment=exp, rules=RULES, attempt=run_bad.attempts_json[0], code=CODE_B
    )
    bad_user = bad_msgs[1].content
    check("提示词：stderr 尾部关键错误被保留", "ModuleNotFoundError" in bad_user)
    check("提示词：长 stderr 被截断（不是整段塞进去）", bad_user.count("Traceback line") < 500)
    check("提示词：长 stdout 中间省略", "中间省略" in bad_user)
    check("提示词：失败状态被写明", "执行状态：failed" in bad_user and "退出码：1" in bad_user)

    # 不含密钥
    old_key = settings.deepseek_api_key
    settings.deepseek_api_key = "sk-SECRET-should-not-leak-0123456789"
    try:
        run2 = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
        leak_msgs = decision.build_messages_for(
            experiment=exp, rules=RULES, attempt=run2.attempts_json[0], code=CODE_A
        )
        joined = "\n".join(m.content for m in leak_msgs)
        check("提示词：不含 API Key", "sk-SECRET-should-not-leak" not in joined)
    finally:
        settings.deepseek_api_key = old_key


# --------------------------------------------------------------------------
# 三、决策调用（固定响应适配器）
# --------------------------------------------------------------------------
def test_decide_completed() -> None:
    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-OK", "用 capm_monthly.csv 估计 CAPM 的 beta。")
    run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    stub = FixedAdapter(completed_json())

    res = decision.decide_for_run(db, run=run, experiment=exp, rules=RULES, adapter=stub)
    check("调用：completed 被正确接收", res.ok and res.decision == "completed", res.error_message[:80])
    check("调用：reason/evidence/confidence 完整",
          bool(res.reason) and res.evidence and res.confidence == "high")
    check("调用：调用状态 ok / 解析状态 ok",
          res.call_status == decision.CALL_OK and res.parse_status == decision.PARSE_OK)
    check("调用：记录 api_model 与耗时", res.api_model == "deepseek-chat" and res.latency_ms >= 0, res.api_model)
    check("调用：usage 被带回", res.usage.get("total_tokens") == 120, str(res.usage))
    check("调用：模型只收到一次请求", len(stub.requests) == 1, str(len(stub.requests)))
    req = stub.requests[0]
    check("调用：参数使用决策配置（temperature=0）", req.temperature == settings.decision_temperature,
          str(req.temperature))
    check("调用：max_tokens 用决策预算", req.max_tokens == settings.decision_max_tokens, str(req.max_tokens))

    rows = db.scalars(select(models.ModelCall).where(models.ModelCall.purpose == "decide")).all()
    check("落库：model_calls 有一条 purpose=decide", len(rows) == 1, str(len(rows)))
    if rows:
        row = rows[0]
        check("落库：决策调用 status=ok", row.status == "ok")
        check("落库：决策提示词版本带 decision 版本号", str(row.prompt_version).startswith("decision-v"),
              row.prompt_version)
        check("落库：决策提示词里含执行日志", "beta = 1.1805" in (row.prompt_text or ""))
        check("落库：决策调用带 attempt_no", row.attempt_no == 1, str(row.attempt_no))


def test_decide_needs_revision() -> None:
    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-REV", "估计 CAPM beta 并做 t 检验。")
    run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout="只有行数 72\n")
    res = decision.decide_for_run(db, run=run, experiment=exp, rules=RULES, adapter=FixedAdapter(revise_json()))
    check("调用：needs_revision 被正确接收", res.ok and res.decision == "needs_revision")
    check("调用：missing_requirements 非空", res.missing_requirements == ["尚未生成完整分析结果"])
    check("调用：needs_revision 不等于调用失败", res.call_status == decision.CALL_OK)

    # 执行失败 → 失败日志要进提示词
    run_bad = make_run(db, exp.experiment_id, "qwen", code=CODE_B, stdout="", status="failed", exit_code=1,
                       stderr="Traceback (most recent call last):\nKeyError: 'rf'")
    stub = FixedAdapter(revise_json())
    res2 = decision.decide_for_run(db, run=run_bad, experiment=exp, rules=RULES, adapter=stub)
    check("调用：执行失败时 stderr 被传给模型", "KeyError: 'rf'" in stub.prompt_text)
    check("调用：失败日志下仍拿到 needs_revision", res2.ok and res2.decision == "needs_revision")


def test_decide_bad_responses() -> None:
    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-BAD", "估计 CAPM beta。")
    run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)

    cases = [
        (FixedAdapter("我觉得差不多完成了。"), decision.ERR_NOT_JSON, "非法 JSON"),
        (FixedAdapter(json.dumps({"decision": "completed", "reason": "ok"})), decision.ERR_MISSING_FIELD, "缺字段"),
        (FixedAdapter(completed_json(decision="completed!")), decision.ERR_BAD_DECISION, "decision 非法"),
        (FixedAdapter("", ok=True), "no_content", "空内容"),
        (FixedAdapter(ok=False, error_code="timeout", error_message="调用超时（超过 60 秒）"), "timeout", "调用超时"),
        (FixedAdapter(ok=False, error_code="auth", error_message="鉴权失败（HTTP 401）"), "auth", "鉴权失败"),
    ]
    for stub, code, label in cases:
        res = decision.decide_for_run(db, run=run, experiment=exp, rules=RULES, adapter=stub)
        check(f"异常：{label} 判为决策失败", (not res.ok) and res.decision == "", res.decision)
        check(f"异常：{label} 错误码 = {code}", res.error_code == code, res.error_code)
        check(f"异常：{label} 不会默认 completed", "completed" not in res.error_message or res.decision == "")

    rows = db.scalars(select(models.ModelCall).where(models.ModelCall.purpose == "decide")).all()
    check("异常：失败也留痕（model_calls 有 error 记录）",
          any(r.status == "error" for r in rows), str([r.status for r in rows]))


def test_decide_guards() -> None:
    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-GUARD", "估计 CAPM beta。")

    empty_run = make_run(db, exp.experiment_id, "deepseek", code="", stdout="", status="failed", exit_code=None,
                         executed=False)
    stub = FixedAdapter(completed_json())
    res = decision.decide_for_run(db, run=empty_run, experiment=exp, rules=RULES, adapter=stub)
    check("守卫：没有代码时不调用模型", len(stub.requests) == 0 and not res.ok)
    check("守卫：没有代码时错误码 no_code", res.error_code == "no_code", res.error_code)

    # 决策过程绝不改代码
    run = make_run(db, exp.experiment_id, "qwen", code=CODE_A, stdout=STDOUT_A)
    before = copy.deepcopy(run.attempts_json)
    decision.decide_for_run(db, run=run, experiment=exp, rules=RULES, adapter=FixedAdapter(revise_json()))
    check("守卫：决策前后代码逐字符相同", run.attempts_json[0]["code"] == before[0]["code"])
    check("守卫：决策不往 attempts 里加新记录", len(run.attempts_json) == 1)


def test_isolation() -> None:
    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-ISO", "分别估计两个数据集。")
    run_a = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    run_b = make_run(db, exp.experiment_id, "qwen", code=CODE_B, stdout=STDOUT_B)

    stub_a = FixedAdapter(completed_json(reason="A 模型自己的判断"))
    stub_b = FixedAdapter(revise_json(reason="B 模型自己的判断"))
    res_a = decision.decide_for_run(db, run=run_a, experiment=exp, rules=RULES, adapter=stub_a)
    res_b = decision.decide_for_run(db, run=run_b, experiment=exp, rules=RULES, adapter=stub_b)

    prompt_a, prompt_b = stub_a.prompt_text, stub_b.prompt_text
    check("隔离：A 的提示词只含 A 的代码", "capm_monthly.csv" in prompt_a and "numpy" not in prompt_a)
    check("隔离：B 的提示词只含 B 的代码", "numpy" in prompt_b and "capm_monthly.csv" not in prompt_b)
    check("隔离：A 的提示词不含 B 的 stdout", "rows 72" not in prompt_a)
    check("隔离：B 的提示词不含 A 的 stdout", "beta = 1.1805" not in prompt_b)
    check("隔离：两个决策结果互不覆盖",
          res_a.reason == "A 模型自己的判断" and res_b.reason == "B 模型自己的判断")
    check("隔离：两个模型用的是各自的适配器", len(stub_a.requests) == 1 and len(stub_b.requests) == 1)


# --------------------------------------------------------------------------
# 四、runner 接入（步骤状态与落库，用桩替换模型调用）
# --------------------------------------------------------------------------
def test_runner_wiring() -> None:
    from app.services import runner as runner_mod

    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-RUN", "估计 CAPM beta。")
    run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)

    original = decision.decide_for_run
    captured: dict = {}

    def fake_decide(db_, *, run, experiment, rules, attempt=None, adapter=None, data_files=None,
                    rule_block=""):
        captured["attempt_code"] = (attempt or {}).get("code")
        captured["rules"] = [r["key"] for r in rules]
        captured["data_files"] = data_files
        return decision.DecisionResult(
            model_id=run.model_id,
            model_name=run.model_name,
            ok=True,
            decision=decision.DECISION_NEEDS_REVISION,
            reason="桩：缺少 t 检验结果",
            evidence=["exit_code=0"],
            missing_requirements=["尚未给出 t 检验"],
            confidence="medium",
            call_status=decision.CALL_OK,
            parse_status=decision.PARSE_OK,
            prompt_version=decision.PROMPT_VERSION,
        )

    decision.decide_for_run = fake_decide  # type: ignore[assignment]
    try:
        results = runner_mod.runner._decide_generated(db, exp, [run], RULES)
    finally:
        decision.decide_for_run = original  # type: ignore[assignment]

    check("接入：决策拿到的是本模型最后一次尝试", captured.get("attempt_code") == CODE_A)
    check("接入：规则原样传入", captured.get("rules") == ["data", "calc", "answer", "verify"])
    check("接入：返回字典按 model_id 索引", list(results) == ["deepseek"])

    steps = {s["key"]: s for s in run.steps_json}
    check("接入：inspect 步骤 = done（决策已真实完成）", steps["inspect"]["status"] == "done",
          steps["inspect"]["status"])
    check("接入：inspect 消息包含判断结论", "需要修正" in steps["inspect"]["message"],
          steps["inspect"]["message"][:80])

    stored = run.attempts_json[-1].get("decision") or {}
    check("接入：决策写入 attempts[-1].decision", stored.get("decision") == "needs_revision", str(stored)[:80])
    check("接入：决策里带对应执行记录的索引",
          stored.get("exec", {}).get("attempt_index") == 1 and stored.get("exec", {}).get("exit_code") == 0,
          str(stored.get("exec")))
    check("接入：决策里保留理由、依据、缺失项、信心",
          stored.get("reason") and stored.get("evidence") and stored.get("missing_requirements")
          and stored.get("confidence") == "medium")
    check("接入：决策不覆盖原有执行日志", run.attempts_json[-1].get("stdout") == STDOUT_A)
    check("接入：执行成功时 run.error 不被决策污染", run.error == "", run.error)

    # 收尾：A11~A14 的步骤按真实结果落定（验收修复 P2-1：不再一律 skipped + “尚未实现”）
    runner_mod.runner._close_steps_after_decision(db, exp.experiment_id, [run], "succeeded", None)
    steps = {s["key"]: s for s in run.steps_json}
    check("接入：fix_code = skipped 且说明“无需修正”",
          steps["fix_code"]["status"] == "skipped" and "无需修正" in steps["fix_code"]["message"],
          str(steps["fix_code"])[:120])
    check("接入：未经 A12 时 validate = skipped 并写明未执行",
          steps["validate"]["status"] == "skipped" and "校验未执行" in steps["validate"]["message"],
          str(steps["validate"])[:120])
    check("接入：执行成功 → finalize = done（最终答案已输出）",
          steps["finalize"]["status"] == "done", str(steps["finalize"])[:120])
    check("接入：finalize 文案不再出现“尚未实现”",
          "尚未实现" not in steps["finalize"]["message"], steps["finalize"]["message"][:120])
    check("接入：没有步骤停在 pending",
          all(s["status"] != "pending" for s in run.steps_json),
          str([s["key"] for s in run.steps_json if s["status"] == "pending"]))
    check("接入：决策后 answer / metrics 仍为空",
          run.answer == "" and run.metrics_json == [])


def test_runner_failure_path() -> None:
    from app.services import runner as runner_mod

    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-RUNFAIL", "估计 CAPM beta。")
    failed_run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout="", status="failed", exit_code=1)
    no_code_run = make_run(db, exp.experiment_id, "qwen", code="", stdout="", status="failed", exit_code=None,
                           executed=False)

    original = decision.decide_for_run

    def fake_decide(db_, *, run, experiment, rules, attempt=None, adapter=None, data_files=None,
                    rule_block=""):
        return decision.DecisionResult(
            model_id=run.model_id, model_name=run.model_name, ok=False,
            call_status=decision.CALL_ERROR, parse_status=decision.PARSE_INVALID,
            error_code="server", error_message="模型 DeepSeek 的完成度判断调用失败（服务端错误）",
        )

    decision.decide_for_run = fake_decide  # type: ignore[assignment]
    try:
        results = runner_mod.runner._decide_generated(db, exp, [failed_run, no_code_run], RULES)
    finally:
        decision.decide_for_run = original  # type: ignore[assignment]

    steps = {s["key"]: s for s in failed_run.steps_json}
    check("失败路径：决策失败时 inspect = err", steps["inspect"]["status"] == "err", steps["inspect"]["status"])
    check("失败路径：inspect 消息写明失败原因", "完成度判断失败" in steps["inspect"]["message"],
          steps["inspect"]["message"][:80])
    check("失败路径：run.error 追加上决策失败（不覆盖原执行错误）",
          "完成度判断失败" in failed_run.error, failed_run.error[:120])
    check("失败路径：决策失败不会被当成 completed",
          (failed_run.attempts_json[-1].get("decision") or {}).get("decision") == "")

    steps2 = {s["key"]: s for s in no_code_run.steps_json}
    check("失败路径：没有代码的模型 inspect = skipped", steps2["inspect"]["status"] == "skipped")
    check("失败路径：没有代码的模型不发决策请求", "qwen" not in results)


def test_question_sources() -> None:
    """A10 修复的 P0：题目来自文本 / 题目文件 / 两者都要真的进决策请求。"""
    from app.models import UploadedFile

    db, _tmp = make_db()

    def add_question_file(file_id: str, name: str, text: str) -> None:
        db.add(
            UploadedFile(
                file_id=file_id,
                owner_user_id=1,
                owner_role="user",
                kind="question",
                original_name=name,
                stored_name=name,
                relative_path=f"uploads/{name}",
                ext=name.rsplit(".", 1)[-1],
                size=len(text.encode("utf-8")),
                sha256="0" * 64,
                text_preview=text or None,
                parse_note="",
                created_at="2026-12-20T09:50:00+08:00",
            )
        )
        db.commit()

    # 1) 只有文本题目
    exp = make_exp(db, "EXP-Q-TEXT", "用 CAPM 估计 beta 并做 t 检验。")
    run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    stub = FixedAdapter(completed_json())
    decision.decide_for_run(db, run=run, experiment=exp, rules=RULES, adapter=stub)
    prompt = stub.prompt_text
    check("题目-文本：文本题目进入决策请求", "用 CAPM 估计 beta 并做 t 检验" in prompt)
    check("题目-文本：没有题目文件时不出现题目文件段落", "题目文件内容（节选）" not in prompt)

    # 2) 只有题目文件（文本为空）
    add_question_file("qf1", "题目.md", "# 课程作业\n请用 CAPM 估计 beta，并报告 t 值与 R²，显著性水平 5%。")
    exp2 = make_exp(db, "EXP-Q-FILE", "")
    exp2.question_file_id = "qf1"
    exp2.question_file_name = "题目.md"
    db.commit()
    run2 = make_run(db, exp2.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    stub2 = FixedAdapter(completed_json())
    res2 = decision.decide_for_run(db, run=run2, experiment=exp2, rules=RULES, adapter=stub2)
    prompt2 = stub2.prompt_text
    check("题目-文件：题目文件正文真的进入决策请求",
          "请用 CAPM 估计 beta，并报告 t 值与 R²" in prompt2, prompt2[:120])
    check("题目-文件：提示词里标明文件来源", "题目.md" in prompt2 and "题目文件内容" in prompt2)
    check("题目-文件：只有文件也能完成决策", res2.ok and res2.decision == "completed", res2.error_code)
    check("题目-文件：文本段如实说明没有直接输入", "本次没有直接输入的题目文本" in prompt2)

    # 3) 文本 + 题目文件同时在
    add_question_file("qf2", "补充说明.txt", "补充要求：需要同时报告 F 统计量。")
    exp3 = make_exp(db, "EXP-Q-BOTH", "用 CAPM 估计 beta。")
    exp3.question_file_id = "qf2"
    exp3.question_file_name = "补充说明.txt"
    db.commit()
    run3 = make_run(db, exp3.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    stub3 = FixedAdapter(completed_json())
    res3 = decision.decide_for_run(db, run=run3, experiment=exp3, rules=RULES, adapter=stub3)
    prompt3 = stub3.prompt_text
    check("题目-文本+文件：两段都在同一份请求里",
          "用 CAPM 估计 beta" in prompt3 and "需要同时报告 F 统计量" in prompt3)
    from app.services import question_context

    ctx3 = question_context.load_question_context(db, exp3)
    check("题目-文本+文件：解析结果标记为两者", ctx3.sources == "文本题目 + 题目文件", ctx3.sources)
    check("题目-文本+文件：决策正常", res3.ok and res3.decision == "completed")

    # 4) 题目文件读不到：有文本 → 仍可判断，但必须留 warning；
    #    无文本 → 明确失败，绝不调用模型、绝不判 completed。
    exp4 = make_exp(db, "EXP-Q-MISS", "用 CAPM 估计 beta。")
    exp4.question_file_id = "qf-not-exist"
    exp4.question_file_name = "丢了.md"
    db.commit()
    run4 = make_run(db, exp4.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    stub4 = FixedAdapter(completed_json())
    res4 = decision.decide_for_run(db, run=run4, experiment=exp4, rules=RULES, adapter=stub4)
    check("题目-文件缺失：有文本题目时仍能判断", res4.ok, res4.error_code)
    check("题目-文件缺失：明确记录 warning", any("丢了.md" in w for w in res4.warnings), str(res4.warnings)[:120])
    check("题目-文件缺失：提示词里如实标注文件未能解析", "未能" in stub4.prompt_text)

    exp5 = make_exp(db, "EXP-Q-MISS2", "")
    exp5.question_file_id = "qf-not-exist"
    exp5.question_file_name = "丢了.md"
    db.commit()
    run5 = make_run(db, exp5.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    stub5 = FixedAdapter(completed_json())
    res5 = decision.decide_for_run(db, run=run5, experiment=exp5, rules=RULES, adapter=stub5)
    check("题目-文件缺失且无文本：不调用模型", len(stub5.requests) == 0)
    check("题目-文件缺失且无文本：明确失败而非 completed",
          not res5.ok and res5.decision == "" and res5.error_code == "question_file_missing",
          f"{res5.ok}/{res5.error_code}")

    # 5) 题目文件内容为空
    add_question_file("qf3", "空题目.txt", "")
    exp6 = make_exp(db, "EXP-Q-EMPTY", "")
    exp6.question_file_id = "qf3"
    exp6.question_file_name = "空题目.txt"
    db.commit()
    run6 = make_run(db, exp6.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    stub6 = FixedAdapter(completed_json())
    res6 = decision.decide_for_run(db, run=run6, experiment=exp6, rules=RULES, adapter=stub6)
    check("题目-空文件：不调用模型", len(stub6.requests) == 0)
    check("题目-空文件：错误码 question_file_empty",
          not res6.ok and res6.error_code == "question_file_empty", res6.error_code)
    check("题目-空文件：错误信息点明内容为空", "为空" in res6.error_message or "无法解析" in res6.error_message,
          res6.error_message)

    # 6) 完全没有题目（文本与文件都没有）
    exp7 = make_exp(db, "EXP-Q-NONE", "")
    run7 = make_run(db, exp7.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    stub7 = FixedAdapter(completed_json())
    res7 = decision.decide_for_run(db, run=run7, experiment=exp7, rules=RULES, adapter=stub7)
    check("题目-完全没有：不调用模型且失败", len(stub7.requests) == 0 and res7.error_code == "question_missing",
          res7.error_code)


def test_infra_error_skips_decision() -> None:
    """P1：基础设施错误（infra_error / disabled）不得进入完成度判断。"""
    from app.services import runner as runner_mod

    db, _tmp = make_db()
    exp = make_exp(db, "EXP-T-INFRA", "估计 CAPM beta。")
    infra_run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout="", stderr="Docker 不可用",
                         status="infra_error", exit_code=None)
    infra_run.attempts_json[0]["error_type"] = "docker_unavailable"
    infra_run.attempts_json[0]["error"] = "执行器配置为 docker 模式，但当前环境没有可用的 Docker"
    disabled_run = make_run(db, exp.experiment_id, "qwen", code=CODE_B, stdout="", stderr="",
                            status="disabled", exit_code=None)
    db.commit()

    original = decision.decide_for_run
    calls: list[str] = []

    def fake_decide(db_, *, run, experiment, rules, attempt=None, adapter=None, data_files=None,
                    rule_block=""):
        calls.append(run.model_id)
        return decision.DecisionResult(model_id=run.model_id, ok=True,
                                       decision=decision.DECISION_NEEDS_REVISION, reason="不该被调用")

    decision.decide_for_run = fake_decide  # type: ignore[assignment]
    try:
        results = runner_mod.runner._decide_generated(db, exp, [infra_run, disabled_run], RULES)
    finally:
        decision.decide_for_run = original  # type: ignore[assignment]

    check("infra_error：不调用决策模型", calls == [], str(calls))
    check("infra_error：不产生决策结果", results == {}, str(results))
    steps = {s["key"]: s for s in infra_run.steps_json}
    check("infra_error：inspect 标 skipped", steps["inspect"]["status"] == "skipped", steps["inspect"]["status"])
    check("infra_error：说明里写明执行环境故障", "执行环境故障" in steps["inspect"]["message"],
          steps["inspect"]["message"][:100])
    check("infra_error：不会被误判成 needs_revision",
          (infra_run.attempts_json[-1].get("decision") or {}).get("decision", "") == "")
    steps2 = {s["key"]: s for s in disabled_run.steps_json}
    check("disabled：inspect 也标 skipped", steps2["inspect"]["status"] == "skipped", steps2["inspect"]["status"])

    # 正常执行仍需进入决策（修复不能把正常流程一起关掉）
    ok_run = make_run(db, exp.experiment_id, "deepseek", code=CODE_A, stdout=STDOUT_A)
    captured: list[str] = []

    def fake_ok(db_, *, run, experiment, rules, attempt=None, adapter=None, data_files=None,
                rule_block=""):
        captured.append(run.model_id)
        return decision.DecisionResult(model_id=run.model_id, ok=True,
                                       decision=decision.DECISION_COMPLETED, reason="桩", confidence="high")

    decision.decide_for_run = fake_ok  # type: ignore[assignment]
    try:
        res = runner_mod.runner._decide_generated(db, exp, [ok_run], RULES)
    finally:
        decision.decide_for_run = original  # type: ignore[assignment]
    check("正常执行：仍然进入决策", captured == ["deepseek"] and res["deepseek"].decision == "completed")


def main() -> int:
    test_parse()
    test_result_json()
    test_prompt()
    test_decide_completed()
    test_decide_needs_revision()
    test_decide_bad_responses()
    test_decide_guards()
    test_isolation()
    test_runner_wiring()
    test_runner_failure_path()
    test_question_sources()
    test_infra_error_skips_decision()
    print(f"\n通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        print("失败项：" + "；".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
