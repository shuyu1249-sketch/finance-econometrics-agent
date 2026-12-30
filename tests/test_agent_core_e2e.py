"""Agent 核心能力端到端测试（真实后端进程 + 真实 Python 执行器 + 本地大模型桩）。

⚠️ 重要区分（请不要把它当成真实模型验证）：
  - 真实：FastAPI 后端、SQLite 库与迁移、文件上传、A9 执行器（local 安全模式）、A10 决策链、
    A11 修复、A12 独立校验、A13 结果视图、A14 记录/导出、新增的长上下文/追问/重规划/监控模块；
  - 桩：所有大模型回复由 tests/test_fix_e2e.py 的本地 OpenAI 协议桩返回，**不是在线模型**；
  - 真实在线模型验证见 tools/real_agent_core_check.py。

覆盖：
  S1 信息充分 + 长题目 → 直接执行、长上下文分块/摘要/按阶段检索、A14 可追溯、监控有 token/耗时
  S2 信息略缺 → 按默认口径执行并在记录里声明默认值（不打断用户）
  S3 缺因变量 → 暂停 awaiting_input（不是失败）→ POST /clarify 补充 → 继续同一任务并跑完
  S4 数据结构/变量错误 → 触发重新规划（记录原因/原方案/新方案），A12 仍独立校验、不假装成功
  S5 重启后端 → 原历史记录与 agent_core 快照仍完整可读

运行：
    .\\.venv\\Scripts\\python.exe tests/test_agent_core_e2e.py
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
for path in (str(ROOT), str(TESTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import httpx  # noqa: E402
import test_fix_e2e as harness  # noqa: E402  复用桩服务与后端进程管理

PASS = 0
FAIL = 0
FAILS: list[str] = []

TERMINAL = {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAIL += 1
        FAILS.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))


CAPM_Q = (
    "使用数据文件中的 stock_ret 与 mkt_ret 估计 CAPM 单因子模型，"
    "计算 alpha、beta、t 统计量、p 值与 R2，并解释 beta 的含义。"
)
VAGUE_Q = "帮我做回归分析，看看股票收益和市场的关系。"

CODE_CAPM = '''import json
import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("capm_monthly.csv").dropna()
df["ex"] = df["stock_ret"] - df["rf"]
df["mex"] = df["mkt_ret"] - df["rf"]
res = sm.OLS(df["ex"], sm.add_constant(df["mex"])).fit()
out = {
    "alpha": float(res.params.iloc[0]),
    "beta": float(res.params.iloc[1]),
    "t_beta": float(res.tvalues.iloc[1]),
    "p_beta": float(res.pvalues.iloc[1]),
    "r2": float(res.rsquared),
    "n": int(res.nobs),
    "conclusion": "beta 显著为正，市场因子能解释大部分波动",
}
print("样本量 n =", int(res.nobs))
print("RESULT_JSON: " + json.dumps(out, ensure_ascii=False))
'''


def make_noisy_csv() -> bytes:
    rng = random.Random(20261223)
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, 61):
        mkt = 0.003 + 0.0004 * i + rng.gauss(0, 0.01)
        stock = 0.001 + 1.15 * mkt + rng.gauss(0, 0.015)
        rows.append(f"2019-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},{stock:.6f},{mkt:.6f},0.002000")
    return ("\n".join(rows) + "\n").encode("utf-8")


def long_question() -> str:
    appendix = (
        "\n\n## 研究说明（长文档，用于验证长上下文处理）\n"
        "变量定义：因变量为 stock_ret（个股日收益率），自变量为 mkt_ret（市场组合日收益率），"
        "无风险利率列为 rf。样本区间 2019-01 至 2023-12，缺失值需声明，不得静默丢行。\n"
        "分析约束：显著性水平 0.05，标准误按规则默认口径，结论必须给出经济含义与局限。\n"
    )
    filler = "补充背景：本文关注市场风险溢价的时变特征，相关文献讨论了 beta 的稳定性与样本选择问题。" * 120
    return CAPM_Q + appendix + filler


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def new_session(base: str) -> tuple[str, dict]:
    with httpx.Client(timeout=30) as c:
        token = c.post(f"{base}/api/auth/session", json={}).json().get("token", "")
    return token, _headers(token)


def submit(base: str, token: str, question: str, *, data: bytes | None = None) -> str:
    with httpx.Client(timeout=60) as c:
        up = c.post(
            f"{base}/api/files", headers=_headers(token),
            files={"file": ("capm_monthly.csv", data or make_noisy_csv(), "text/csv")},
            data={"kind": "data"},
        )
        up.raise_for_status()
        created = c.post(f"{base}/api/experiment", headers=_headers(token), json={
            "question": {"text": question},
            "data_files": [{"file_id": up.json()["file_id"]}],
            "models": ["deepseek"],
            "options": {"max_retries": 3},
        })
        created.raise_for_status()
        return created.json().get("experiment_id") or created.json().get("id")


def wait_for(base: str, token: str, exp_id: str, statuses: set[str], timeout: int = 300) -> dict:
    deadline = time.time() + timeout
    snap: dict = {}
    while time.time() < deadline:
        with httpx.Client(timeout=30) as c:
            snap = c.get(f"{base}/api/experiment/{exp_id}", headers=_headers(token)).json()
        status = snap.get("status") or (snap.get("experiment") or {}).get("status")
        if status in statuses:
            snap["_id"] = exp_id
            return snap
        time.sleep(0.4)
    raise RuntimeError(f"任务 {exp_id} 在 {timeout}s 内未进入 {statuses}："
                       f"{json.dumps(snap, ensure_ascii=False)[:400]}")


def get_record(base: str, token: str, exp_id: str) -> dict:
    with httpx.Client(timeout=60) as c:
        r = c.get(f"{base}/api/experiment/{exp_id}/record", headers=_headers(token))
        r.raise_for_status()
        return r.json()


def db_row(db_path: Path, exp_id: str) -> dict:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT status, record_state, question_text, context_json, clarify_json, replan_json, runtime_json"
            " FROM experiments WHERE experiment_id=?", (exp_id,)
        ).fetchone()
        return {k: row[k] for k in row.keys()} if row else {}
    finally:
        con.close()


# ==========================================================================
def s1_long_context_and_runtime(be: harness.Backend) -> dict:
    print("\n=== S1：信息充分 + 长上下文 + 运行监控 ===")
    harness.StubState.reset(models=["stub-deepseek"])
    harness.StubState.codegen["stub-deepseek"] = [CODE_CAPM]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE, harness.DONE]

    token, _ = new_session(be.base)
    exp_id = submit(be.base, token, long_question())
    snap = wait_for(be.base, token, exp_id, TERMINAL)
    check("S1 任务正常结束（不因缺失信息被打断）", snap.get("status") in {"succeeded", "partial"},
          str(snap.get("status")))

    agent = (snap.get("agent") or {})
    ctx = agent.get("context") or {}
    check("S1 详情接口暴露长上下文状态", ctx.get("enabled") is True and int(ctx.get("chunk_count") or 0) > 1,
          json.dumps({"enabled": ctx.get("enabled"), "chunks": ctx.get("chunk_count")}, ensure_ascii=False))
    check("S1 详情接口暴露追问结论（默认口径）", str((agent.get("clarify") or {}).get("level")) in
          {"defaults", "sufficient"}, str((agent.get("clarify") or {}).get("level")))

    gen = [r for r in harness.StubState.of_kind("codegen") if r["model"] == "stub-deepseek"]
    check("S1 代码生成提示词包含按阶段检索片段与来源标注",
          bool(gen) and "[来源：" in gen[0]["prompt"] and "长上下文检索片段" in gen[0]["prompt"],
          (gen[0]["prompt"][-500:] if gen else "无调用"))
    check("S1 检索片段保留关键变量定义（stock_ret / mkt_ret）",
          bool(gen) and "stock_ret" in gen[0]["prompt"] and "mkt_ret" in gen[0]["prompt"])

    rec = get_record(be.base, token, exp_id)
    core = rec.get("agent_core") or {}
    check("S1 A14 记录 agent_core 已写入", core.get("recorded") is True and core.get("version") == "agent-core-v1",
          str(core.get("version")))
    c = core.get("context") or {}
    check("S1 记录含分块索引与摘要（原文不落库）",
          c.get("enabled") is True and bool(c.get("summary")) and bool(c.get("chunks")),
          f"chunks={c.get('chunk_count')} summary_keys={list((c.get('summary') or {}))[:6]}")
    check("S1 记录明确给出原文追溯说明", bool(c.get("trace_note")), str(c.get("trace_note"))[:80])
    check("S1 记录含采纳的默认口径", bool((core.get("clarify") or {}).get("defaults")))

    rt = core.get("runtime") or {}
    totals = rt.get("totals") or {}
    models = rt.get("models") or []
    check("S1 记录模型调用次数与 token 用量", int(totals.get("calls") or 0) >= 1 and int(totals.get("tokens") or 0) > 0,
          json.dumps(totals, ensure_ascii=False))
    check("S1 记录每次调用的耗时", bool(models) and models[0].get("avg_latency_ms") is not None,
          str(models[:1])[:200])
    check("S1 记录上下文与执行器状态", (rt.get("context") or {}).get("enabled") is True
          and (rt.get("executor") or {}).get("mode") in {"local", "docker"},
          json.dumps(rt.get("executor") or {}, ensure_ascii=False))
    check("S1 动态策略有原因说明（monitor）", bool(rt.get("strategies")), str(rt.get("strategies"))[:160])

    with httpx.Client(timeout=60) as cl:
        exported = cl.get(f"{be.base}/api/experiment/{exp_id}/export", headers=_headers(token)).json()
    text = json.dumps(exported, ensure_ascii=False)
    check("S1 导出 JSON 含 agent_core", '"agent_core"' in text and '"agent-core-v1"' in text)
    check("S1 导出不含 API Key / Bearer", "sk-" not in text and "Bearer " not in text)
    return {"exp_id": exp_id, "token": token}


def s2_defaults(be: harness.Backend) -> str:
    print("\n=== S2：信息略缺 → 按默认口径执行并声明 ===")
    harness.StubState.reset(models=["stub-deepseek"])
    harness.StubState.codegen["stub-deepseek"] = [CODE_CAPM]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE, harness.DONE]
    token, _ = new_session(be.base)
    exp_id = submit(be.base, token, CAPM_Q)
    snap = wait_for(be.base, token, exp_id, TERMINAL)
    agent = snap.get("agent") or {}
    check("S2 没有触发追问（信息足够定位变量）", (agent.get("clarify") or {}).get("level") != "ask",
          str((agent.get("clarify") or {}).get("level")))
    check("S2 任务正常结束", snap.get("status") in {"succeeded", "partial"}, str(snap.get("status")))
    rec = get_record(be.base, token, exp_id)
    defaults = (rec.get("agent_core") or {}).get("clarify", {}).get("defaults") or []
    check("S2 记录明确列出默认值（不是悄悄假设）", len(defaults) >= 1, str(defaults[:2])[:200])
    return exp_id


def s3_ask_and_resume(be: harness.Backend) -> str:
    print("\n=== S3：关键信息缺失 → 暂停追问 → 补充后继续原任务 ===")
    harness.StubState.reset(models=["stub-deepseek"])
    harness.StubState.codegen["stub-deepseek"] = [CODE_CAPM]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE, harness.DONE]

    token, _ = new_session(be.base)
    exp_id = submit(be.base, token, VAGUE_Q)
    snap = wait_for(be.base, token, exp_id, {"awaiting_input"}, timeout=120)
    check("S3 缺因变量时暂停为 awaiting_input（不是 failed）", snap.get("status") == "awaiting_input",
          str(snap.get("status")))
    questions = ((snap.get("agent") or {}).get("clarify") or {}).get("questions") or []
    check("S3 追问内容出现在详情接口", bool(questions) and any(q.get("id") == "dependent_variable" for q in questions),
          str([q.get("id") for q in questions]))
    check("S3 追问时尚未调用代码生成模型", not harness.StubState.of_kind("codegen"),
          f"codegen_calls={len(harness.StubState.of_kind('codegen'))}")
    row = db_row(be.db_path, exp_id)
    check("S3 数据库状态一致（awaiting_input / 记录为等待补充，未记成失败）",
          row.get("status") == "awaiting_input" and row.get("record_state") == "waiting",
          f"{row.get('status')}/{row.get('record_state')}")
    oc = snap.get("outcome") or {}
    check("S3 任务结论标为等待补充，而不是失败或仍在计算",
          oc.get("code") == "awaiting_input" and "等待" in str(oc.get("label")), str(oc)[:160])

    with httpx.Client(timeout=30) as c:
        listing = c.get(f"{be.base}/api/experiments", params={"page": 1, "size": 20, "status": "awaiting_input"},
                        headers=_headers(token)).json()
    ids = [it.get("experiment_id") or it.get("id") for it in (listing.get("items") or [])]
    check("S3 历史列表可按“等待补充信息”筛选到该任务", exp_id in ids, str(ids[:5]))

    with httpx.Client(timeout=30) as c:
        r = c.post(f"{be.base}/api/experiment/{exp_id}/clarify", headers=_headers(token), json={
            "answers": [
                {"id": "dependent_variable", "question": "请指定因变量（被解释变量）是哪一列？",
                 "answer": "因变量是 stock_ret，自变量是 mkt_ret，用 rf 计算超额收益"},
            ]
        })
    check("S3 提交补充信息成功", r.status_code == 200, str(r.status_code) + " " + r.text[:120])
    check("S3 补充后状态回到 queued（续跑原任务）", r.json().get("status") == "queued", str(r.json())[:160])

    snap2 = wait_for(be.base, token, exp_id, TERMINAL)
    check("S3 续跑后任务正常结束（不是重新建任务）", snap2.get("status") in {"succeeded", "partial"},
          str(snap2.get("status")))
    row2 = db_row(be.db_path, exp_id)
    check("S3 原始题目保留并追加补充说明", "【用户补充说明（第 1 轮）】" in (row2.get("question_text") or "")
          and VAGUE_Q in (row2.get("question_text") or ""), (row2.get("question_text") or "")[-120:])
    clarify_state = json.loads(row2.get("clarify_json") or "{}")
    history = clarify_state.get("history") or []
    check("S3 追问与回答写入 clarify_json", len(history) == 1 and history[0]["answers"][0]["answer"].startswith("因变量"),
          json.dumps(history[:1], ensure_ascii=False)[:200])

    rec = get_record(be.base, token, exp_id)
    hist = ((rec.get("agent_core") or {}).get("clarify") or {}).get("history") or []
    check("S3 A14 记录可追溯追问轮次", bool(hist) and hist[-1].get("round") == 1, str(len(hist)))
    with httpx.Client(timeout=60) as cl:
        text = json.dumps(cl.get(f"{be.base}/api/experiment/{exp_id}/export", headers=_headers(token)).json(),
                          ensure_ascii=False)
    check("S3 导出包含追问问答且不含密钥", "stock_ret" in text and "sk-" not in text and "Bearer " not in text)
    return exp_id


def s4_replan(be: harness.Backend) -> str:
    print("\n=== S4：变量/数据结构错误 → 重新规划（A12 仍独立校验） ===")
    harness.StubState.reset(models=["stub-deepseek"])
    harness.StubState.codegen["stub-deepseek"] = [CODE_CAPM, CODE_CAPM]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE, harness.DONE, harness.DONE]

    question = (
        "请使用 ret_stock 与 mkt_ret 估计 CAPM 单因子模型，计算 beta 与 t 统计量。"
    )
    token, _ = new_session(be.base)
    exp_id = submit(be.base, token, question)
    snap = wait_for(be.base, token, exp_id, TERMINAL)
    check("S4 缺列时如实结束（不假装成功）", snap.get("status") == "partial", str(snap.get("status")))

    row = db_row(be.db_path, exp_id)
    replan_state = json.loads(row.get("replan_json") or "{}")
    events = replan_state.get("events") or []
    check("S4 触发了重新规划并记录次数", int(replan_state.get("count") or 0) == 1 and len(events) >= 1,
          f"count={replan_state.get('count')} events={len(events)}")
    ev = events[0] if events else {}
    check("S4 记录触发原因与错误类型", ev.get("error_type") == "data_structure" and bool(ev.get("reason")),
          f"{ev.get('error_type')}｜{str(ev.get('reason'))[:80]}")
    adj = ev.get("adjustment") or {}
    check("S4 记录原方案与新方案", "old_methods" in adj and "new_methods" in adj and bool(adj.get("changes")),
          json.dumps(adj, ensure_ascii=False)[:200])
    check("S4 新方案带上真实列名（可执行）",
          any("stock_ret" in x for x in (adj.get("data_notes") or [])), str(adj.get("data_notes"))[:160])
    check("S4 记录本次重规划的执行结果", str(ev.get("status")) in {"succeeded", "failed", "executed"},
          str(ev.get("status")))

    gen = [r for r in harness.StubState.of_kind("codegen") if r["model"] == "stub-deepseek"]
    check("S4 重规划确实重新调用了代码生成", len(gen) >= 2, f"codegen_calls={len(gen)}")
    check("S4 重规划提示词包含“换路线”要求与新方案",
          len(gen) >= 2 and "自动重新规划" in gen[-1]["prompt"] and "新方案方法" in gen[-1]["prompt"],
          (gen[-1]["prompt"][-400:] if gen else "无调用"))

    rec = get_record(be.base, token, exp_id)
    check("S4 A14 记录含重规划事件", bool((((rec.get("agent_core") or {}).get("replan") or {}).get("events"))))
    atts = rec.get("attempts") or []
    check("S4 产生了一次 generated_by=replan 的真实执行尝试",
          any(a.get("generated_by") == "replan" and a.get("status") for a in atts),
          str([(a.get("attempt_no"), a.get("generated_by"), a.get("status")) for a in atts]))
    vals = [v for v in (rec.get("validations") or []) if v.get("model_id") == "deepseek"]
    rep = max(vals, key=lambda v: int(v.get("version_no") or 0)) if vals else {}
    check("S4 A12 独立校验仍然存在且如实判失败", rep.get("validation_status") == "failed",
          str(rep.get("validation_status")))
    check("S4 A12 指出缺失变量 ret_stock",
          any("ret_stock" in str(c.get("name")) for c in rep.get("checks") or []),
          str([c.get("name") for c in rep.get("checks") or [] if c.get("status") == "failed"])[:200])
    check("S4 没有第二次同类型重规划（同模型同错误只重规划一次）",
          int(json.loads(db_row(be.db_path, exp_id).get("replan_json") or "{}").get("count") or 0) == 1,
          "ok")
    return exp_id


def s5_restart(be: harness.Backend, stub: harness.Stub, exp_ids: list[str]) -> None:
    print("\n=== S5：重启后端 → 历史记录仍完整 ===")
    be.stop()
    be2 = harness.Backend(stub.base)
    be2.tmp = be.tmp
    be2.db_path = be.db_path
    be2.start()
    try:
        with httpx.Client(timeout=30) as c:
            token = c.post(f"{be2.base}/api/auth/login",
                           json={"username": "admin", "password": "admin123456"}).json().get("token", "")
        check("S5 重启后管理员可登录", bool(token))
        for exp_id in exp_ids:
            rec = get_record(be2.base, token, exp_id)
            core = rec.get("agent_core") or {}
            check(f"S5 重启后 {exp_id} 记录仍可读", bool((rec.get("experiment") or {}).get("experiment_id")),
                  str((rec.get("experiment") or {}).get("record_state")))
            check(f"S5 重启后 {exp_id} 的 agent_core 仍在", core.get("recorded") is True,
                  str(core.get("version")))
        with httpx.Client(timeout=30) as c:
            listing = c.get(f"{be2.base}/api/experiments", params={"page": 1, "size": 50, "admin": 1},
                            headers=_headers(token)).json()
        ids = [it.get("experiment_id") or it.get("id") for it in (listing.get("items") or [])]
        check("S5 历史列表包含重启前任务", all(x in ids for x in exp_ids), f"{len(ids)} 条")
    finally:
        be2.stop()


def main() -> int:
    print("Agent 核心能力端到端测试（真实后端 + 真实执行器 + 本地模型桩）")
    print("注意：模型回复来自本地桩，不是在线真实模型；真实模型见 tools/real_agent_core_check.py")
    stub = harness.Stub().start()
    be = harness.Backend(stub.base).start()
    try:
        s1 = s1_long_context_and_runtime(be)
        s2 = s2_defaults(be)
        s3 = s3_ask_and_resume(be)
        s4 = s4_replan(be)
        s5_restart(be, stub, [s1["exp_id"], s2, s3, s4])
    finally:
        be.stop()
        stub.stop()

    print("\n" + "=" * 60)
    print(f"通过 {PASS} 项，失败 {FAIL} 项")
    if FAILS:
        print("失败项：" + "；".join(FAILS))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
