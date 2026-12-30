"""规则 V2.0 接入端到端测试（真实后端进程 + 真实 Python 执行器 + 本地大模型桩）。

⚠️ 重要区分：
  - 后端、数据库、文件上传、A9 Python 执行器、A10 决策链、A11 修复、A12 校验、A14 记录：**真实运行**；
  - 大模型（代码生成/完成度判断/修复）：由 tests/test_fix_e2e.py 里的本地 OpenAI 协议桩提供，
    属于链路测试，**不代表真实模型调用**；真实模型调用见 tools/real_rules_v2_check.py。

覆盖：
  E1 规则评估落库 + 三步提示词都带上规则块
  E2 A12 合并规则核对、A14 记录/导出可查规则快照
  E3 阻塞性信息（要数据分析但没有数据文件）→ 明确终止，不进入代码生成
  E4 连续 3 次修复仍失败 → 达到上限并给出终止说明
  E5 重启后端后历史记录仍完整（规则快照可读）

运行：
    .\\.venv\\Scripts\\python.exe tests/test_rules_v2_e2e.py
"""

from __future__ import annotations

import json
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


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAIL += 1
        FAILS.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))


def token_of(base: str, admin: bool = False) -> str:
    with httpx.Client(timeout=20) as c:
        if admin:
            return c.post(f"{base}/api/auth/login",
                          json={"username": "admin", "password": "admin123456"}).json().get("token", "")
        return c.post(f"{base}/api/auth/session", json={}).json().get("token", "")


def get_json(url: str, token: str) -> dict:
    with httpx.Client(timeout=60) as c:
        r = c.get(url, headers={"Authorization": f"Bearer {token}"})
        r.raise_for_status()
        return r.json()


def db_rule_plan(db_path: Path, exp_id: str) -> dict:
    con = sqlite3.connect(db_path)
    try:
        con.row_factory = sqlite3.Row
        row = con.execute("select rule_plan_json, status, validation_json from experiments where experiment_id=?",
                          (exp_id,)).fetchone()
        return {
            "rule_plan": json.loads(row["rule_plan_json"]) if row and row["rule_plan_json"] else None,
            "status": row["status"] if row else "",
            "validation": json.loads(row["validation_json"]) if row and row["validation_json"] else {},
        }
    finally:
        con.close()


CAPM_Q = (
    "使用数据文件中的 stock_ret 与 mkt_ret 估计 CAPM 单因子模型，"
    "计算 alpha、beta、t 统计量、p 值与 R2，并解释 beta 的含义。"
)


def make_noisy_csv() -> bytes:
    """带噪声的 CAPM 月度数据（真实可回归，避免完全共线导致 t 统计量数值爆炸）。"""
    import random

    rng = random.Random(20261222)
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, 61):
        mkt = 0.003 + 0.0004 * i + rng.gauss(0, 0.01)
        stock = 0.001 + 1.15 * mkt + rng.gauss(0, 0.015)
        rows.append(f"2019-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},{stock:.6f},{mkt:.6f},0.002000")
    return ("\n".join(rows) + "\n").encode("utf-8")

# 真实可执行的 CAPM 代码（statsmodels OLS，报 alpha/beta/t/p/R²，供 A12 独立重算）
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


# ==========================================================================
def submit_with_data(base: str, *, models: list[str], question: str, max_retries: int = 3,
                     timeout: int = 240) -> dict:
    """与 harness.submit 相同，但换成带噪声的 CAPM 数据（真实可回归）。"""
    with httpx.Client(timeout=60) as client:
        token = client.post(f"{base}/api/auth/session", json={}).json().get("token", "")
        headers = {"Authorization": f"Bearer {token}"}
        up = client.post(
            f"{base}/api/files", headers=headers,
            files={"file": ("capm_monthly.csv", make_noisy_csv(), "text/csv")},
            data={"kind": "data"},
        )
        up.raise_for_status()
        created = client.post(f"{base}/api/experiment", headers=headers, json={
            "question": {"text": question},
            "data_files": [{"file_id": up.json()["file_id"]}],
            "models": models,
            "options": {"max_retries": max_retries},
        })
        created.raise_for_status()
        exp_id = created.json().get("experiment_id") or created.json().get("id")
        deadline = time.time() + timeout
        snap: dict = {}
        while time.time() < deadline:
            snap = client.get(f"{base}/api/experiment/{exp_id}", headers=headers).json()
            status = snap.get("status") or (snap.get("experiment") or {}).get("status")
            if status in {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}:
                snap["_id"] = exp_id
                return snap
            time.sleep(0.4)
        raise RuntimeError(f"任务 {exp_id} 未在 {timeout}s 内结束")


# ==========================================================================
def scenario_success(be) -> dict:
    print("\n=== E1：规则评估落库 + 三步提示词带规则块 ===")
    harness.StubState.reset()
    harness.StubState.codegen["stub-deepseek"] = [CODE_CAPM]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE]

    snap = submit_with_data(be.base, models=["deepseek"], question=CAPM_Q)
    exp_id = snap["_id"]
    run = harness.run_of(snap, "deepseek")
    steps = harness.steps_of(run)

    check("E1 任务成功结束", snap.get("status") == "succeeded", str(snap.get("status")))
    load_msg = str((steps.get("load_rules") or {}).get("message") or "")
    check("E1 load_rules 步骤展示规则版本与识别结果",
          "V2.0 规则" in load_msg and "识别" in load_msg and "路径" in load_msg, load_msg[:120])
    check("E1 load_rules 步骤写出完整规划步数", "完整规划" in load_msg, load_msg[:120])

    db = db_rule_plan(be.db_path, exp_id)
    plan = db["rule_plan"] or {}
    check("E1 规则快照已落库（rule_plan_json）", bool(plan), str(type(plan)))
    check("E1 快照含规则版本与引擎版本",
          plan.get("rule_version") == "2.0" and str(plan.get("engine_version", "")).startswith("rules-v2"),
          f"{plan.get('rule_version')}/{plan.get('engine_version')}")
    check("E1 快照含 64 位规则指纹", len(str(plan.get("rule_digest") or "")) == 64)
    check("E1 快照含任务识别（T 类型）", bool((plan.get("profile") or {}).get("task_types")),
          str((plan.get("profile") or {}).get("task_types")))
    check("E1 快照含 7 步执行计划", len((plan.get("plan") or {}).get("subtasks") or []) == 7,
          str(len((plan.get("plan") or {}).get("subtasks") or [])))
    check("E1 快照含数据质量报告", bool(((plan.get("data_quality") or {}).get("files"))),
          str(((plan.get("data_quality") or {}).get("summary") or ""))[:100])
    check("E1 快照含方法清单与默认参数",
          bool((plan.get("plan") or {}).get("methods")) and bool((plan.get("plan") or {}).get("params")))
    check("E1 快照含声明清单", bool(plan.get("declarations")), str(list((plan.get("declarations") or {}))))

    gen = harness.StubState.of_kind("codegen")
    check("E1 代码生成调用收到规则块", bool(gen) and "规则执行口径 V2.0" in gen[0]["prompt"],
          (gen[0]["prompt"][:80] if gen else "无调用"))
    check("E1 代码提示词含默认参数口径（缩尾/显著性）",
          any(k in gen[0]["prompt"] for k in ("缩尾", "0.05", "表3-3")) if gen else False)
    check("E1 代码提示词含库白名单", "pandas" in gen[0]["prompt"] if gen else False)

    dec = harness.StubState.of_kind("decision")
    check("E1 决策调用收到规则块（含 L1—L4）",
          bool(dec) and "L1" in dec[0]["prompt"] and "L4" in dec[0]["prompt"], "无决策调用" if not dec else "")
    check("E1 决策提示词含机器核对结果", bool(dec) and "机器核对" in dec[0]["prompt"])

    return snap


def scenario_record(be, snap: dict) -> None:
    print("\n=== E2：A12 规则核对 + A14 记录/导出 ===")
    exp_id = snap["_id"]
    db = db_rule_plan(be.db_path, exp_id)
    models = (db["validation"] or {}).get("models") or {}
    rep = models.get("deepseek") or {}
    names = [c.get("name") for c in rep.get("checks") or []]
    check("E2 A12 报告包含规则核对项", any(str(n).startswith("规则核对：") for n in names),
          str([n for n in names if str(n).startswith("规则核对")])[:160])
    check("E2 A12 结论通过（真实算对且规则核对未拦）", rep.get("validation_status") == "passed",
          rep.get("summary", "")[:100])
    check("E2 A12 规则核对没有硬失败",
          not [c for c in rep.get("checks") or []
               if str(c.get("name")).startswith("规则核对") and c.get("status") == "failed"])

    token = token_of(be.base, admin=True)
    check("E2 管理员令牌可用（读取他人记录）", bool(token))
    rec = get_json(f"{be.base}/api/experiment/{exp_id}/record", token)
    rule_engine = rec.get("rule_engine") or {}
    check("E2 /record 返回规则快照", bool(rule_engine.get("rule_version")), str(rule_engine.get("rule_version")))
    check("E2 /record 规则快照含机器核对明细", bool(rule_engine.get("checks")),
          str(list((rule_engine.get("checks") or {})))[:80])
    check("E2 /record 规则快照含执行计划", bool((rule_engine.get("plan") or {}).get("subtasks")))

    exp = rec.get("experiment") or {}
    check("E2 记录状态为 final", exp.get("record_state") == "final", str(exp.get("record_state")))
    outcome = exp.get("outcome")
    check("E2 记录 outcome 为成功",
          (isinstance(outcome, dict) and outcome.get("code") in {"succeeded", "success", "ok", "completed"})
          or outcome == "succeeded", str(outcome)[:100])

    with httpx.Client(timeout=60) as c:
        r = c.get(f"{be.base}/api/experiment/{exp_id}/export",
                  headers={"Authorization": f"Bearer {token}"})
    check("E2 导出接口 200", r.status_code == 200, str(r.status_code))
    exported = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    body = exported.get("record") if isinstance(exported.get("record"), dict) else exported
    check("E2 导出 JSON 含规则快照", bool((body.get("rule_engine") or {}).get("rule_version")),
          str((body.get("rule_engine") or {}).get("rule_version")))
    text = json.dumps(exported, ensure_ascii=False)
    check("E2 导出不含疑似密钥", "sk-" not in text and "Bearer " not in text)

    with httpx.Client(timeout=30) as c:
        listing = c.get(f"{be.base}/api/experiments", params={"page": 1, "size": 10, "admin": 1},
                        headers={"Authorization": f"Bearer {token}"}).json()
    rows = listing.get("items") or listing.get("experiments") or []
    row = next((x for x in rows if (x.get("experiment_id") or x.get("id")) == exp_id), None)
    check("E2 历史列表里该任务状态为 succeeded", bool(row) and row.get("status") == "succeeded",
          str(row.get("status") if row else "未找到"))


def scenario_blocked(be) -> None:
    print("\n=== E3：要数据分析但没有数据文件 → 入口拒绝 + 引擎终止说明 ===")
    harness.StubState.reset()
    with httpx.Client(timeout=30) as c:
        token = c.post(f"{be.base}/api/auth/session", json={}).json()["token"]
        r = c.post(f"{be.base}/api/experiment", headers={"Authorization": f"Bearer {token}"}, json={
            "question": {"text": "用这份数据跑一个多元回归，报告系数、t 值、p 值与 R2。"},
            "data_files": [],
            "models": ["deepseek"],
            "options": {"max_retries": 3},
        })
    check("E3 无数据文件时接口直接拒绝建任务（400）", r.status_code == 400, str(r.status_code))
    check("E3 拒绝理由明确要求上传数据", "数据文件" in r.text, r.text[:80])
    check("E3 没有发生任何模型调用", not harness.StubState.requests,
          str([x["kind"] for x in harness.StubState.requests]))

    # 入口之外的防线：即使调用方绕过接口直接走 runner，引擎层也会给出阻塞终止说明
    from app.services import rules_v2  # noqa: PLC0415

    a = rules_v2.assess(question_text="用这份数据跑一个多元回归，报告系数与 t 值", has_data_files=False)
    blocking = [b.get("key") for b in a.plan.blocking]
    check("E3 引擎识别出 no_data 阻塞", "no_data" in blocking, str(blocking))
    term = a.terminate("blocked_data", evidence="没有数据文件", suggestions="请上传数据文件后重试")
    check("E3 终止说明含证据/建议/已完成步骤",
          bool(term.get("evidence")) and bool(term.get("suggestions")) and "completed_steps" in term,
          term.get("text", "")[:140])


def scenario_three_failures(be) -> None:
    print("\n=== E4：连续 3 次修复仍失败 → 上限与终止说明 ===")
    harness.StubState.reset()
    harness.StubState.codegen["stub-deepseek"] = [harness.CODE_RUNTIME]
    # 每次修复都换一种写法（规则第八章：必须改变策略），但依然运行期失败
    harness.StubState.fix["stub-deepseek"] = [
        harness.fix_ok(harness.CODE_RUNTIME + f"\n# 第{i}次修复：换写法仍失败\n", f"第{i}次修改")
        for i in (1, 2, 3)
    ]
    harness.StubState.decide["stub-deepseek"] = [harness.REVISE]

    snap = submit_with_data(be.base, models=["deepseek"], question=CAPM_Q, max_retries=3)
    run = harness.run_of(snap, "deepseek")
    attempts = run.get("attempts") or []
    corr = (attempts[-1].get("correction") or {}) if attempts else {}

    check("E4 最终状态失败", snap.get("status") == "failed", str(snap.get("status")))
    check("E4 一共执行 4 次（首次 + 3 次修复）", len(attempts) == 4, str(len(attempts)))
    check("E4 纠错状态=max_retries", corr.get("status") == "max_retries", str(corr.get("status")))
    check("E4 重试次数=3", corr.get("retry_count") == 3, str(corr.get("retry_count")))
    codes = {str(a.get("code") or "") for a in attempts[1:]}
    check("E4 每次修复的代码都不同（禁止无效重试）", len(codes) == 3, str(len(codes)))
    fix_calls = harness.StubState.of_kind("fix")
    check("E4 修复提示词携带错误分类", bool(fix_calls) and ("8-1" in fix_calls[0]["prompt"] or "错误类别" in fix_calls[0]["prompt"]),
          (fix_calls[0]["prompt"][:100] if fix_calls else "无修复调用"))
    db = db_rule_plan(be.db_path, snap["_id"])
    term = (db["rule_plan"] or {}).get("termination") or {}
    check("E4 终止说明 code=max_retries", term.get("code") == "max_retries", str(term.get("code")))
    check("E4 终止说明列出已完成环节", bool(term.get("completed_steps")),
          str(term.get("completed_steps"))[:100])


def scenario_restart(be, snap: dict) -> None:
    print("\n=== E5：重启后端后历史记录仍完整 ===")
    exp_id = snap["_id"]
    before = db_rule_plan(be.db_path, exp_id)["rule_plan"] or {}
    be.stop()
    be.start()
    got = db_rule_plan(be.db_path, exp_id)["rule_plan"] or {}
    check("E5 重启后规则快照仍在库里", bool(got.get("rule_version")), str(got.get("rule_version")))
    check("E5 重启后声明与核对明细未丢",
          bool(got.get("declarations")) and bool(got.get("checks")),
          f"decl={len(got.get('declarations') or {})}")
    check("E5 重启前后指纹一致", got.get("rule_digest") == before.get("rule_digest"))

    admin = token_of(be.base, admin=True)
    check("E5 管理员登录成功", bool(admin))
    rec = get_json(f"{be.base}/api/experiment/{exp_id}/record", admin)
    check("E5 重启后 /record 仍可读规则快照",
          bool((rec.get("rule_engine") or {}).get("rule_version")),
          str((rec.get("rule_engine") or {}).get("rule_version")))
    check("E5 重启后记录状态仍为 final",
          (rec.get("experiment") or {}).get("record_state") == "final",
          str((rec.get("experiment") or {}).get("record_state")))


def main() -> int:
    stub = harness.Stub().start()
    be = harness.Backend(stub.base, exec_timeout=20)
    try:
        be.start()
        snap = scenario_success(be)
        scenario_record(be, snap)
        scenario_blocked(be)
        scenario_three_failures(be)
        scenario_restart(be, snap)
    finally:
        be.stop()
        stub.stop()

    print("\n" + "=" * 74)
    print(f"通过 {PASS} 项，失败 {FAIL} 项，共 {PASS + FAIL} 项")
    print("说明：本测试的大模型响应由本地桩服务提供，属于链路测试；")
    print("     真实模型端到端请运行 tools/real_rules_v2_check.py。")
    if FAIL:
        print("失败项：" + "；".join(FAILS))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
