r"""A12 独立结果校验的端到端测试（真实 HTTP + 真实执行器 + 真实 SQLite + **桩模型服务**）。

⚠️ 与 test_fix_e2e.py 一样：这里用本地 OpenAI 协议桩服务**冒充**大模型。
桩响应是脚本写死的，因此本测试能证明的是：
- A12 确实被挂在 A11 之后、A13 之前跑，且只读执行记录、不再执行代码、不调用模型；
- 校验结论写进了 `experiments.validation_json`、`model_runs.attempts_json[-1].validation` 与快照；
- A10 判 completed 时 A12 仍可能判 failed（独立性）；
- A7（上传）→ A8（生成）→ A9（执行）→ A10（决策）→ A11（纠错）→ A12（校验）整链路没被打断。

它**不能**证明真实大模型写出的代码质量；真实模型联调见 tools/real_validation_check.py。

场景：
  E1 代码算对了 → A12 passed（真执行 statsmodels 回归 + 独立重算比对）
  E2 A10 说 completed，但只输出 alpha/beta/R² → A12 failed（不跟着 A10 走）
  E3 题目要 mkt_excess，代码用 mkt_ret 且没做派生 → A12 failed（变量问题）
  E4 A11 到重试上限仍失败 → A12 不得通过
  E5 关闭校验（VALIDATION_ENABLED=false）→ validate 步骤 skipped，其它步骤照常
  E6 接口兼容性 / 回归：A7—A11 步骤、状态、调用记录都没有被改坏

运行：
    .\.venv\Scripts\python.exe tests\test_validation_e2e.py
"""

from __future__ import annotations

import json
import os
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

PASSED: list[str] = []
FAILED: list[str] = []

CAPM_Q = (
    "使用CAPM模型分析基金超额收益与市场超额收益之间的关系，"
    "计算alpha、beta、t统计量、p值和R2，并说明回归结果。"
)

CODE_CAPM_TRUE = '''import json
import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("capm_monthly.csv").dropna()
df["mkt_excess"] = df["mkt_ret"] - df["rf"]
df["excess"] = df["stock_ret"] - df["rf"]
X = sm.add_constant(df["mkt_excess"])
m = sm.OLS(df["excess"], X).fit()
metrics = {
    "alpha": float(m.params["const"]),
    "beta": float(m.params["mkt_excess"]),
    "se_beta": float(m.bse["mkt_excess"]),
    "t_beta": float(m.tvalues["mkt_excess"]),
    "p_beta": float(m.pvalues["mkt_excess"]),
    "r2": float(m.rsquared),
}
print(m.summary())
print("RESULT_JSON: " + json.dumps({
    "task": "capm",
    "sample_size": int(m.nobs),
    "metrics": metrics,
    "conclusion": "beta 显著为正，市场因子能解释大部分波动",
    "missing": "",
}, ensure_ascii=False))
'''

CODE_CAPM_PARTIAL = '''import json
import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("capm_monthly.csv").dropna()
df["mkt_excess"] = df["mkt_ret"] - df["rf"]
df["excess"] = df["stock_ret"] - df["rf"]
X = sm.add_constant(df["mkt_excess"])
m = sm.OLS(df["excess"], X).fit()
print("beta =", float(m.params["mkt_excess"]))
print("RESULT_JSON: " + json.dumps({
    "task": "capm",
    "sample_size": int(m.nobs),
    "metrics": {"alpha": float(m.params["const"]), "beta": float(m.params["mkt_excess"]), "r2": float(m.rsquared)},
    "conclusion": "beta 显著为正",
    "missing": "没有输出 t 统计量和 p 值",
}, ensure_ascii=False))
'''

CODE_WRONG_VARIABLE = '''import json
import numpy as np
import pandas as pd

df = pd.read_csv("capm_monthly.csv").dropna()
beta = float(np.polyfit(df["mkt_ret"], df["stock_ret"], 1)[0])
print("beta =", beta)
print("RESULT_JSON: " + json.dumps({
    "task": "capm",
    "sample_size": int(len(df)),
    "metrics": {"beta": beta},
    "conclusion": "beta 约为 1",
    "missing": "",
}, ensure_ascii=False))
'''

# 修复后能跑通、但只给 beta 的代码（E6 用来验证 A11 链路本身没坏）
CODE_FIXED = '''import json
import numpy as np
import pandas as pd

df = pd.read_csv("capm_monthly.csv").dropna()
beta = float(np.polyfit(df["mkt_ret"], df["stock_ret"], 1)[0])
print("beta =", beta)
print("RESULT_JSON: " + json.dumps({"beta": beta}, ensure_ascii=False))
'''


def check(name: str, cond: bool, detail: str = "") -> bool:
    (PASSED if cond else FAILED).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


def make_csv(n: int = 60) -> bytes:
    """带噪声的月度 CAPM 数据：y = 0.001 + 1.10x + eps，rf 固定 0.002。"""
    import numpy as np

    rng = np.random.default_rng(20261220)
    x = rng.normal(0.005, 0.04, n)
    y = 0.001 + 1.10 * x + rng.normal(0, 0.015, n)
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(n):
        year = 2019 + i // 12
        month = 1 + i % 12
        rows.append(f"{year}-{month:02d}-01,{y[i]:.6f},{x[i]:.6f},0.002000")
    return ("\n".join(rows) + "\n").encode("utf-8")


def submit(base: str, *, models: list[str], question: str, csv_bytes: bytes | None = None,
           timeout: int = 240) -> dict:
    with httpx.Client(timeout=60) as client:
        token = client.post(f"{base}/api/auth/session", json={}).json().get("token", "")
        headers = {"Authorization": f"Bearer {token}"}
        up = client.post(
            f"{base}/api/files", headers=headers,
            files={"file": ("capm_monthly.csv", csv_bytes or make_csv(), "text/csv")},
            data={"kind": "data"},
        )
        up.raise_for_status()
        created = client.post(f"{base}/api/experiment", headers=headers, json={
            "question": {"text": question},
            "data_files": [{"file_id": up.json()["file_id"]}],
            "models": models,
            "options": {"max_retries": 3},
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


def db_validation(be, exp_id: str) -> dict:
    con = sqlite3.connect(be.db_path)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT validation_json, status FROM experiments WHERE experiment_id=?", (exp_id,)
        ).fetchone()
    finally:
        con.close()
    if not row:
        return {}
    raw = row["validation_json"]
    return json.loads(raw) if raw else {}


def db_attempts(be, exp_id: str, model_id: str) -> list:
    con = sqlite3.connect(be.db_path)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT attempts_json FROM model_runs WHERE experiment_id=? AND model_id=?",
            (exp_id, model_id),
        ).fetchone()
    finally:
        con.close()
    return json.loads(row["attempts_json"]) if row and row["attempts_json"] else []


def find(report: dict, name_part: str, category: str = "") -> dict:
    for c in report.get("checks") or []:
        if name_part in c.get("name", "") and (not category or c.get("category") == category):
            return c
    return {}


# --------------------------------------------------------------------------
# E1：代码算对了 → A12 passed
# --------------------------------------------------------------------------
def scenario_passed(be) -> None:
    print("\n=== E1：A8 生成 → A9 执行 → A10 完成 → A11 无需修正 → A12 校验通过 ===")
    harness.StubState.reset()
    harness.StubState.codegen["stub-deepseek"] = [CODE_CAPM_TRUE]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE]

    snap = submit(be.base, models=["deepseek"], question=CAPM_Q)
    run = harness.run_of(snap, "deepseek")
    steps = harness.steps_of(run)
    attempts = run.get("attempts") or []

    check("E1 A9 真的执行成功（exit_code=0）",
          bool(attempts) and attempts[-1].get("status") == "success" and attempts[-1].get("exit_code") == 0)
    check("E1 validate 步骤存在且 done", steps.get("validate", {}).get("status") == "done",
          str(steps.get("validate", {}).get("status")))
    check("E1 validate 步骤文案带结论",
          "独立校验通过" in (steps.get("validate", {}).get("message") or ""),
          (steps.get("validate", {}).get("message") or "")[:80])

    summary = (attempts[-1].get("validation") or {}) if attempts else {}
    check("E1 attempt 上带校验摘要且 passed", summary.get("status") == "passed", str(summary.get("status")))

    report = (db_validation(be, snap["_id"]).get("models") or {}).get("deepseek") or {}
    check("E1 报告落库到 experiments.validation_json", bool(report), "空报告")
    check("E1 报告状态 passed", report.get("validation_status") == "passed", report.get("summary", "")[:90])
    check("E1 有校验器版本与时间", str(report.get("version") or "").startswith("v") and bool(report.get("checked_at")),
          f"version={report.get('version')}")
    check("E1 计数与实际检查项一致",
          len(report.get("checks") or []) == sum(report.get(k, 0) for k in
                                                ("passed_count", "failed_count", "partial_count", "unverifiable_count")))
    check("E1 五类检查都有", {c["category"] for c in report.get("checks") or []}
          >= {"requirement", "variable", "metric", "calculation", "data"},
          str(sorted({c["category"] for c in report.get("checks") or []})))
    beta = find(report, "独立重算一致：Beta")
    check("E1 beta 与独立重算一致", beta.get("status") == "passed", beta.get("evidence", "")[:80])
    check("E1 证据里有两边数值", "独立重算" in beta.get("expected", "") and "模型上报" in beta.get("actual", ""))
    check("E1 记录用第几次执行", report.get("attempt_index") == 1)
    check("E1 不覆盖 A10 的决策信息", report.get("decision") == "completed")

    snap_val = snap.get("validation") or {}
    check("E1 快照顶层有 validation", bool(snap_val.get("models", {}).get("deepseek")))
    check("E1 快照里写清题目来源与数据文件",
          "文本" in str(snap_val.get("question_sources")) and "capm_monthly.csv" in str(snap_val.get("data_files")))
    model_val = (harness.run_of(snap, "deepseek").get("validation") or {})
    check("E1 快照里每个模型带自己的校验报告", model_val.get("validation_status") == "passed")

    calls = harness.db_calls(be.db_path, snap["_id"])
    purposes = [c["purpose"] for c in calls]
    check("E1 校验阶段没有额外调用模型",
          purposes == ["generate_code", "decide"], str(purposes))
    check("E1 校验不改执行记录（仍然只有 1 次尝试）", len(attempts) == 1, str(len(attempts)))

    # 验收修复 P2-1：执行全部成功 + 独立校验通过 → 终态必须是 succeeded，不能一律 partial
    check("E1 终态 succeeded（成功任务不再显示部分完成）",
          snap.get("status") == "succeeded", str(snap.get("status")))
    fin = steps.get("finalize", {})
    check("E1 finalize 步骤 done 且写明最终答案与运行记录",
          fin.get("status") == "done" and "A14" in (fin.get("message") or ""),
          f"{fin.get('status')} / {(fin.get('message') or '')[:80]}")
    check("E1 步骤里没有『尚未实现』等过时文案",
          "尚未实现" not in json.dumps(steps, ensure_ascii=False))
    check("E1 记录状态与终态一致（record_state=finalized）",
          ((snap.get("record") or {}).get("state") or "") in {"finalized", ""}, str(snap.get("record"))[:80])
    # 验收修复 P2-4：真实调用参数落库（桩服务走的也是同一套适配器/记录代码）
    gen = next((c for c in calls if c["purpose"] == "generate_code"), {})
    decide = next((c for c in calls if c["purpose"] == "decide"), {})
    check("E1 代码生成调用记录了真实 temperature / max_tokens",
          gen.get("temperature") is not None and gen.get("max_tokens") is not None, str(gen.get("temperature")))
    check("E1 决策调用记录了 top_p / max_retries / params_json",
          decide.get("max_retries") is not None and isinstance(decide.get("params_json"), str)
          and "max_attempts" in (decide.get("params_json") or ""), str(decide.get("params_json"))[:80])


# --------------------------------------------------------------------------
# E2：A10 说完成，但指标不全 → A12 failed
# --------------------------------------------------------------------------
def scenario_a10_completed_but_failed(be) -> None:
    print("\n=== E2：A10 判 completed，A12 仍判 failed（缺 t、p） ===")
    harness.StubState.reset()
    harness.StubState.codegen["stub-deepseek"] = [CODE_CAPM_PARTIAL]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE]  # 故意让 A10 说“完成”

    snap = submit(be.base, models=["deepseek"], question=CAPM_Q)
    run = harness.run_of(snap, "deepseek")
    attempts = run.get("attempts") or []
    report = (db_validation(be, snap["_id"]).get("models") or {}).get("deepseek") or {}
    steps = harness.steps_of(run)

    check("E2 A10 确实判了 completed", (attempts[-1].get("decision") or {}).get("decision") == "completed")
    check("E2 A12 没有跟着 A10 判通过", report.get("validation_status") == "failed", report.get("summary", "")[:90])
    t_check = find(report, "指标存在：Beta 的 t 统计量")
    p_check = find(report, "指标存在：Beta 的 p 值")
    check("E2 t 统计量缺失被标 failed", t_check.get("status") == "failed")
    check("E2 p 值缺失被标 failed", p_check.get("status") == "failed")
    check("E2 失败原因写清楚", bool(t_check.get("message")), str(t_check.get("message"))[:60])
    # 验收修复 P3：校验**跑完了**就是 done——failed 是"校验结论"，不是"程序执行错误"。
    # 旧断言要求 err，会把"结果不达标"和"校验器崩了"混为一谈，这里按新语义修正。
    check("E2 校验结论为 failed，但步骤是 done（不是执行错误）",
          report.get("validation_status") == "failed"
          and steps.get("validate", {}).get("status") == "done"
          and "校验未通过" in (steps.get("validate", {}).get("message") or ""),
          f"{steps.get('validate', {}).get('status')} / {steps.get('validate', {}).get('message', '')[:60]}")
    check("E2 任务终态：执行成功但校验未通过 → partial",
          snap.get("status") == "partial", str(snap.get("status")))


# --------------------------------------------------------------------------
# E3：变量不存在 → A12 failed
# --------------------------------------------------------------------------
def scenario_variable_problem(be) -> None:
    print("\n=== E3：题目要 mkt_excess，代码用 mkt_ret → A12 判 failed ===")
    harness.StubState.reset()
    harness.StubState.codegen["stub-deepseek"] = [CODE_WRONG_VARIABLE]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE]

    question = "使用 mkt_excess 与 stock_ret 估计 beta，并说明结果。"
    snap = submit(be.base, models=["deepseek"], question=question)
    report = (db_validation(be, snap["_id"]).get("models") or {}).get("deepseek") or {}
    var_check = find(report, "变量存在：mkt_excess", category="variable")

    check("E3 变量问题被识别", bool(var_check) and var_check.get("status") == "failed",
          str(var_check.get("status")))
    check("E3 写明数据里没有这列、也没做派生",
          "没有现成的该列" in str(var_check.get("actual")), str(var_check.get("actual"))[:90])
    check("E3 代码能跑也不放过", report.get("validation_status") == "failed", report.get("summary", "")[:80])


# --------------------------------------------------------------------------
# E4：A11 到重试上限仍失败 → A12 不得通过
# --------------------------------------------------------------------------
def scenario_max_retries(be) -> None:
    print("\n=== E4：A11 达到重试上限 → A12 不得判通过 ===")
    harness.StubState.reset()
    harness.StubState.codegen["stub-deepseek"] = [harness.CODE_RUNTIME]
    # 规则第八章：每次重试必须改变具体策略，禁止重复提交同一份代码。
    # 因此桩每次给出「不同但依然运行期失败」的代码，用于验证重试上限路径仍可走满 3 次。
    harness.StubState.fix["stub-deepseek"] = [
        harness.fix_ok(harness.CODE_RUNTIME + f"\n# 第 {i} 次修复：换一种改法（仍然运行失败）\n", f"第 {i} 次修改")
        for i in (1, 2, 3)
    ]
    harness.StubState.decide["stub-deepseek"] = [harness.REVISE]

    snap = submit(be.base, models=["deepseek"], question=CAPM_Q)
    run = harness.run_of(snap, "deepseek")
    attempts = run.get("attempts") or []
    report = (db_validation(be, snap["_id"]).get("models") or {}).get("deepseek") or {}

    corr = (attempts[-1].get("correction") or {}) if attempts else {}
    check("E4 A11 到上限（max_retries，3 次）",
          corr.get("status") == "max_retries" and corr.get("retry_count") == 3, str(corr.get("status")))
    check("E4 一共执行 4 次（首次 + 3 次修复）", len(attempts) == 4, str(len(attempts)))
    check("E4 最后一次执行是失败的", bool(attempts) and attempts[-1].get("status") == "failed")
    check("E4 A12 不判通过", report.get("validation_status") == "failed", report.get("summary", "")[:90])
    check("E4 报告记录纠错状态与次数",
          report.get("correction_status") == "max_retries" and report.get("retry_count") == 3)
    final_exec = find(report, "最终执行成功", category="data")
    check("E4 明确写了最终执行失败", final_exec.get("status") == "failed",
          str(final_exec.get("actual"))[:70])
    check("E4 保留了可校验项（指标/变量/数据检查都在）",
          len([c for c in report.get("checks") or [] if c["category"] in {"metric", "variable", "data"}]) >= 3)


def scenario_no_code(be) -> None:
    print("\n=== E4b：代码在生成阶段就没通过语法检查 → A12 明确说无法验证 ===")
    harness.StubState.reset()
    harness.StubState.codegen["stub-deepseek"] = [harness.CODE_SYNTAX]
    harness.StubState.decide["stub-deepseek"] = [harness.DONE]

    snap = submit(be.base, models=["deepseek"], question=CAPM_Q)
    run = harness.run_of(snap, "deepseek")
    report = (db_validation(be, snap["_id"]).get("models") or {}).get("deepseek") or {}

    check("E4b 生成阶段就失败（没有可执行代码）",
          (harness.steps_of(run).get("generate_code", {}).get("status")) == "err")
    check("E4b A12 标 unverifiable，而不是给通过",
          report.get("validation_status") == "unverifiable", report.get("summary", "")[:90])
    check("E4b 说明原因（没有执行记录/没有代码）",
          "无法校验" in str(report.get("summary")), str(report.get("summary"))[:80])


# --------------------------------------------------------------------------
# E5：关闭校验
# --------------------------------------------------------------------------
def scenario_disabled(stub) -> None:
    print("\n=== E5：VALIDATION_ENABLED=false → validate 步骤 skipped ===")
    os.environ["VALIDATION_ENABLED"] = "false"
    be = harness.Backend(stub.base, exec_timeout=30).start()
    try:
        harness.StubState.reset()
        harness.StubState.codegen["stub-deepseek"] = [CODE_CAPM_TRUE]
        harness.StubState.decide["stub-deepseek"] = [harness.DONE]
        snap = submit(be.base, models=["deepseek"], question=CAPM_Q)
        run = harness.run_of(snap, "deepseek")
        steps = harness.steps_of(run)
        statuses = {k: v.get("status") for k, v in steps.items()}
        check("E5 validate 步骤 skipped", steps.get("validate", {}).get("status") == "skipped",
              str(statuses.get("validate")))
        check("E5 其它步骤照常完成（A8/A9/A10）",
              steps.get("generate_code", {}).get("status") == "done"
              and steps.get("execute_code", {}).get("status") == "done"
              and steps.get("inspect", {}).get("status") == "done",
              str(statuses))
        check("E5 数据库里没有校验报告", not (db_validation(be, snap["_id"]).get("models")))
        check("E5 执行结果本身没受影响（exit_code=0）",
              bool(run.get("attempts")) and run["attempts"][-1].get("exit_code") == 0)
    finally:
        be.stop()
        os.environ.pop("VALIDATION_ENABLED", None)


# --------------------------------------------------------------------------
# E6：接口与数据兼容性（A7—A11 回归）
# --------------------------------------------------------------------------
def scenario_compat(be) -> None:
    print("\n=== E6：接口与数据兼容性（A7—A11 未被改坏） ===")
    harness.StubState.reset()
    harness.StubState.codegen["stub-deepseek"] = [harness.CODE_RUNTIME]
    harness.StubState.fix["stub-deepseek"] = [harness.fix_ok(CODE_FIXED)]
    harness.StubState.decide["stub-deepseek"] = [harness.REVISE, harness.DONE]

    with httpx.Client(timeout=30) as client:
        health = client.get(f"{be.base}/api/health")
        check("E6 /api/health 正常", health.status_code == 200, str(health.status_code))

    snap = submit(be.base, models=["deepseek"], question=CAPM_Q)
    run = harness.run_of(snap, "deepseek")
    attempts = run.get("attempts") or []
    steps = harness.steps_of(run)

    check("E6 A7 文件上传 + 建任务成功（拿到实验号）", bool(snap.get("_id")))
    check("E6 上传的数据文件被执行器用上了（执行成功并读到数据）",
          bool(attempts) and attempts[-1].get("status") == "success"
          and "capm_monthly.csv" in (attempts[-1].get("exec_files") or []),
          str(attempts[-1].get("exec_files") if attempts else []))
    check("E6 步骤齐全（9 个）", len(steps) == 9, str(sorted(steps)))
    check("E6 A8/A9/A10/A11 都跑到了",
          steps.get("generate_code", {}).get("status") == "done"
          and steps.get("execute_code", {}).get("status") == "done"
          and steps.get("inspect", {}).get("status") == "done"
          and steps.get("fix_code", {}).get("status") == "done")
    check("E6 A11 修复了一次（2 次执行）", len(attempts) == 2, str(len(attempts)))
    check("E6 原有字段没被改（stdout/exit_code/decision 都在）",
          all(k in attempts[-1] for k in ("stdout", "stderr", "exit_code", "decision", "correction")))
    check("E6 响应里原有字段没被删",
          all(k in snap for k in ("experiment_id", "status", "models")))
    calls = harness.db_calls(be.db_path, snap["_id"])
    check("E6 调用记录类型没变（generate_code/decide/fix_code）",
          set(c["purpose"] for c in calls) <= {"generate_code", "decide", "fix_code"},
          str(sorted({c["purpose"] for c in calls})))
    check("E6 多模型互不干扰（只有 deepseek 有报告）",
          set((db_validation(be, snap["_id"]).get("models") or {})) == {"deepseek"})
    check("E6 最终答案与指标字段仍未使用（A13 未做）",
          not (run.get("answer") or "") and not (run.get("metrics") or []))


def main() -> int:
    print("=" * 74)
    print("A12 独立结果校验 · 端到端测试（桩模型 + 真实执行器 + 真实 SQLite）")
    print("=" * 74)
    stub = harness.Stub().start()
    be = harness.Backend(stub.base, exec_timeout=30).start()
    try:
        scenario_passed(be)
        scenario_a10_completed_but_failed(be)
        scenario_variable_problem(be)
        scenario_max_retries(be)
        scenario_no_code(be)
        scenario_compat(be)
        scenario_disabled(stub)
    finally:
        be.stop()
        stub.stop()

    print("-" * 74)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        for name in FAILED:
            print("  失败：" + name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
