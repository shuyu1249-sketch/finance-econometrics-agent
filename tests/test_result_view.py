r"""A13 结果输出（result_view）的单元测试（不联网、不调模型、不执行代码、不碰数据库）。

被测对象是 A13 新增的只读派生层：
  - derive_final_output / derive_run_summary：从 attempts 的 RESULT_JSON 取结论与指标
  - derive_outcome：把 status + A10 + A11 + A12 组合成“任务结论”

覆盖：
  1. RESULT_JSON 有 conclusion/metrics → 结论与指标原样取出（含中文标签、稳健口径标记）
  2. 没有 RESULT_JSON → 结论为空、错误原因如实返回（不编造）
  3. RESULT_JSON 是坏 JSON → 报错原因，不产生结论
  4. 只有 stdout 的 `名称: 数值` 行 → 指标可用，但没有结论
  5. 库里已有 answer → 来源标 db
  6. 只取最后一次“执行过的”attempt（后面只有 generated 的空 attempt 不算）
  7. derive_run_summary 取最后一次 decision / correction
  8. outcome：running / cancelled / infra_error / max_retries / validation_failed /
     unverifiable / needs_revision / completed / 无 A12 不得 completed / exec_failed
  9. A10 completed + A12 failed → 结论必须是 validation_failed（不得被 completed 覆盖）
 10. 多模型：一个 failed 一个 passed → validation_failed 并点名模型
 11. 纯函数：不修改传入的 attempts

运行：
    .\.venv\Scripts\python.exe tests\test_result_view.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services import result_view  # noqa: E402

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, cond, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"  [OK] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name}" + (f" -> {detail}" if detail else ""))


def att(index=1, status="success", stdout="", stderr="", code="print(1)", **kw):
    row = {
        "index": index, "status": status, "code": code,
        "stdout": stdout, "stderr": stderr, "exit_code": 0 if status == "success" else 1,
        "exec_duration_ms": 1200, "exec_mode": "local",
    }
    row.update(kw)
    return row


def run(model_id="deepseek", status="succeeded", attempts=None, answer="", **kw):
    return SimpleNamespace(
        model_id=model_id, model_name=kw.get("model_name", model_id.title()),
        status=status, attempts_json=attempts or [], answer=answer,
        metrics_json=kw.get("metrics_json", []), error=kw.get("error", ""),
    )


def exp(status="partial"):
    return SimpleNamespace(status=status)


def val(status="passed", failed=0, **kw):
    rep = {
        "validation_status": status, "passed_count": kw.get("passed", 20),
        "failed_count": failed, "partial_count": kw.get("partial", 0),
        "unverifiable_count": kw.get("unverifiable", 0), "checks": [],
    }
    return rep


CAPM_PAYLOAD = {
    "conclusion": "alpha=-0.001（t=-0.57，不显著），beta=1.181（t=19.78），R²=0.8483。",
    "metrics": {
        "alpha": -0.00115, "beta": 1.181487, "se_beta": 0.0597,
        "t_beta": 19.78, "p_beta": 0.0, "r2": 0.8483, "adj_r2": 0.8461,
        "beta_t_hc1": 21.86,
    },
    "sample_size": 72,
    "missing": ["未做残差正态性检验"],
}


def test_result_json_basic():
    print("\n== RESULT_JSON：结论与指标 ==")
    stdout = "OLS 结果...\nRESULT_JSON: " + json.dumps(CAPM_PAYLOAD, ensure_ascii=False)
    out = result_view.derive_final_output([att(stdout=stdout)])
    check("有 RESULT_JSON 时取出结论", out["final_answer"].startswith("alpha=-0.001"), out["final_answer"][:40])
    check("来源标 result_json", out["final_answer_source"] == "result_json")
    check("result_json_ok 为真", out["result_json_ok"] is True)
    keys = {r["key"] for r in out["result_metrics"]}
    check("指标含 alpha/beta/t_beta/p_beta/r2", {"alpha", "beta", "t_beta", "p_beta", "r2"} <= keys, str(keys))
    alpha = [r for r in out["result_metrics"] if r["key"] == "alpha"][0]
    check("alpha 数值原样搬运", alpha["value"] == -0.00115, str(alpha))
    check("alpha 用中文标签", "Alpha" in alpha["label"], alpha["label"])
    tbeta = [r for r in out["result_metrics"] if r["key"] == "t_beta"][0]
    check("同一指标普通口径优先（t_beta=19.78）", tbeta["value"] == 19.78, str(tbeta))
    check("稳健口径单独保留 beta_t_hc1", any(r["raw_key"] == "beta_t_hc1" for r in out["result_metrics"]))
    check("sample_size 取出 72", out["sample_size"] == 72.0)
    check("missing 说明被保留", "残差正态性" in out["result_missing_note"])
    check("result_payload 保留原始对象", isinstance(out["result_payload"], dict))


def test_no_result_json():
    print("\n== 没有 RESULT_JSON：不编造结论 ==")
    out = result_view.derive_final_output([att(stdout="beta = 1.18\n")])
    check("结论为空", out["final_answer"] == "")
    check("来源为空", out["final_answer_source"] == "")
    check("result_json_ok 为假", out["result_json_ok"] is False)
    check("给出没有 RESULT_JSON 的原因", "RESULT_JSON" in out["result_json_error"], out["result_json_error"])


def test_bad_json():
    print("\n== RESULT_JSON 解析失败 ==")
    out = result_view.derive_final_output([att(stdout='RESULT_JSON: {"conclusion": "x", }')])
    check("解析失败时有错误原因", bool(out["result_json_error"]))
    check("解析失败时不产生结论", out["final_answer"] == "")


def test_stdout_pairs():
    print("\n== 只有 stdout 的 `名称: 数值` 行 ==")
    out = result_view.derive_final_output([att(stdout="beta: 1.1815\nR2: 0.8483\n")])
    keys = {r["key"] for r in out["result_metrics"]}
    check("从 stdout 行也能取到 beta / r2", {"beta", "r2"} <= keys, str(keys))
    check("仍然没有结论（stdout 不是结构化结论）", out["final_answer"] == "")
    check("指标来源标 stdout", all(r["source"] == "stdout" for r in out["result_metrics"]))


def test_db_answer_fallback():
    print("\n== 库里已有 answer ==")
    r = run(attempts=[att(stdout="没有任何结构化输出")], answer="数据库里保存的结论")
    d = result_view.derive_run_summary(r)
    check("回退到库里的 answer", d["final_answer"] == "数据库里保存的结论")
    check("来源标 db", d["final_answer_source"] == "db")


def test_last_executed():
    print("\n== 只取最后一次执行过的 attempt ==")
    attempts = [
        att(1, stdout="RESULT_JSON: " + json.dumps({"conclusion": "第一次"}, ensure_ascii=False)),
        att(2, status="failed", stdout="", stderr="NameError"),
        att(3, status="generated", stdout="", code="print(3)"),
    ]
    out = result_view.derive_final_output(attempts)
    check("跳过之后未执行的 generated attempt", out["result_attempt_index"] == 2, str(out["result_attempt_index"]))
    check("没有 RESULT_JSON 时不拿旧结论冒充最终结论", out["final_answer"] == "", out["final_answer"])


def test_run_summary_picks_last():
    print("\n== derive_run_summary：最后一次决策与纠错 ==")
    attempts = [
        att(1, status="failed", decision={"decision": "needs_revision", "reason": "变量未定义"},
            correction={"retry_count": 0, "max_retries": 3, "status": "running"}),
        att(2, stdout="RESULT_JSON: " + json.dumps({"conclusion": "修好了", "metrics": {"beta": 1.2}}),
            decision={"decision": "completed", "reason": "已有 beta"},
            correction={"retry_count": 1, "max_retries": 3, "status": "success"}),
    ]
    d = result_view.derive_run_summary(run(attempts=attempts))
    check("决策取最后一次（completed）", d["decision"].get("decision") == "completed", str(d["decision"]))
    check("纠错汇总取最后一次（retry_count=1）", d["correction"].get("retry_count") == 1)
    check("结论来自第 2 次执行", d["final_answer"] == "修好了")


def test_outcome_running():
    print("\n== outcome：执行中 / 取消 ==")
    o = result_view.derive_outcome(exp("running"), [run(status="running")], {})
    check("running → 仍在执行", o["code"] == "running", o["code"])
    o = result_view.derive_outcome(exp("queued"), [], {})
    check("queued → 仍在执行", o["code"] == "running")
    o = result_view.derive_outcome(exp("cancelled"), [run(status="cancelled")], {})
    check("cancelled → 已取消", o["code"] == "cancelled")


def test_outcome_infra():
    print("\n== outcome：执行环境错误优先于代码错误 ==")
    r = run(status="error", attempts=[att(1, status="infra_error", stderr="docker unavailable")])
    o = result_view.derive_outcome(exp("error"), [r], {})
    check("infra_error → 执行环境错误", o["code"] == "infra_error", o["code"])
    check("说明里点名模型", "Deepseek" in o["detail"] or "deepseek" in o["detail"].lower(), o["detail"])
    r2 = run(status="failed", attempts=[att(1, status="disabled")])
    o2 = result_view.derive_outcome(exp("failed"), [r2], {})
    check("执行器不可用 → 执行环境错误", o2["code"] == "infra_error")


def test_outcome_max_retries():
    print("\n== outcome：达到最大纠错次数 ==")
    attempts = [att(3, status="failed", correction={"status": "max_retries", "retry_count": 3, "max_retries": 3})]
    o = result_view.derive_outcome(exp("failed"), [run(status="failed", attempts=attempts)], {})
    check("max_retries → 达到最大纠错次数", o["code"] == "max_retries", o["code"])


def test_outcome_validation():
    print("\n== outcome：A12 结论必须压过 A10 ==")
    r = run(attempts=[att(1, decision={"decision": "completed"})])
    o = result_view.derive_outcome(exp("partial"), [r], {"deepseek": val("failed", failed=4)})
    check("A10 completed + A12 failed → validation_failed", o["code"] == "validation_failed", o["code"])
    check("说明里带失败项数量", "4" in o["detail"], o["detail"])

    o = result_view.derive_outcome(exp("partial"), [r], {"deepseek": val("unverifiable", unverifiable=6)})
    check("A12 unverifiable → 无法验证", o["code"] == "unverifiable", o["code"])

    o = result_view.derive_outcome(exp("partial"), [r], {"deepseek": val("passed", passed=27)})
    check("全部成功 + A10 completed + A12 passed → 成功完成", o["code"] == "completed", o["code"])

    o = result_view.derive_outcome(exp("partial"), [r], {})
    check("没有 A12 报告时不得判成功", o["code"] != "completed", o["code"])
    check("没有 A12 时说明里说明原因", "A12" in o["detail"] or "独立校验" in o["detail"], o["detail"])


def test_outcome_multi_model():
    print("\n== outcome：多模型各自独立 ==")
    ok = run("deepseek", attempts=[att(1, decision={"decision": "completed"})])
    bad = run("kimi", "failed", attempts=[att(1, decision={"decision": "needs_revision", "reason": "缺 beta"})])
    o = result_view.derive_outcome(exp("partial"), [ok, bad],
                                   {"deepseek": val("passed"), "kimi": val("failed", failed=3)})
    check("一个模型 A12 failed → 整体 validation_failed", o["code"] == "validation_failed", o["code"])
    check("说明里点名失败模型", "Kimi" in o["detail"], o["detail"])

    o2 = result_view.derive_outcome(exp("partial"), [ok], {"deepseek": val("passed")})
    check("单模型全部通过 → completed", o2["code"] == "completed")


def test_outcome_exec_failed():
    print("\n== outcome：执行失败 / 无记录 ==")
    o = result_view.derive_outcome(exp("failed"), [run(status="failed", attempts=[att(1, status="failed")])], {})
    check("全部执行失败 → 执行失败", o["code"] == "exec_failed", o["code"])
    o2 = result_view.derive_outcome(exp("failed"), [], {})
    check("没有执行记录 → 失败", o2["code"] in {"failed", "exec_failed"}, o2["code"])


def test_outcome_needs_revision():
    print("\n== outcome：A10 判需要修正 ==")
    r = run(attempts=[att(1, decision={"decision": "needs_revision", "reason": "缺少 R2"})])
    o = result_view.derive_outcome(exp("failed"), [r], {})
    check("needs_revision → 任务未完成（需要修正）", o["code"] == "needs_revision", o["code"])


def test_pure_function():
    print("\n== 只读：不修改传入数据 ==")
    attempts = [att(1, stdout='RESULT_JSON: {"conclusion": "x", "metrics": {"beta": 1.0}}')]
    before = copy.deepcopy(attempts)
    result_view.derive_final_output(attempts)
    result_view.derive_run_summary(run(attempts=attempts))
    check("attempts 未被修改", attempts == before)


def main() -> int:
    print("A13 结果输出 · result_view 单元测试")
    print(f"项目根目录：{ROOT}")
    test_result_json_basic()
    test_no_result_json()
    test_bad_json()
    test_stdout_pairs()
    test_db_answer_fallback()
    test_last_executed()
    test_run_summary_picks_last()
    test_outcome_running()
    test_outcome_infra()
    test_outcome_max_retries()
    test_outcome_validation()
    test_outcome_multi_model()
    test_outcome_exec_failed()
    test_outcome_needs_revision()
    test_pure_function()

    total = len(PASSED) + len(FAILED)
    print("\n" + "=" * 60)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项，共 {total} 项")
    if FAILED:
        print("失败项：")
        for name in FAILED:
            print("  -", name)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
