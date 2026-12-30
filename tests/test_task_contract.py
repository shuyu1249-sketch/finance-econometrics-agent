"""第四轮修复：任务契约、契约硬校验与导出最终答案的回归测试。"""

from __future__ import annotations

from app.services import task_contract
from app.services.llm import prompts
from app.services.record_service import export_payload
from app.services.validation import contract as contract_mod
from app.services.validation import metrics as metrics_mod


def _bundle(metrics: dict, sample_size: int | None = None) -> metrics_mod.MetricsBundle:
    payload = {"metrics": dict(metrics), "conclusion": "test"}
    if sample_size is not None:
        payload["sample_size"] = sample_size
    return metrics_mod.extract_metrics("RESULT_JSON: " + __import__("json").dumps(payload, ensure_ascii=False))


def test_extract_reference_sample_and_period() -> None:
    text = "在与 Q010 相同的样本上估计三因子模型。样本期 2021-01~2024-12，使用 8 只股票。"
    c = task_contract.extract(text)
    assert c.reference_questions == ["Q010"]
    assert c.requires_reference_sample is True
    assert c.n_stocks == 8
    assert [p.text() for p in c.periods] == ["2021-01~2024-12"]


def test_panel_balance_does_not_trigger_psm() -> None:
    text = "做面板结构识别：报告 N、T、n，检查平衡性与覆盖率。"
    c = task_contract.extract(text)
    assert "psm_balance" not in c.required_checks


def test_event_study_does_not_trigger_parallel_trend() -> None:
    text = "对一次重大公告做标准事件研究，估计 AR 与 CAR。"
    c = task_contract.extract(text)
    assert "parallel" not in c.required_checks


def test_var_stability_fails_when_stable_contradicts_root() -> None:
    text = "建立 VAR 模型，报告稳定性诊断（特征根模）。"
    c = task_contract.extract(text)
    assert "var_stability" in c.required_checks
    checks = contract_mod.check_contract(
        c, "res.is_stable()", _bundle({"max_root_mod": 8.8, "stable": True}, 191)
    )
    failed = [x for x in checks if x.status == "failed" and x.fatal]
    assert any("VAR" in x.name for x in failed)


def test_var_unstable_but_honest_is_partial() -> None:
    text = "建立 VAR 模型，报告稳定性诊断（特征根模）。"
    c = task_contract.extract(text)
    checks = contract_mod.check_contract(
        c, "res.is_stable()", _bundle({"max_root_mod": 8.8, "stable": False}, 191)
    )
    target = [x for x in checks if "VAR" in x.name][0]
    assert target.status == "partial"
    assert target.fatal is False


def test_tobit_negative_lr_fails() -> None:
    text = "估计左删失 Tobit 模型，报告 σ、对数似然与 LR 检验。"
    c = task_contract.extract(text)
    checks = contract_mod.check_contract(
        c, "tobit", _bundle({"tobit_sigma": 0.013, "tobit_logL": 45877.0, "tobit_lr_stat": -21853.0}, 20486)
    )
    assert any(x.status == "failed" and "Tobit" in x.name for x in checks)


def test_reference_sample_rejects_pooled_scale() -> None:
    text = "在与 Q010 相同的样本上估计 CAPM。"
    c = task_contract.extract(text)
    checks = contract_mod.check_contract(c, "sm.OLS(y, X).fit()", _bundle({"sample_size": 182313}, 182313))
    assert any(x.status == "failed" and "引用题" in x.name for x in checks)


def test_stock_code_alias_accepts_chinese_name() -> None:
    text = "以沪深300（000300）日收盘计算日对数收益率（%），估计 GARCH(1,1)。"
    c = task_contract.extract(text)
    checks = contract_mod.check_contract(
        c, "df[df['指数名称']=='沪深300']", _bundle({"omega": 0.02, "alpha": 0.07, "beta": 0.92})
    )
    assert not [x for x in checks if x.status == "failed" and x.fatal]


def test_prompt_contains_task_contract() -> None:
    messages = prompts.build_messages(
        question_text="样本期 2021-01~2024-12，检验平行趋势。",
    )
    user = messages[-1].content
    assert "任务契约" in user
    assert "2021-01~2024-12" in user
    assert "平行趋势" in user


def test_export_merges_output_answer_into_model() -> None:
    record = {
        "models": [{"model_id": "deepseek", "name": "DeepSeek"}],
        "outputs": [
            {
                "model_id": "deepseek",
                "version_no": 2,
                "status": "succeeded",
                "answer": "真实结论",
                "answer_source": "result_json",
                "result_json": {"metrics": {"beta": 1.0}},
                "result_json_ok": True,
                "metrics": [{"key": "beta", "value": 1.0}],
                "sample_size": 190,
                "final_attempt_no": 2,
                "final_code": "print(1)",
                "final_stdout": "1",
                "final_stderr": "",
            }
        ],
    }
    exported = export_payload(record)
    assert exported["models"][0]["answer"] == "真实结论"
    assert exported["models"][0]["final_answer"] == "真实结论"
    assert exported["models"][0]["metrics"][0]["value"] == 1.0
    assert exported["answer"] == "真实结论"
