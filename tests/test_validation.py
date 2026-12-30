r"""A12 独立结果校验的单元测试（不联网、不调模型、不碰真实数据库、不执行模型代码）。

覆盖需求书的 11 个测试场景里**可以纯确定性验证**的部分（场景 11 接口兼容性在
tests/test_validation_e2e.py 里，用真后端 + 真执行器跑）：

  场景 1  全部正确 → passed（用真实夹具 tests/fixtures/capm_monthly.csv 真算）
  场景 2  缺少用户要求的指标 → failed，并列出缺哪几项
  场景 3  变量不存在 / 等价命名 → failed / passed+证据
  场景 4  指标互相矛盾（t ≠ 系数/标准误）→ failed
  场景 5  与独立计算不一致 → failed，保留两者数值与差异
  场景 6  NaN / inf / 样本量为 0 → failed
  场景 7  A10 判 needs_revision 且 A11 到重试上限 → 不得判通过
  场景 8  题目以文件方式上传 → 能读出要求，不得"题目为空却通过"
  场景 9  信息不足做独立计算 → unverifiable，不编造数值
  场景 10 多模型 → 各自独立校验，互不混用

⚠️ 本文件**没有调用任何大模型**：被测对象本身就是确定性规则，输入是构造出来的
`attempts` 与真实数据文件。真实模型联调见 tools/real_validation_check.py。

运行：
    .\.venv\Scripts\python.exe tests\test_validation.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.validation import calculations, dataset, metrics, requirements, rules  # noqa: E402
from app.services.validation import validate_many, validate_run  # noqa: E402
from app.services.validation.validator import final_attempt  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "capm_monthly.csv"

PASSED: list[str] = []
FAILED: list[str] = []

CAPM_QUESTION = (
    "使用CAPM模型分析基金超额收益与市场超额收益之间的关系，"
    "计算alpha、beta、t统计量、p值和R2，并说明回归结果。"
)

CAPM_CODE = (
    "import json\nimport pandas as pd\nimport statsmodels.api as sm\n\n"
    'df = pd.read_csv("capm.csv")\n'
    'df["mkt_excess"] = df["mkt_ret"] - df["rf"]\n'
    'df["excess"] = df["stock_ret"] - df["rf"]\n'
    'X = sm.add_constant(df["mkt_excess"])\n'
    'model = sm.OLS(df["excess"], X).fit()\n'
    "print(model.summary())\n"
    'print("RESULT_JSON: " + json.dumps(payload, ensure_ascii=False))\n'
)


def check(name: str, cond: bool, detail: str = "") -> bool:
    if cond:
        PASSED.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


# --------------------------------------------------------------------------
# 构造数据与执行记录
# --------------------------------------------------------------------------
def write_capm_csv(path: Path, *, rf: bool = True, n: int = 72) -> Path:
    """造一份干净的月度 CAPM 数据（固定种子，可复现）：y = 0.001 + 1.05x + eps。"""
    rng = np.random.default_rng(20261220)
    x = rng.normal(0.006, 0.05, n)
    eps = rng.normal(0, 0.02, n)
    y = 0.0008 + 1.05 * x + eps
    frame = {"date": pd.period_range("2019-01", periods=n, freq="M").astype(str)}
    frame["stock_ret"] = y
    frame["mkt_ret"] = x
    if rf:
        frame["rf"] = 0.002
    pd.DataFrame(frame).to_csv(path, index=False)
    return path


def entry(path: Path, staged: str | None = None) -> dict:
    return {
        "name": path.name,
        "path": str(path),
        "ext": path.suffix.lstrip("."),
        "staged_name": staged or path.name,
    }


def make_attempt(
    *,
    code: str = CAPM_CODE,
    payload: dict | None = None,
    status: str = "success",
    exit_code: int | None = 0,
    executed: bool = True,
    exec_files: tuple[str, ...] = ("capm.csv",),
    index: int = 1,
    correction: dict | None = None,
    decision: dict | None = None,
    stdout_extra: str = "",
    stderr: str = "",
) -> dict:
    lines = [stdout_extra] if stdout_extra else []
    if payload is not None:
        lines.append("RESULT_JSON: " + json.dumps(payload, ensure_ascii=False))
    attempt = {
        "index": index,
        "code": code,
        "status": status,
        "exit_code": exit_code,
        "stdout": "\n".join(lines),
        "stderr": stderr,
        "exec_files": list(exec_files),
        "executed_at": "2026-12-20T10:00:00+08:00" if executed else "",
    }
    if correction is not None:
        attempt["correction"] = correction
    if decision is not None:
        attempt["decision"] = decision
    return attempt


def capm_payload(**overrides) -> dict:
    payload = {
        "task": "capm",
        "sample_size": 72,
        "metrics": {
            "alpha": 0.0008,
            "beta": 1.05,
            "se_beta": 0.02,
            "t_beta": 52.5,
            "p_beta": 0.0,
            "r2": 0.92,
        },
        "conclusion": "beta 显著为正，市场收益能解释大部分波动",
        "missing": "",
    }
    payload.update(overrides)
    return payload


def real_payload(entries: list[dict], *, conclusion: str = "beta 显著为正，市场收益能解释大部分波动") -> dict:
    """用独立重算得到的真实数值造一份“完全正确”的 RESULT_JSON，避免测试本身引入偏差。"""
    bundle = dataset.load_bundle(entries)
    variants, why = calculations.compute_capm_variants(bundle)
    if not variants:  # pragma: no cover - 数据是测试自己造的，走不到这里
        raise AssertionError(f"独立重算失败：{why}")
    m = variants[0]["metrics"]
    return {
        "task": "capm",
        "sample_size": int(m["sample_size"]),
        "metrics": {
            "alpha": round(m["alpha"], 8),
            "beta": round(m["beta"], 6),
            "se_beta": round(m["se_beta"], 6),
            "t_beta": round(m["t_beta"], 4),
            "p_beta": round(m["p_beta"], 6),
            "r2": round(m["r2"], 6),
        },
        "conclusion": conclusion,
        "missing": "",
    }


def find_check(report, name_part: str, category: str = ""):
    for c in report.checks:
        if name_part in c.name and (not category or c.category == category):
            return c
    return None


def statuses(report) -> list[str]:
    return [c.status for c in report.checks]


# --------------------------------------------------------------------------
# 规则目录 / 工具函数
# --------------------------------------------------------------------------
def test_rules() -> None:
    print("\n== 规则目录与比较函数 ==")
    check("键名映射 beta", rules.match_key("beta") == "beta")
    check("键名映射 r_squared→r2", rules.match_key("r_squared") == "r2")
    check("键名映射 nobs→sample_size", rules.match_key("nobs") == "sample_size")
    check("键名映射 pvalue→p_beta", rules.match_key("pvalue") == "p_beta")
    # 真实模型常把系数写在前面 / 带稳健后缀（实测 DeepSeek 就是这么输出的）
    check("键名映射 beta_t→t_beta", rules.match_key("beta_t") == "t_beta")
    check("键名映射 beta_p→p_beta", rules.match_key("beta_p") == "p_beta")
    check("键名映射 beta_se→se_beta", rules.match_key("beta_se") == "se_beta")
    check("键名映射 beta_t_hc1→t_beta", rules.match_key("beta_t_hc1") == "t_beta")
    check("键名映射 alpha_t→t_alpha", rules.match_key("alpha_t") == "t_alpha")
    check("键名映射 r2_adj→adj_r2", rules.match_key("r2_adj") == "adj_r2")

    spec = rules.METRIC_CATALOG["p_beta"]
    check("p 值 1.2 违反 [0,1]", bool(spec.constraint_violation(1.2)))
    check("p 值 0.03 合法", spec.constraint_violation(0.03) == "")
    check("R² -0.1 违反 [0,1]", bool(rules.METRIC_CATALOG["r2"].constraint_violation(-0.1)))
    check("标准误 0 违反“必须为正”", bool(rules.METRIC_CATALOG["se_beta"].constraint_violation(0.0)))
    check("样本量 72.5 违反整数约束", bool(rules.METRIC_CATALOG["sample_size"].constraint_violation(72.5)))
    check("NaN 被判为无效应", bool(rules.METRIC_CATALOG["beta"].constraint_violation(float("nan"))))

    st, diff, _ = rules.compare("beta", 1.05, 1.05)
    check("compare 完全相同 → passed", st == "passed" and diff == 0)
    st1, _, _ = rules.compare("beta", 1.06, 1.05)  # 约 0.95% < 1%
    check("compare 误差在容差内 → passed", st1 == "passed")
    st2, _, _ = rules.compare("beta", 1.07, 1.05)  # 约 1.9%，1~2 倍容差
    check("compare 超容差但不大 → partial", st2 == "partial")
    st3, _, _ = rules.compare("beta", 1.30, 1.05)  # 约 19%
    check("compare 明显不一致 → failed", st3 == "failed")
    st4, _, _ = rules.compare("p_beta", 0.3, 0.0001)
    check("p 值按绝对误差判定 → failed", st4 == "failed")
    # 系数接近 0、按 4 位小数上报：相对误差会被放大成 100%，用绝对容差兜底
    st5, d5, msg5 = rules.compare("alpha", 0.0, -0.0000302)
    check("alpha≈0 按 4 位小数上报 → 绝对容差内 passed", st5 == "passed", msg5)
    st6, _, _ = rules.compare("alpha", 0.0, -0.0003)
    check("alpha 上报 0 但独立值 -0.0003 → 仍然 failed", st6 == "failed")

    check("中文紧贴英文也能识别指标", rules.detect_metrics("计算alpha和R2") == ["alpha", "r2"])
    check("能识别 CAPM 任务族", [f.key for f in rules.detect_families("用CAPM做回归")] == ["capm"])
    check(
        "认不出方法时不擅自假定",
        rules.detect_families("帮我分析一下这份数据") == [],
    )


# --------------------------------------------------------------------------
# 题目解析
# --------------------------------------------------------------------------
def test_requirements() -> None:
    print("\n== 题目解析（任务要求拆解） ==")
    reqs = requirements.analyze(CAPM_QUESTION)
    check("识别 CAPM 任务族", reqs.family_keys == ["capm"])
    check(
        "拆出 alpha/beta/t/p/R² 五项指标",
        reqs.metrics == ["alpha", "beta", "t_beta", "p_beta", "r2"],
        f"实际 {reqs.metrics}",
    )
    check("识别“说明回归结果”的结论要求", reqs.wants_conclusion is True)

    vague = requirements.analyze("帮我看看这份数据")
    check("题目没写方法 → 不假定方法", vague.families == [])
    check("题目没写指标 → 不补指标", vague.metrics == [])
    check("题目过泛 → 记歧义", any("没有识别出明确的模型" in n for n in vague.notes))

    q2 = requirements.analyze("使用 mkt_excess 作为市场因子，计算 beta")
    check("识别题目点名的变量 mkt_excess", [v.key for v in q2.variables] == ["mkt_excess"])

    q3 = requirements.analyze("样本区间为 2019-2021 年，计算 beta")
    check("识别样本区间", q3.samples == [(2019, 2021)])

    q4 = requirements.analyze("计算年化收益率和夏普比率")
    check("要求年化但没说频率 → 记歧义", any("频率" in n for n in q4.notes))

    empty = requirements.analyze("", "")
    check("空题目 → has_content=False", empty.has_content is False)


# --------------------------------------------------------------------------
# 场景 1：全部正确
# --------------------------------------------------------------------------
def test_scenario_all_correct(tmp: Path) -> None:
    print("\n== 场景 1：结果全部正确 → passed ==")
    csv = write_capm_csv(tmp / "capm.csv")
    entries = [entry(csv)]
    bundle = dataset.load_bundle(entries)
    variants, why = calculations.compute_capm_variants(bundle)
    check("能从原始数据独立重算 CAPM", len(variants) == 2, why or "两种口径都算出来了")

    real = variants[-1]["metrics"]
    payload = {
        "task": "capm",
        "sample_size": int(real["sample_size"]),
        "metrics": {
            "alpha": round(real["alpha"], 8),
            "beta": round(real["beta"], 6),
            "se_beta": round(real["se_beta"], 6),
            "t_beta": round(real["t_beta"], 4),
            "p_beta": round(real["p_beta"], 6),
            "r2": round(real["r2"], 6),
        },
        "conclusion": "beta 约为 1.05，市场风险是主要解释变量",
        "missing": "",
    }
    report = validate_run(
        attempts=[make_attempt(payload=payload)],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m1",
    )
    check("总体状态 = passed", report.validation_status == "passed", report.summary)
    check("没有 failed 项", report.counts["failed_count"] == 0)

    metric_checks = [c for c in report.checks if c.category == "metric"]
    check("逐项检查了用户要的 5 个指标", len(metric_checks) >= 5, f"{len(metric_checks)} 项")
    beta_calc = find_check(report, "独立重算一致：Beta")
    check("beta 做了独立重算比对", beta_calc is not None and beta_calc.status == "passed")
    check(
        "独立重算的证据里写明两边数值",
        bool(beta_calc) and "独立重算" in beta_calc.expected and "模型上报" in beta_calc.actual,
    )
    check(
        "报告记录被执行的是第几次尝试",
        report.attempt_index == 1 and report.version and report.checked_at,
    )
    check("overall_score 保持 null（本阶段不做评分）", report.as_dict()["overall_score"] is None)

    # 真实夹具（72×4，含 rf）也要能跑通，且“超额收益口径”不被误判
    entries2 = [entry(FIXTURE, staged="capm_monthly.csv")]
    bundle2 = dataset.load_bundle(entries2)
    v2, _ = calculations.compute_capm_variants(bundle2)
    real2 = v2[0]["metrics"]
    report2 = validate_run(
        attempts=[
            make_attempt(
                payload={
                    "task": "capm",
                    "sample_size": int(real2["sample_size"]),
                    "metrics": {
                        "alpha": round(real2["alpha"], 8),
                        "beta": round(real2["beta"], 6),
                        "t_beta": round(real2["t_beta"], 4),
                        "p_beta": round(real2["p_beta"], 6),
                        "r2": round(real2["r2"], 6),
                    },
                    "conclusion": "市场因子解释力强",
                    "missing": "",
                },
                code=CAPM_CODE.replace('"capm.csv"', '"capm_monthly.csv"'),
                exec_files=("capm_monthly.csv",),
            )
        ],
        question_text=CAPM_QUESTION,
        data_entries=entries2,
        model_id="m1b",
    )
    check(
        "真实夹具上全部正确 → passed",
        report2.validation_status == "passed",
        report2.summary,
    )
    check(
        "真实夹具的 alpha/beta 可被独立重算复现",
        find_check(report2, "独立重算一致：Beta") is not None
        and find_check(report2, "独立重算一致：Beta").status == "passed"
        and find_check(report2, "独立重算一致：Alpha").status == "passed",
    )


# --------------------------------------------------------------------------
# 场景 2：缺少用户要求的指标
# --------------------------------------------------------------------------
def test_scenario_missing_metric(tmp: Path) -> None:
    print("\n== 场景 2：缺少用户要求的统计指标 → failed ==")
    csv = write_capm_csv(tmp / "capm2.csv")
    entries = [entry(csv, staged="capm.csv")]
    payload = {
        "task": "capm",
        "sample_size": 72,
        "metrics": {"alpha": 0.0008, "beta": 1.05, "r2": 0.92},  # 少了 t、p
        "conclusion": "beta 显著",
        "missing": "没有计算 t 统计量和 p 值",
    }
    report = validate_run(
        attempts=[make_attempt(payload=payload)],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m2",
    )
    check("总体状态 = failed", report.validation_status == "failed", report.summary)
    t_check = find_check(report, "指标存在：Beta 的 t 统计量")
    p_check = find_check(report, "指标存在：Beta 的 p 值")
    check("t 统计量缺失被标 failed", t_check is not None and t_check.status == "failed")
    check("p 值缺失被标 failed", p_check is not None and p_check.status == "failed")
    check(
        "失败项写清“预期输出什么、实际没有”",
        bool(t_check) and "t" in t_check.expected and ("没有输出" in t_check.actual or "只" in t_check.actual),
        t_check.actual if t_check else "",
    )
    check("issues 里列出缺失项", any("t 统计量" in i for i in report.issues), str(report.issues[:2]))

    # 只在结论文字里提“p=0.03”，没有真实数值输出 → 仍算没算出来
    payload2 = dict(payload)
    payload2["conclusion"] = "beta 显著，p 值为 0.03，t 统计量为 4.2"
    report2 = validate_run(
        attempts=[make_attempt(payload=payload2)],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m2b",
    )
    t2 = find_check(report2, "指标存在：Beta 的 t 统计量")
    check(
        "只在文字里提到指标不算通过",
        report2.validation_status == "failed" and t2 is not None and t2.status == "failed"
        and "只在文字说明里提到" in t2.actual,
        t2.actual if t2 else "",
    )


# --------------------------------------------------------------------------
# 场景 3：变量不存在 / 等价命名
# --------------------------------------------------------------------------
def test_scenario_variable(tmp: Path) -> None:
    print("\n== 场景 3：变量不存在 ==")
    csv = write_capm_csv(tmp / "capm3.csv")
    entries = [entry(csv, staged="capm.csv")]

    report = validate_run(
        attempts=[make_attempt(payload=real_payload(entries))],
        question_text="使用 size 作为规模控制变量，计算 alpha 和 beta",
        data_entries=entries,
        model_id="m3",
    )
    var_check = find_check(report, "变量存在：size", category="variable")
    check("变量 size 不存在 → 该检查 failed", var_check is not None and var_check.status == "failed")
    check(
        "写明预期变量与实际列名",
        bool(var_check) and "size" in var_check.expected and "stock_ret" in var_check.actual,
        var_check.actual if var_check else "",
    )
    check("代码能跑也拦得住：总体 failed", report.validation_status == "failed", report.summary)

    # 等价命名：数据里叫 mkt_rf，题目写 mkt_excess
    csv2 = tmp / "capm_equiv.csv"
    frame = pd.read_csv(csv)
    frame = frame.rename(columns={"mkt_ret": "mkt_rf"})
    frame.to_csv(csv2, index=False)
    entries2 = [entry(csv2, staged="capm_equiv.csv")]
    report2 = validate_run(
        attempts=[
            make_attempt(
                payload=real_payload(entries2),
                code=CAPM_CODE.replace("capm.csv", "capm_equiv.csv").replace('"mkt_ret"', '"mkt_rf"'),
                exec_files=("capm_equiv.csv",),
            )
        ],
        question_text="使用 mkt_excess 作为市场因子，计算 alpha 和 beta",
        data_entries=entries2,
        model_id="m3b",
    )
    eq = find_check(report2, "变量存在：mkt_excess", category="variable")
    check("等价命名（mkt_excess ≈ mkt_rf）判 passed", eq is not None and eq.status == "passed")
    check("等价命名给出证据", bool(eq) and "等价" in (eq.evidence or ""), eq.evidence if eq else "")

    # 代码读了不属于本次任务的文件
    report3 = validate_run(
        attempts=[
            make_attempt(
                payload=real_payload(entries),
                code=CAPM_CODE.replace("capm.csv", "other_task.csv"),
                exec_files=("capm.csv",),
            )
        ],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m3c",
    )
    other = find_check(report3, "读取文件：other_task.csv", category="variable")
    check("读了别的任务的文件 → failed", other is not None and other.status == "failed")
    check("串文件也会让总体不通过", report3.validation_status == "failed")


# --------------------------------------------------------------------------
# 场景 4：指标之间自相矛盾
# --------------------------------------------------------------------------
def test_scenario_inconsistent(tmp: Path) -> None:
    print("\n== 场景 4：统计指标自相矛盾（t ≠ 系数/标准误） ==")
    csv = write_capm_csv(tmp / "capm4.csv")
    entries = [entry(csv, staged="capm.csv")]
    base = real_payload(entries)          # 除被篡改的字段外，其它指标都与真实计算一致
    beta = base["metrics"]["beta"]
    payload = json.loads(json.dumps(base))
    payload["metrics"]["se_beta"] = 0.30          # beta/0.30 与下面的 t 差一个量级
    payload["metrics"]["t_beta"] = 20.0
    report = validate_run(
        attempts=[make_attempt(payload=payload)],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m4",
    )
    t_check = find_check(report, "一致性：t(beta) = beta/标准误")
    check("t 与系数/标准误不匹配被发现", t_check is not None and t_check.status == "failed")
    check(
        "写明换算依据（应为多少、实际多少）",
        bool(t_check) and "应为" in t_check.expected and "相对偏差" in t_check.actual,
        f"{t_check.expected} / {t_check.actual}" if t_check else "",
    )
    check("总体 failed", report.validation_status == "failed", report.summary)

    # 一致时应通过：se 取 beta/t，t 保持 20
    payload_ok = json.loads(json.dumps(payload))
    payload_ok["metrics"]["se_beta"] = round(beta / 20.0, 6)
    report_ok = validate_run(
        attempts=[make_attempt(payload=payload_ok)],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m4b",
    )
    t_ok = find_check(report_ok, "一致性：t(beta) = beta/标准误")
    check("自洽时不报错", t_ok is not None and t_ok.status == "passed",
          t_ok.expected + " / " + t_ok.actual if t_ok else "")

    # R² 越界（数学上不可能）
    payload_bad = json.loads(json.dumps(base))
    payload_bad["metrics"]["r2"] = 1.4
    report_bad = validate_run(
        attempts=[make_attempt(payload=payload_bad)],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m4c",
    )
    r2_check = find_check(report_bad, "指标有效：R²")
    check("R² > 1 被判无效", r2_check is not None and r2_check.status == "failed")


# --------------------------------------------------------------------------
# 场景 5：与独立计算不一致
# --------------------------------------------------------------------------
def test_scenario_mismatch(tmp: Path) -> None:
    print("\n== 场景 5：计算结果与独立重算不一致 ==")
    csv = write_capm_csv(tmp / "capm5.csv")
    entries = [entry(csv, staged="capm.csv")]
    bundle = dataset.load_bundle(entries)
    variants, _ = calculations.compute_capm_variants(bundle)
    real = variants[0]["metrics"]

    wrong = json.loads(json.dumps({
        "task": "capm",
        "sample_size": int(real["sample_size"]),
        "metrics": {
            "alpha": round(real["alpha"], 8),
            "beta": round(real["beta"] * 1.25, 6),  # 故意错 25%
            "t_beta": round(real["t_beta"], 4),
            "p_beta": round(real["p_beta"], 6),
            "r2": round(real["r2"], 6),
        },
        "conclusion": "beta 显著",
        "missing": "",
    }))
    report = validate_run(
        attempts=[make_attempt(payload=wrong)],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m5",
    )
    beta = find_check(report, "独立重算一致：Beta")
    check("beta 与独立重算差 25% → failed", beta is not None and beta.status == "failed")
    check(
        "保留两个数值与差异",
        bool(beta) and f"{real['beta']:.6g}" in beta.expected
        and f"{wrong['metrics']['beta']:.6g}" in beta.actual and "差异" in beta.evidence,
        f"{beta.expected} | {beta.actual} | {beta.evidence}" if beta else "",
    )
    check("总体 failed", report.validation_status == "failed", report.summary)

    # 差异落在 1~2 倍容差：应当 partial（可能是口径/精度差异），不武断判错
    slight = json.loads(json.dumps(wrong))
    slight["metrics"]["beta"] = round(real["beta"] * 1.015, 6)
    report2 = validate_run(
        attempts=[make_attempt(payload=slight)],
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m5b",
    )
    beta2 = find_check(report2, "独立重算一致：Beta")
    check("小幅差异 → partial 而不是 failed", beta2 is not None and beta2.status == "partial")
    check("partial 时总体不通过（partial）", report2.validation_status == "partial", report2.summary)


# --------------------------------------------------------------------------
# 场景 6：NaN / inf / 样本量为 0
# --------------------------------------------------------------------------
def test_scenario_invalid_values(tmp: Path) -> None:
    print("\n== 场景 6：缺失值 / 无效值 ==")
    csv = write_capm_csv(tmp / "capm6.csv")
    entries = [entry(csv, staged="capm.csv")]

    payload = real_payload(entries)
    payload["metrics"]["r2"] = float("nan")
    payload["metrics"]["beta"] = float("inf")
    payload["sample_size"] = 0
    report = validate_run(
        attempts=[make_attempt(payload=payload)],
        question_text=CAPM_QUESTION + "同时报告样本量",
        data_entries=entries,
        model_id="m6",
    )
    r2_check = find_check(report, "指标有效：R²")
    beta_check = find_check(report, "指标有效：Beta")
    n_check = find_check(report, "指标有效：样本量")
    check("R² = NaN 被判无效", r2_check is not None and r2_check.status == "failed")
    check("beta = inf 被判无效", beta_check is not None and beta_check.status == "failed")
    check("样本量 0 被判无效", n_check is not None and n_check.status == "failed")
    check("不能说通过", report.validation_status == "failed", report.summary)

    # 数据里整列为空 → 变量有效性 failed
    empty_csv = tmp / "capm_empty.csv"
    frame = pd.read_csv(csv)
    frame["rf"] = np.nan
    frame.to_csv(empty_csv, index=False)
    entries2 = [entry(empty_csv, staged="capm_empty.csv")]
    code = CAPM_CODE.replace("capm.csv", "capm_empty.csv")
    report2 = validate_run(
        attempts=[make_attempt(payload=real_payload(entries2), code=code, exec_files=("capm_empty.csv",))],
        question_text=CAPM_QUESTION,
        data_entries=entries2,
        model_id="m6b",
    )
    # 代码里用了 rf（整列为空），应当被变量有效性检查拦下
    check("整列为空的字段被判无效", report2.validation_status == "failed", report2.summary)

    # 数据里含 inf
    inf_csv = tmp / "capm_inf.csv"
    frame2 = pd.read_csv(csv)
    frame2.loc[0, "mkt_ret"] = np.inf
    frame2.to_csv(inf_csv, index=False)
    entries3 = [entry(inf_csv, staged="capm_inf.csv")]
    report3 = validate_run(
        attempts=[
            make_attempt(
                payload=real_payload(entries3),
                code=CAPM_CODE.replace("capm.csv", "capm_inf.csv"),
                exec_files=("capm_inf.csv",),
            )
        ],
        question_text=CAPM_QUESTION,
        data_entries=entries3,
        model_id="m6c",
    )
    inf_check = find_check(report3, "变量无无穷值", category="variable")
    check("数据出现 inf 被发现", inf_check is not None and inf_check.status == "failed")


# --------------------------------------------------------------------------
# 场景 7：A10 判 needs_revision 且 A11 到上限
# --------------------------------------------------------------------------
def test_scenario_unfinished(tmp: Path) -> None:
    print("\n== 场景 7：任务本身未完成（A10 needs_revision + A11 到上限） ==")
    csv = write_capm_csv(tmp / "capm7.csv")
    entries = [entry(csv, staged="capm.csv")]
    attempts = [
        make_attempt(
            payload=None,
            status="failed",
            exit_code=1,
            stderr="NameError: name 'alpha' is not defined",
            index=1,
        ),
        make_attempt(
            payload={"task": "capm", "sample_size": 72, "metrics": {"beta": 1.05},
                     "conclusion": "", "missing": "alpha 计算报错"},
            status="failed",
            exit_code=1,
            stderr="NameError: name 'alpha' is not defined",
            index=2,
            correction={
                "status": "max_retries",
                "retry_count": 3,
                "max_retries": 3,
                "attempts": 3,
            },
            decision={"ok": True, "decision": "needs_revision", "confidence": "high"},
        ),
    ]
    report = validate_run(
        attempts=attempts,
        question_text=CAPM_QUESTION,
        data_entries=entries,
        model_id="m7",
    )
    check("A10 说 needs_revision、A11 到上限 → 不能判通过", report.validation_status == "failed", report.summary)
    check("记录纠错状态与重试次数", report.correction_status == "max_retries" and report.retry_count == 3
          and report.max_retries == 3)
    check("记录 A10 的决策供追溯", report.decision == "needs_revision" and report.decision_ok is True)
    check("用最后一次执行的记录（第 2 次）", report.attempt_index == 2)
    exec_check = find_check(report, "最终执行成功")
    check("最终执行失败被记录", exec_check is not None and exec_check.status == "failed")


# --------------------------------------------------------------------------
# 场景 8：题目以文件方式上传
# --------------------------------------------------------------------------
def test_scenario_question_doc(tmp: Path) -> None:
    print("\n== 场景 8：题目来自文件 ==")
    csv = write_capm_csv(tmp / "capm8.csv")
    entries = [entry(csv, staged="capm.csv")]
    doc = (
        "课程作业 3：CAPM 检验\n"
        "1. 使用 CAPM 模型，市场组合用 mkt_ret，个股收益用 stock_ret；\n"
        "2. 输出 alpha、beta、t 统计量、p 值和 R2；\n"
        "3. 对结果做简要说明。\n"
    )
    report = validate_run(
        attempts=[make_attempt(payload=real_payload(entries))],
        question_text="",
        question_doc=doc,
        data_entries=entries,
        model_id="m8",
    )
    req_check = find_check(report, "题目可用", category="requirement")
    check("题目文件被算作题目", req_check is not None and req_check.status == "passed")
    check("标明来源是题目文件", "文件" in (req_check.actual if req_check else ""))
    check("题目文件里的指标要求被拆出来", len([c for c in report.checks if c.category == "metric"]) >= 5)
    check("不会出现“题目为空却通过”", report.validation_status in {"passed", "partial", "failed"})

    # 题目文件里的变量名也要能核对
    report2 = validate_run(
        attempts=[make_attempt(payload=real_payload(entries))],
        question_text="",
        question_doc="使用 mkt_excess 作为市场因子，计算 beta。",
        data_entries=entries,
        model_id="m8b",
    )
    var_check = find_check(report2, "变量存在：mkt_excess", category="variable")
    check("题目文件点名的变量被检查", var_check is not None, var_check.status if var_check else "未找到")

    empty = validate_run(
        attempts=[make_attempt(payload=real_payload(entries))],
        question_text="",
        question_doc="",
        data_entries=entries,
        model_id="m8c",
    )
    empty_check = find_check(empty, "题目可用", category="requirement")
    check("完全没有题目 → 标 failed，绝不给通过", empty_check is not None
          and empty_check.status == "failed" and empty.validation_status != "passed")


# --------------------------------------------------------------------------
# 场景 9：信息不足，无法独立计算
# --------------------------------------------------------------------------
def test_scenario_not_enough_info(tmp: Path) -> None:
    print("\n== 场景 9：信息不足 → unverifiable，不编造 ==")
    # 组合绩效：题目没给频率
    strategy = tmp / "strategy.csv"
    rng = np.random.default_rng(11)
    rets = rng.normal(0.001, 0.03, 60)
    pd.DataFrame({"date": pd.period_range("2020-01", periods=60, freq="M").astype(str),
                  "ret": rets}).to_csv(strategy, index=False)
    entries = [entry(strategy, staged="strategy.csv")]
    code = (
        "import json\nimport numpy as np\nimport pandas as pd\n\n"
        'df = pd.read_csv("strategy.csv")\n'
        'nav = (1 + df["ret"]).cumprod()\n'
        "dd = (nav / nav.cummax() - 1).min()\n"
        'sharpe = df["ret"].mean() / df["ret"].std()\n'
    )
    payload = {"task": "portfolio", "sample_size": 60,
               "metrics": {"sharpe": 0.0333, "max_drawdown": -0.18},
               "conclusion": "组合夏普偏低", "missing": ""}
    report = validate_run(
        attempts=[make_attempt(payload=payload, code=code, exec_files=("strategy.csv",))],
        question_text="计算投资组合的夏普比率和最大回撤",
        data_entries=entries,
        model_id="m9",
    )
    port = find_check(report, "独立重算组合绩效")
    check("频率未知 → 标 unverifiable", port is not None and port.status == "unverifiable")
    check("说明缺什么（频率）", bool(port) and "频率" in (port.actual + port.message))
    check("不编造数值：总体不是 passed", report.validation_status != "passed", report.summary)

    # 数据文件读不出来
    missing_entry = {"name": "gone.csv", "path": str(tmp / "gone.csv"), "ext": "csv", "staged_name": "gone.csv"}
    report2 = validate_run(
        attempts=[make_attempt(payload=capm_payload(), exec_files=("gone.csv",))],
        question_text=CAPM_QUESTION,
        data_entries=[missing_entry],
        model_id="m9b",
    )
    recalc = find_check(report2, "独立重算", category="calculation")
    check("数据读不到 → 重算 unverifiable", recalc is not None and recalc.status == "unverifiable")
    check("不因数据缺失就判通过", report2.validation_status in {"unverifiable", "partial", "failed"},
          report2.validation_status)

    # 多列数值、题目没说算哪一列的均值 → 不猜
    csv = write_capm_csv(tmp / "capm9.csv")
    entries3 = [entry(csv, staged="capm.csv")]
    report3 = validate_run(
        attempts=[make_attempt(payload={"task": "desc", "sample_size": 72,
                                       "metrics": {"mean": 0.006}, "conclusion": "均值约 0.6%", "missing": ""})],
        question_text="计算均值",
        data_entries=entries3,
        model_id="m9c",
    )
    desc = find_check(report3, "独立重算描述统计")
    check("无法唯一定位列 → unverifiable", desc is not None and desc.status == "unverifiable")


# --------------------------------------------------------------------------
# 场景 10：多模型各自独立校验
# --------------------------------------------------------------------------
def test_scenario_multi_model(tmp: Path) -> None:
    print("\n== 场景 10：多模型独立校验 ==")
    csv = write_capm_csv(tmp / "capm10.csv")
    entries = [entry(csv, staged="capm.csv")]
    good = real_payload(entries)
    bad = {"task": "capm", "sample_size": 72, "metrics": {"beta": 1.05},
           "conclusion": "只有 beta", "missing": "没有 alpha、t、p、R2"}
    runs = [
        {"model_id": "deepseek", "model_name": "DeepSeek", "attempts": [make_attempt(payload=good, index=1)]},
        {"model_id": "doubao", "model_name": "豆包", "attempts": [
            make_attempt(payload=None, status="failed", exit_code=1, index=1),
            make_attempt(payload=bad, index=2),
        ]},
    ]
    out = validate_many(runs, question_text=CAPM_QUESTION, data_entries=entries)
    check("两个模型都有各自的报告", set(out) == {"deepseek", "doubao"})
    check("模型 1 通过", out["deepseek"]["validation_status"] == "passed", out["deepseek"]["summary"])
    check("模型 2 不通过（缺指标）", out["doubao"]["validation_status"] == "failed", out["doubao"]["summary"])
    check("各模型只用自己的执行记录", out["deepseek"]["attempt_index"] == 1 and out["doubao"]["attempt_index"] == 2)
    check("报告里带 model_id，便于 A13/A14 区分", out["doubao"]["model_id"] == "doubao")
    check("结构字段齐全",
          all(k in out["deepseek"] for k in (
              "validation_status", "summary", "overall_score", "checks", "passed_count",
              "failed_count", "partial_count", "unverifiable_count", "issues", "warnings")))


# --------------------------------------------------------------------------
# 执行记录边界：没有代码 / 没执行 / 基础设施错误
# --------------------------------------------------------------------------
def test_scenario_blocked(tmp: Path) -> None:
    print("\n== 边界：没有代码 / 没执行 / infra_error ==")
    r0 = validate_run(attempts=[], question_text=CAPM_QUESTION, model_id="b0")
    check("没有任何执行记录 → unverifiable", r0.validation_status == "unverifiable")
    check("说明原因", "没有任何执行记录" in r0.summary, r0.summary)

    r1 = validate_run(attempts=[{"index": 1, "code": "", "status": "failed"}],
                      question_text=CAPM_QUESTION, model_id="b1")
    check("没有最终代码 → unverifiable", r1.validation_status == "unverifiable" and "代码" in r1.summary)

    r2 = validate_run(
        attempts=[make_attempt(payload=capm_payload(), executed=False)],
        question_text=CAPM_QUESTION,
        model_id="b2",
    )
    check("代码生成但没执行 → unverifiable", r2.validation_status == "unverifiable" and "执行" in r2.summary)

    r3 = validate_run(
        attempts=[make_attempt(payload=None, status="infra_error", exit_code=None,
                              stderr="docker: command not found")],
        question_text=CAPM_QUESTION,
        model_id="b3",
    )
    check("infra_error → unverifiable，不假装算过", r3.validation_status == "unverifiable")
    check("写明是执行环境故障", "执行环境" in r3.summary, r3.summary)

    # final_attempt 要跳过“只生成但没跑”的修复记录
    attempts = [
        make_attempt(payload=capm_payload(), index=1),
        {"index": 2, "code": "print(1)", "status": "failed", "fix_note": "修复调用失败", "executed_at": ""},
    ]
    picked, idx = final_attempt(attempts)
    check("final_attempt 取最后一次真正执行过的记录", idx == 1 and picked is attempts[0])

    r4 = validate_run(
        attempts=[{"index": 1, "code": "x=1", "status": "disabled", "executed_at": ""}],
        question_text=CAPM_QUESTION,
        model_id="b4",
    )
    check("执行器被关闭 → unverifiable", r4.validation_status == "unverifiable")


# --------------------------------------------------------------------------
# 只查用户要求的指标，不强制全套金融指标
# --------------------------------------------------------------------------
def test_scenario_no_forced_metrics(tmp: Path) -> None:
    print("\n== 不强制用户没提的指标 ==")
    csv = write_capm_csv(tmp / "capm11.csv")
    entries = [entry(csv, staged="capm.csv")]
    payload = {"task": "corr", "sample_size": 72, "metrics": {"corr": 0.92},
               "conclusion": "两者相关系数 0.92", "missing": ""}
    code = (
        "import json\nimport pandas as pd\n\n"
        'df = pd.read_csv("capm.csv")\n'
        'c = df["stock_ret"].corr(df["mkt_ret"])\n'
        'print("corr: ", c)\n'
    )
    report = validate_run(
        attempts=[make_attempt(payload=payload, code=code, exec_files=("capm.csv",))],
        question_text="计算 stock_ret 与 mkt_ret 的相关系数",
        data_entries=entries,
        model_id="m11",
    )
    names = [c.name for c in report.checks]
    check("没有强制要求 alpha/beta", not any("Alpha" in n or "Beta" in n for n in names))
    check("没有强制要求夏普/回撤", not any("夏普" in n or "回撤" in n for n in names))
    check("相关系数在 [-1,1] 内 → 通过", find_check(report, "指标存在：相关系数") is not None
          and find_check(report, "指标存在：相关系数").status == "passed")


# --------------------------------------------------------------------------
# 指标键名：普通口径优先于稳健口径（真实模型会同时输出 beta_t 与 beta_t_hc1）
# --------------------------------------------------------------------------
def test_metric_keys() -> None:
    print("\n== 指标提取：普通/稳健口径与 alpha 的 se/t/p ==")
    payload = {
        "metrics": {
            "alpha": 0.0, "alpha_se": 0.0016, "alpha_t": 0.02, "alpha_p": 0.9848,
            "beta": 1.1183, "beta_se": 0.043, "beta_t": 26.03, "beta_p": 0.0,
            "beta_se_hc1": 0.038, "beta_t_hc1": 29.43, "beta_p_hc1": 0.0,
            "r2": 0.8517, "r2_adj": 0.8504,
        }
    }
    stdout = "RESULT_JSON: " + json.dumps(payload, ensure_ascii=False)
    bundle = metrics.extract_metrics(stdout)
    t = bundle.get("t_beta")
    check("普通口径 beta_t 与稳健 beta_t_hc1 同时存在时取普通口径", t is not None and t.value == 26.03,
          f"实际 {t.value if t else None}")
    check("稳健口径不被误标成普通口径", t is not None and t.robust is False)
    se = bundle.get("se_beta")
    check("beta_se 取经典标准误 0.043（不取 hc1 的 0.038）", se is not None and se.value == 0.043)
    check("alpha 的 t 值被识别成 t_alpha", bundle.get("t_alpha") is not None)
    check("alpha 的 p 值被识别成 p_alpha", bundle.get("p_alpha") is not None)
    check("adj_r2 别名 r2_adj 能对上", bundle.get("adj_r2") is not None)


# --------------------------------------------------------------------------
# 验收修复 P1-1：题目里的输出格式标记（RESULT_JSON: {...}）不得当成数据变量
# --------------------------------------------------------------------------
def test_result_json_marker_not_variable() -> None:
    print("\n== 验收修复 P1-1：输出格式标记 vs 真正的数据变量 ==")
    q1 = "请计算 stock_ret 的均值与标准差，打印 `RESULT_JSON: {...}`。"
    r1 = requirements.analyze(q1)
    keys1 = [v.key for v in r1.variables]
    check("反引号里的 `RESULT_JSON: {...}` 不当变量", "RESULT_JSON: {...}" not in keys1, f"实际 {keys1}")
    check("同一句里真正的变量 stock_ret 仍被识别", keys1 == ["stock_ret"], f"实际 {keys1}")

    r2 = requirements.analyze("输出格式：`RESULT_JSON: {\"mean\": ..., \"std\": ...}`，数据列包括 stock_ret")
    keys2 = [v.key for v in r2.variables]
    check("带花括号的 JSON 示例不产生变量", keys2 == ["stock_ret"], f"实际 {keys2}")

    r3 = requirements.analyze("使用 mkt_excess 与 size_factor 做回归")
    check("下划线变量照旧识别",
          sorted(v.key for v in r3.variables) == ["mkt_excess", "size_factor"],
          f"实际 {[v.key for v in r3.variables]}")

    r4 = requirements.analyze("使用 `df[\"stock_ret\"]` 计算均值，并打印 `result_json`")
    check("表达式里只取真正的列名", [v.key for v in r4.variables] == ["stock_ret"],
          f"实际 {[v.key for v in r4.variables]}")

    r5 = requirements.analyze("计算 `RESULT_JSON` 里的 `eps_growth_rate` 均值")
    check("需要检查的变量 eps_growth_rate 不受影响",
          [v.key for v in r5.variables] == ["eps_growth_rate"], f"实际 {[v.key for v in r5.variables]}")

    r6 = requirements.analyze("对 pct_chg 做描述性统计，输出 RESULT_JSON: {...}")
    check("裸写的 RESULT_JSON: {...} 也不当变量（只留 pct_chg）",
          [v.key for v in r6.variables] == ["pct_chg"],
          f"实际 {[v.key for v in r6.variables]}")


# --------------------------------------------------------------------------
# 验收修复 P1-2：标准差别名与计算口径（样本 ddof=1 / 总体 ddof=0）
# --------------------------------------------------------------------------
def test_std_alias_and_ddof(tmp: Path) -> None:
    print("\n== 验收修复 P1-2：标准差别名与口径 ==")
    for raw in ("std_sample", "sample_std", "stdev", "std_dev", "standard_deviation",
                "sample_sd", "std", "stddev", "sd"):
        check(f"键名 {raw} → std", rules.match_key(raw) == "std", f"实际 {rules.match_key(raw)!r}")
    for raw in ("std_pop", "pstdev", "population_std", "std_population"):
        check(f"总体口径键名 {raw} 也认成 std", rules.match_key(raw) == "std",
              f"实际 {rules.match_key(raw)!r}")

    check("std_sample 口径 = 样本(1)", rules.std_ddof("std_sample") == 1)
    check("sample_std 口径 = 样本(1)", rules.std_ddof("sample_std") == 1)
    check("stdev 口径未标注", rules.std_ddof("stdev") is None)
    check("std_pop 口径 = 总体(0)", rules.std_ddof("std_pop") == 0)
    check("pstdev 口径 = 总体(0)", rules.std_ddof("pstdev") == 0)
    check("题目写“样本标准差” → 口径 1", requirements.analyze("计算 stock_ret 的样本标准差").std_ddof == 1)
    check("题目写“总体标准差” → 口径 0", requirements.analyze("计算 stock_ret 的总体标准差").std_ddof == 0)
    check("题目只写“标准差” → 不强制口径", requirements.analyze("计算 stock_ret 的标准差").std_ddof is None)

    csv = write_capm_csv(tmp / "std_alias.csv")
    entries = [entry(csv)]
    frame = pd.read_csv(csv)
    vals = frame["stock_ret"].to_numpy()
    mean_v = float(np.mean(vals))
    sd1 = float(np.std(vals, ddof=1))
    sd0 = float(np.std(vals, ddof=0))
    check("样本/总体标准差数值确实不同（口径必须区分）", abs(sd1 - sd0) > 1e-12, f"{sd1} vs {sd0}")

    q = "请使用 stock_ret 计算均值与标准差，输出 RESULT_JSON。"
    rep = validate_run(
        attempts=[make_attempt(payload={"metrics": {"mean": round(mean_v, 8),
                                                   "std_sample": round(sd1, 8),
                                                   "n": int(len(vals))}})],
        question_text=q, data_entries=entries, model_id="m1",
    )
    std_checks = [c for c in rep.checks if "标准差" in c.name]
    check("std_sample 有对应的标准差检查项", bool(std_checks),
          f"实际 {[c.name for c in rep.checks]}")
    check("std_sample 通过（不再报“没算出来”）",
          any(c.status == "passed" for c in std_checks),
          f"实际 {[(c.name, c.status) for c in std_checks]}")
    check("检查证据里写明口径 ddof=1",
          any("ddof=1" in (c.actual + c.evidence) for c in std_checks),
          f"实际 {[(c.actual, c.evidence) for c in std_checks]}")
    check("不因 std_sample 产生“变量不存在”的误判",
          not any(c.status == "failed" and "变量" in c.name for c in rep.checks),
          f"实际 {[(c.name, c.status) for c in rep.checks if c.status == 'failed']}")

    rep2 = validate_run(
        attempts=[make_attempt(payload={"metrics": {"mean": round(mean_v, 8), "std_pop": round(sd0, 8)}})],
        question_text="请使用 stock_ret 计算均值与样本标准差，输出 RESULT_JSON。",
        data_entries=entries, model_id="m1",
    )
    std2 = [c for c in rep2.checks if "标准差" in c.name]
    check("题目要样本、实际报总体 → 不判 passed",
          bool(std2) and all(c.status != "passed" for c in std2),
          f"实际 {[(c.name, c.status) for c in std2]}")
    check("口径不符记为 partial 并说明", any(c.status == "partial" for c in std2),
          f"实际 {[(c.name, c.status) for c in std2]}")

    rep3 = validate_run(
        attempts=[make_attempt(payload={"metrics": {"std_pop": round(sd0, 8)}})],
        question_text="请使用 stock_ret 计算总体标准差，输出 RESULT_JSON。",
        data_entries=entries, model_id="m1",
    )
    calc3 = [c for c in rep3.checks if c.category == "calculation"]
    check("总体口径按 ddof=0 独立重算，不产生假的不一致",
          bool(calc3) and all(c.status != "failed" for c in calc3),
          f"实际 {[(c.name, c.status, c.expected) for c in calc3]}")

    rep4 = validate_run(
        attempts=[make_attempt(payload={"metrics": {"mean": round(mean_v, 8), "std_sample": round(sd1, 8)}})],
        question_text="请使用 stock_ret 和 eps_growth_rate 计算均值与标准差",
        data_entries=entries, model_id="m1",
    )
    check("真正缺失的变量 eps_growth_rate 仍被判 failed",
          any(c.status == "failed" and "eps_growth_rate" in (c.name + c.actual + c.expected)
              for c in rep4.checks),
          f"实际 {[(c.name, c.status) for c in rep4.checks if c.status == 'failed']}")

    bundle = metrics.extract_metrics(
        "RESULT_JSON: " + json.dumps({"metrics": {"std_sample": sd1, "std": sd1}}, ensure_ascii=False)
    )
    mv = bundle.get("std")
    check("显式口径键名优先于未标注键名", mv is not None and mv.ddof == 1,
          f"实际 {None if mv is None else (mv.raw_key, mv.ddof)}")
    rows = [r for r in __import__("app.services.result_view", fromlist=["x"])._metric_rows(bundle)
            if r["key"] == "std"]
    check("前端指标行保留标准差与口径",
          bool(rows) and rows[0]["ddof"] == 1 and "ddof=1" in rows[0]["label"],
          f"实际 {rows}")


# --------------------------------------------------------------------------
# 验收修复 P1-2 补：多数值列时按题目点名的“统计对象”定位重算列
# --------------------------------------------------------------------------
def test_descriptive_target_column(tmp: Path) -> None:
    print("\n== 验收修复 P1-2 补：题目点名统计对象时能定位重算列 ==")
    csv = write_capm_csv(tmp / "focus.csv")
    entries = [entry(csv)]
    frame = pd.read_csv(csv)
    cols = [c for c in frame.columns]
    check("夹具含多个数值列（用于验证歧义场景）", len(cols) >= 3, f"实际 {cols}")
    vals = frame["stock_ret"].to_numpy()
    mean_v = float(np.mean(vals))
    sd1 = float(np.std(vals, ddof=1))

    q = ("附件是月度收益率数据（列：date、stock_ret、mkt_ret、rf）。请对 stock_ret 计算描述性统计："
         "均值、标准差（样本）、最大值、最小值、样本数，并打印一行 `RESULT_JSON: {...}`。")
    desc_code = (
        "import pandas as pd\n"
        "df = pd.read_csv('capm.csv')\n"
        "print(df['stock_ret'].describe())\n"
        "print('mean', df['stock_ret'].mean(), 'std', df['stock_ret'].std(ddof=1))\n"
    )
    reqs = requirements.analyze(q)
    check("题目点名统计对象 stock_ret", reqs.focus_variable == "stock_ret",
          f"实际 {reqs.focus_variable!r}")
    check("括号里写“（样本）”也算点名样本口径", reqs.std_ddof == 1, f"实际 {reqs.std_ddof}")

    rep = validate_run(
        attempts=[make_attempt(payload={"metrics": {"mean": round(mean_v, 8),
                                                   "std_sample": round(sd1, 8),
                                                   "max": round(float(vals.max()), 8),
                                                   "min": round(float(vals.min()), 8),
                                                   "n": int(len(vals))}},
                              code=desc_code)],
        question_text=q, data_entries=entries, model_id="m1",
    )
    calc = [c for c in rep.checks if c.category == "calculation"]
    check("不再出现“列不唯一”的无法验证项",
          not any(c.status == "unverifiable" and "列不唯一" in (c.message or "") for c in rep.checks),
          f"实际 {[(c.name, c.status, c.message) for c in rep.checks if c.status == 'unverifiable']}")
    check("独立重算落到 stock_ret 上且通过",
          any(c.status == "passed" and "stock_ret" in c.name for c in calc),
          f"实际 {[(c.name, c.status) for c in calc]}")
    check("正确任务不因校验被判 partial", rep.validation_status == "passed",
          f"实际 {rep.validation_status}：{[(c.name, c.status) for c in rep.checks if c.status != 'passed']}")

    bad = validate_run(
        attempts=[make_attempt(payload={"metrics": {"mean": round(mean_v + 0.05, 8),
                                                   "std_sample": round(sd1, 8)}})],
        question_text=q, data_entries=entries, model_id="m1",
    )
    check("同一任务把均值算错仍被拦截",
          any(c.status == "failed" for c in bad.checks if c.category == "calculation"),
          f"实际 {[(c.name, c.status) for c in bad.checks if c.category == 'calculation']}")

    off = validate_run(
        attempts=[make_attempt(payload={"metrics": {"mean": round(mean_v, 8), "std_sample": round(sd1, 8)}})],
        question_text="请对 mkt_ret 计算均值与样本标准差（数据列：stock_ret、mkt_ret）",
        data_entries=entries, model_id="m1",
    )
    check("题目点名 mkt_ret、实际报 stock_ret 的数 → 不允许通过",
          all(c.status != "passed" for c in off.checks if c.category == "calculation" and "mkt_ret" in c.name),
          f"实际 {[(c.name, c.status) for c in off.checks if c.category == 'calculation']}")

    nofocus = requirements.analyze("请做描述性统计（均值、标准差），数据见附件")
    check("题目没点名统计对象时不猜", nofocus.focus_variable == "",
          f"实际 {nofocus.focus_variable!r}")
    nf_rep = validate_run(
        attempts=[make_attempt(payload={"metrics": {"mean": round(mean_v, 8)}})],
        question_text="请做描述性统计（均值、标准差），数据见附件",
        data_entries=entries, model_id="m1",
    )
    check("没点名且列不唯一 → 仍标无法验证（不猜）",
          any(c.status == "unverifiable" for c in nf_rep.checks if c.category == "calculation"),
          f"实际 {[(c.name, c.status) for c in nf_rep.checks if c.category == 'calculation']}")

    ghost = requirements.analyze("请对 not_a_col 计算描述性统计")
    check("点名了不存在的列也不硬套", ghost.focus_variable == "not_a_col",
          f"实际 {ghost.focus_variable!r}")
    ghost_rep = validate_run(
        attempts=[make_attempt(payload={"metrics": {"mean": round(mean_v, 8)}})],
        question_text="请对 not_a_col 计算描述性统计",
        data_entries=entries, model_id="m1",
    )
    check("点名的列不在数据里 → 该列本身被判缺失",
          any(c.status == "failed" and "not_a_col" in (c.name + c.actual + c.expected)
              for c in ghost_rep.checks),
          f"实际 {[(c.name, c.status) for c in ghost_rep.checks if c.status == 'failed']}")


# --------------------------------------------------------------------------
# 真实联调补：r_stock/r_mkt 列名别名 + t 一致性的“上报精度”容差
# --------------------------------------------------------------------------
def test_r_style_columns_and_t_rounding(tmp: Path) -> None:
    print("\n== 真实数据列名 r_stock/r_mkt 与 t 舍入容差 ==")
    csv = write_capm_csv(tmp / "capm_rstyle.csv")
    frame = pd.read_csv(csv).rename(columns={"stock_ret": "r_stock", "mkt_ret": "r_mkt"})
    csv2 = tmp / "capm_rstyle2.csv"
    frame.to_csv(csv2, index=False)
    entries = [entry(csv2)]
    code = (CAPM_CODE.replace("capm.csv", "capm_rstyle2.csv")
            .replace('"stock_ret"', '"r_stock"').replace('"mkt_ret"', '"r_mkt"'))

    payload = real_payload(entries)
    report = validate_run(
        attempts=[make_attempt(payload=payload, code=code, exec_files=("capm_rstyle2.csv",))],
        question_text="请用 CAPM 回归 r_stock 对 r_mkt 的 alpha 与 beta",
        data_entries=entries, model_id="m_r1",
    )
    failed = [(c.name, c.status) for c in report.checks if c.status == "failed"]
    check("r_stock/r_mkt 能被识别为收益/市场变量（无 failed）",
          not any("变量" in n or "独立重算" in n for n, _ in failed), f"实际 {failed}")
    check("r_stock 任务整体通过", report.validation_status == "passed",
          f"{report.validation_status} / {report.summary}")

    # 上报 4 位小数造成 ~4% 偏差（真实 alpha≈0.001247、se=0.0009）
    rounded = dict(payload)
    rounded["metrics"] = dict(payload["metrics"], alpha=0.0012, se_alpha=0.0009, t_alpha=1.3865)
    rep2 = validate_run(
        attempts=[make_attempt(payload=rounded, code=code, exec_files=("capm_rstyle2.csv",))],
        question_text="请用 CAPM 回归 r_stock 对 r_mkt 的 alpha 与 beta",
        data_entries=entries, model_id="m_r2",
    )
    tchk = find_check(rep2, "一致性：t(alpha)", category="calculation")
    check("t(alpha) 的 4 位小数舍入误差不再误判 failed",
          tchk is not None and tchk.status == "passed",
          None if tchk is None else f"{tchk.status} / {tchk.actual}")

    gross = dict(payload)
    gross["metrics"] = dict(payload["metrics"], alpha=0.0012, se_alpha=0.0009, t_alpha=9.9)
    rep3 = validate_run(
        attempts=[make_attempt(payload=gross, code=code, exec_files=("capm_rstyle2.csv",))],
        question_text="请用 CAPM 回归 r_stock 对 r_mkt 的 alpha 与 beta",
        data_entries=entries, model_id="m_r3",
    )
    tchk3 = find_check(rep3, "一致性：t(alpha)", category="calculation")
    check("真实不一致（t=9.9）仍被判 failed",
          tchk3 is not None and tchk3.status == "failed",
          None if tchk3 is None else tchk3.status)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    print("A12 独立结果校验 · 单元测试")
    print(f"项目根目录：{ROOT}")
    with tempfile.TemporaryDirectory(prefix="a12_unit_") as tmpdir:
        tmp = Path(tmpdir)
        test_rules()
        test_requirements()
        test_result_json_marker_not_variable()
        test_metric_keys()
        test_std_alias_and_ddof(tmp)
        test_descriptive_target_column(tmp)
        test_scenario_all_correct(tmp)
        test_scenario_missing_metric(tmp)
        test_scenario_variable(tmp)
        test_scenario_inconsistent(tmp)
        test_scenario_mismatch(tmp)
        test_scenario_invalid_values(tmp)
        test_scenario_unfinished(tmp)
        test_scenario_question_doc(tmp)
        test_scenario_not_enough_info(tmp)
        test_scenario_multi_model(tmp)
        test_scenario_blocked(tmp)
        test_scenario_no_forced_metrics(tmp)
        test_r_style_columns_and_t_rounding(tmp)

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
    sys.exit(main())
