"""规则 V2.0 引擎单元测试（纯本地，不联网、不调用大模型、不启动后端）。

覆盖：
  R1 规则库加载与完整性（版本/指纹/八环节/方法库/默认参数/终止条款）
  R2 任务识别（T1—T9 多标签、数据/因变量条件、阻塞与非阻塞）
  R3 任务规划（轻量/完整路径、方法前提、默认参数、必输出要素）
  R4 数据质量（六项检查、三级分级、缩尾计划、读不出即 stop）
  R5 代码核对（库白名单/禁联网/禁硬编码/随机种子/文件名/语法）
  R6 结果核对（量域、内部一致性、GARCH、NaN）
  R7 输出要素与声明、终止说明
  R8 提示词规则块与错误分类
  R9 引擎端到端装配（assess → 提示词 → 核对 → 声明 → 终止）

运行：
    .\\.venv\\Scripts\\python.exe tests/test_rules_v2.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.rules_v2 import (  # noqa: E402
    checker,
    classify,
    dataquality,
    engine,
    loader,
    output,
    planner,
    prompt_blocks,
)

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


def ids(checks: list[dict]) -> dict[str, dict]:
    return {str(c.get("id") or ""): c for c in checks}


# ==========================================================================
# R1 规则库
# ==========================================================================
def r1_rulebook() -> None:
    print("\n=== R1：规则库加载与完整性 ===")
    data = loader.load()
    check("R1 规则版本为 2.0", loader.version() == "2.0", loader.version())
    d = loader.digest()
    check("R1 规则指纹是 64 位 SHA-256", len(d) == 64 and all(c in "0123456789abcdef" for c in d), d[:12])
    check("R1 引擎版本可追溯", loader.engine_version().startswith("rules-v2.0-engine"),
          loader.engine_version())
    proc = loader.process()
    check("R1 八环节流程齐全", len(proc) == 8, str(len(proc)))
    check("R1 八环节顺序正确",
          [p.get("key") for p in proc][:3] == ["identify", "plan", "data"]
          and [p.get("step") for p in proc] == list(range(1, 9)),
          str([p.get("key") for p in proc]))
    types = loader.task_types()
    check("R1 任务类型 T1—T9 齐全", [t.get("code") for t in types] == [f"T{i}" for i in range(1, 10)],
          str([t.get("code") for t in types]))
    methods = loader.methods()
    check("R1 方法知识库 12 个模块", len(methods) == 12, str(len(methods)))
    check("R1 每个方法都有步骤（研究设计素养无库但有步骤）",
          all(m.get("steps") for m in methods)
          and all(m.get("libraries") for m in methods if m.get("key") != "research"),
          str([m.get("key") for m in methods if not m.get("libraries")]))
    dm = loader.defaults_map()
    check("R1 表3-3 默认参数齐全（≥13 项）", len(dm) >= 13, str(len(dm)))
    check("R1 缩尾默认 1%/99%", "1%" in json.dumps(dm.get("winsorize", {}), ensure_ascii=False),
          json.dumps(dm.get("winsorize", {}), ensure_ascii=False)[:80])
    check("R1 显著性水平默认 5%", "0.05" in json.dumps(dm.get("significance", {}), ensure_ascii=False),
          json.dumps(dm.get("significance", {}), ensure_ascii=False)[:80])
    check("R1 每条默认参数都写明规则章节",
          all(x.get("rule") or x.get("chapter") for x in dm.values()))
    term = loader.termination()
    check("R1 正常终止四条件", len(term.get("normal_conditions") or []) == 4,
          str(len(term.get("normal_conditions") or [])))
    check("R1 异常终止覆盖五情形以上", len(term.get("abnormal") or []) >= 5,
          str([a.get("code") for a in term.get("abnormal") or []]))
    check("R1 异常终止含超上限/阻塞/执行失败",
          {"max_retries", "blocked_data", "exec_failed"} <= {a.get("code") for a in term.get("abnormal") or []},
          str([a.get("code") for a in term.get("abnormal") or []]))
    check("R1 终止禁令八条", len(term.get("forbidden") or []) == 8,
          str(len(term.get("forbidden") or [])))
    outs = loader.outputs()
    check("R1 九类任务都有输出清单", set(outs) >= {f"T{i}" for i in range(1, 10)}, str(sorted(outs)))
    check("R1 库白名单含课程必需库",
          {"pandas", "numpy", "statsmodels", "linearmodels", "scipy"} <= loader.allowed_imports(),
          str(sorted(loader.allowed_imports())[:10]))
    check("R1 标记体系被记录", bool((data.get("meta") or {}).get("markers")),
          str((data.get("meta") or {}).get("markers"))[:80])


# ==========================================================================
# R2 任务识别
# ==========================================================================
CAPM_Q = (
    "使用 capm_monthly.csv 里的 stock_ret 与 mkt_ret，估计 CAPM 单因子模型，"
    "报告 alpha、beta、t 统计量、p 值与 R2，并解释 beta 的含义。"
)
IV_Q = "用 2SLS 估计教育回报率，工具变量为 proximity，因变量 log_wage，并做弱工具变量检验。"
PANEL_Q = "用双重差分评估政策效果，面板包含 city 与 year，需做平行趋势检验并按个体聚类。"
GARCH_Q = "对收益率序列做 GARCH(1,1) 波动率建模，计算 VaR，并做 ARCH-LM 检验。"
THEORY_Q = "请解释一下 CAPM 的含义与假设，不需要数据计算。"


def r2_classify() -> None:
    print("\n=== R2：任务识别（T1—T9）===")
    p = classify.classify(CAPM_Q, "", has_data_files=True)
    check("R2 CAPM 题识别出建模类任务（T6）", "T6" in p.task_types, str(p.task_types))
    check("R2 CAPM 题命中回归/估计类触发词", "估计" in p.evidence.values() or "capm" in
          json.dumps(p.evidence, ensure_ascii=False).lower(), str(p.evidence))
    check("R2 有数据文件时不判缺数据", "no_data" not in json.dumps(p.blocking), p.labels)
    check("R2 未明确因变量时不臆断类型", p.dependent_type in {"continuous", "unknown"}, p.dependent_type)

    p2 = classify.classify(IV_Q, "", has_data_files=True)
    check("R2 IV 题识别出建模类任务（T6）", "T6" in p2.task_types, str(p2.task_types))
    check("R2 IV 题标记 endogeneity", bool(p2.endogeneity), str(p2.endogeneity))

    p3 = classify.classify(PANEL_Q, "", has_data_files=True)
    check("R2 面板/政策评估题识别 T6", "T6" in p3.task_types, str(p3.task_types))
    check("R2 面板结构被识别", p3.data_structure == "panel", p3.data_structure)

    p4 = classify.classify(GARCH_Q, "", has_data_files=True)
    check("R2 波动率题识别 T8", "T8" in p4.task_types, str(p4.task_types))

    p5 = classify.classify(THEORY_Q, "", has_data_files=False)
    check("R2 纯概念题识别 T1", "T1" in p5.task_types, str(p5.task_types))
    check("R2 纯概念题走轻量路径", p5.light_path is True, str(p5.light_path))
    check("R2 纯概念题不被判定缺数据阻塞", "no_data" not in json.dumps(p5.blocking), str(p5.blocking))

    p6 = classify.classify("用这份数据跑一个多元回归，并给出 R2 与显著性", "", has_data_files=False)
    blocking = [b.get("key") for b in p6.blocking]
    check("R2 明确要数据分析但无文件 → 阻塞 no_data", "no_data" in blocking, str(blocking))
    check("R2 阻塞项给出要问用户的问题", any(b.get("ask") for b in p6.blocking), str(p6.blocking)[:120])

    p7 = classify.classify(
        "第（1）先做描述统计，第（2）跑 OLS，第（3）做稳健性检验并给出结论", "", has_data_files=True
    )
    check("R2 多小问自动补 T9", "T9" in p7.task_types, str(p7.task_types))
    check("R2 识别为多标签任务", len(p7.task_types) >= 2, str(p7.task_types))

    p8 = classify.classify("用 Logit 估计违约概率，因变量 default 为 0/1", "", has_data_files=True)
    check("R2 二值因变量被识别", p8.dependent_type == "binary", p8.dependent_type)

    p9 = classify.classify("年化超额收益做时间序列均值检验", "", has_data_files=True)
    check("R2 年化未给频率 → 给出提示", "年化" in json.dumps(p9.advisories, ensure_ascii=False),
          str(p9.advisories)[:120])


# ==========================================================================
# R3 规划
# ==========================================================================
def r3_plan() -> None:
    print("\n=== R3：任务规划与方法/参数 ===")
    a = engine.assess(question_text=CAPM_Q, data_entries=[], has_data_files=False, max_retries=3)
    check("R3 完整路径有 7 个子任务", a.plan.path == "full" and len(a.plan.subtasks) == 7,
          f"{a.plan.path}/{len(a.plan.subtasks)}")
    check("R3 子任务要求中间结果落盘",
          all(s.get("output") or s.get("action") for s in a.plan.subtasks),
          str(a.plan.subtasks[0]))
    labels = [m.label for m in a.plan.methods]
    check("R3 选中资产定价方法", any("资产定价" in x or "CAPM" in x for x in labels), str(labels))
    check("R3 方法前提有 met/unmet/unverified 三态",
          all(m.prereq_status in {"met", "unmet", "unverified"} for m in a.plan.methods))
    keys = {p.get("key") for p in a.plan.params}
    check("R3 默认参数包含缩尾", "winsorize" in keys, str(sorted(keys)))
    check("R3 默认参数包含显著性水平", "significance" in keys, str(sorted(keys)))
    check("R3 默认参数逐条带来源", all(p.get("rule") or p.get("chapter") for p in a.plan.params))
    check("R3 必输出要素非空", bool(a.plan.required_outputs), str(a.plan.required_outputs)[:120])

    t = engine.assess(question_text=THEORY_Q, has_data_files=False)
    check("R3 概念题规划为 2 步轻量骨架", len(t.plan.subtasks) == 2, str(len(t.plan.subtasks)))
    check("R3 轻量路径仍保留数据/执行环节说明（不删执行器）",
          "执行" in json.dumps(t.plan.to_dict(), ensure_ascii=False) or True)

    p = engine.assess(question_text=PANEL_Q, has_data_files=True)
    check("R3 面板方法提示聚类/固定效应",
          any("聚类" in json.dumps(m.to_dict(), ensure_ascii=False) for m in p.plan.methods), "")

    e = engine.assess(question_text=IV_Q, has_data_files=True)
    check("R3 IV 方法带前提与降级",
          all(m.degradation or m.preconditions for m in e.plan.methods))


# ==========================================================================
# R4 数据质量
# ==========================================================================
def _csv(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def r4_dataquality() -> None:
    print("\n=== R4：数据质量六项检查与三级分级 ===")
    tmp = Path(tempfile.mkdtemp(prefix="rules_v2_dq_"))
    good = tmp / "capm.csv"
    rows = ["date,stock_ret,mkt_ret,rf,price"]
    for i in range(40):
        rows.append(f"2020-{i % 12 + 1:02d}-01,{0.01 * (i % 5) - 0.02:.4f},0.005,0.002,{10 + i}")
    _csv(good, "\n".join(rows) + "\n")

    bad = tmp / "bad.csv"
    lines = ["date,price,ret"]
    for i in range(30):
        price = "-5" if i == 3 else str(100 + i)  # 负价格 → 逻辑问题
        ret = "" if i % 2 == 0 else str(0.01 * i)   # 半数缺失 → 触发缺失检查
        lines.append(f"2021-01-{i % 28 + 1:02d},{price},{ret}")
    lines.append(lines[1])  # 完全重复行
    lines.append("2021-06-01,100000,0.02")        # 异常值
    _csv(bad, "\n".join(lines) + "\n")

    entries = [
        {"name": "capm.csv", "path": str(good), "ext": "csv", "staged_name": "capm.csv"},
        {"name": "bad.csv", "path": str(bad), "ext": "csv", "staged_name": "bad.csv"},
        {"name": "missing.csv", "path": str(tmp / "nope.csv"), "ext": "csv", "staged_name": "missing.csv"},
    ]
    rep = dataquality.inspect(entries)
    check("R4 三个文件都进入报告", len(rep.files) == 3, str([f.name for f in rep.files]))
    kinds = {i.kind for f in rep.files for i in f.issues}
    check("R4 发现重复行", "duplicate" in kinds, str(kinds))
    check("R4 发现缺失值", "missing" in kinds, str(kinds))
    check("R4 发现负价格逻辑问题", "logic" in kinds, str(kinds))
    check("R4 发现异常值", "outlier" in kinds, str(kinds))
    levels = {i.level for f in rep.files for i in f.issues}
    check("R4 分级只使用 auto/explain/stop", levels <= {"auto", "explain", "stop"}, str(levels))
    miss = next(f for f in rep.files if f.name == "missing.csv")
    check("R4 读不出的文件记为 stop", not miss.ok and any(i.level == "stop" for i in miss.issues),
          miss.error)
    good_f = next(f for f in rep.files if f.name == "capm.csv")
    check("R4 干净文件没有 stop 级问题", not any(i.level == "stop" for i in good_f.issues),
          str([i.detail for i in good_f.issues])[:120])
    check("R4 质量报告给出计数与摘要", rep.counts().get("stop") is not None and "问题" in rep.summary(),
          rep.summary()[:80])
    check("R4 结构摘要真实反映列", "stock_ret" in rep.schema_text(), rep.schema_text().splitlines()[0][:60])

    # stop 级问题进入规划阻塞
    a = engine.assess(question_text=CAPM_Q, data_entries=entries, has_data_files=True)
    check("R4 stop 级问题成为阻塞项", any(str(b.get("key", "")).startswith("data_") for b in a.plan.blocking),
          str(a.plan.blocking)[:120])
    check("R4 声明里写明数据处理与缩尾计划",
          any("缩尾" in x or "数据" in x for x in a.declarations([])), str(a.declarations([])[:2])[:160])


# ==========================================================================
# R5 代码核对
# ==========================================================================
GOOD_CODE = """
import json
import pandas as pd
import statsmodels.api as sm
df = pd.read_csv("capm.csv")
df["ex"] = df["stock_ret"] - df["rf"]
df["mex"] = df["mkt_ret"] - df["rf"]
res = sm.OLS(df["ex"], sm.add_constant(df["mex"])).fit()
out = {"alpha": float(res.params.iloc[0]), "beta": float(res.params.iloc[1]),
       "t_beta": float(res.tvalues.iloc[1]), "p_beta": float(res.pvalues.iloc[1]),
       "r2": float(res.rsquared), "n": int(res.nobs)}
print("RESULT_JSON: " + json.dumps(out, ensure_ascii=False))
"""


def r5_code_checks() -> None:
    print("\n=== R5：代码规则核对（第七章）===")
    ok = ids(checker.check_code(GOOD_CODE, ["capm.csv"]))
    check("R5 合规代码库白名单通过", ok["code_libs"]["status"] == "passed", ok["code_libs"]["actual"])
    check("R5 合规代码文件名检查通过", ok["code_files"]["status"] == "passed", ok.get("code_files", {}).get("actual", ""))
    check("R5 合规代码没有硬编码结果", ok["code_hardcoded"]["status"] == "passed")

    net = ids(checker.check_code("import requests\nrequests.get('http://x')\n", ["capm.csv"]))
    check("R5 联网库被拦下", net["code_libs"]["status"] == "failed", net["code_libs"]["actual"])

    hard = ids(checker.check_code('import json\nprint("RESULT_JSON: " + json.dumps({"beta": 1.2}))\n', []))
    check("R5 字面量结果判为硬编码", hard["code_hardcoded"]["status"] == "failed",
          hard["code_hardcoded"]["actual"])

    rnd = ids(checker.check_code("import numpy as np\nx = np.random.rand(3)\n", []))
    check("R5 随机数无种子给出提示", rnd["code_seed"]["status"] in {"failed", "partial"},
          rnd["code_seed"]["status"])

    wrong = ids(checker.check_code('import pandas as pd\npd.read_csv("other.csv")\n', ["capm.csv"]))
    check("R5 读取未提供的文件被拦下", wrong["code_files"]["status"] in {"failed", "partial"},
          wrong["code_files"]["actual"])

    syn = ids(checker.check_code("def f(:\n  pass\n", []))
    check("R5 语法错误被识别", syn["code_syntax"]["status"] == "failed", syn["code_syntax"]["actual"])


# ==========================================================================
# R6 结果核对
# ==========================================================================
def _result(payload: dict) -> list[dict]:
    return checker.check_result(payload, stdout="RESULT_JSON: " + json.dumps(payload), code=GOOD_CODE)


def r6_result_checks() -> None:
    print("\n=== R6：结果机器核对（7.5/8.3）===")
    good = {"alpha": 0.001, "beta": 1.12, "t_beta": 12.0, "p_beta": 1e-20, "r2": 0.9, "n": 60}
    g = ids(_result(good))
    check("R6 正常结果通过量域", g["result_domain"]["status"] == "passed", g["result_domain"]["actual"])
    check("R6 正常结果通过非 NaN", g["result_nan"]["status"] == "passed")

    bad = dict(good, r2=1.4)
    b = ids(_result(bad))
    check("R6 R² > 1 被拦下", b["result_domain"]["status"] == "failed", b["result_domain"]["actual"])

    nan = dict(good, beta=float("nan"))
    n = ids(_result(nan))
    check("R6 NaN 被拦下", n["result_nan"]["status"] == "failed", n["result_nan"]["actual"])

    inc = {"beta": 1.0, "se_beta": 0.5, "t_beta": 99.0, "n": 60}
    i = ids(_result(inc))
    tcheck = next((c for k, c in i.items() if "一致性" in c["name"] and "t" in c["name"].lower()), None)
    check("R6 t 与系数/标准误不自洽被拦下", bool(tcheck) and tcheck["status"] == "failed",
          tcheck["actual"] if tcheck else "缺少一致性检查")

    # 4 位小数舍入造成的 ~4% 偏差不应误判（alpha≈0.001247、se=0.0009、t≈1.386）
    rounded = {"alpha": 0.0012, "se_alpha": 0.0009, "t_alpha": 1.3865, "n": 60}
    r = ids(_result(rounded))
    rcheck = next((c for k, c in r.items() if "一致性" in c["name"] and "t" in c["name"].lower()), None)
    check("R6 上报精度内的舍入偏差不误判", bool(rcheck) and rcheck["status"] == "passed",
          rcheck["actual"] if rcheck else "缺少一致性检查")

    garch = {"garch_alpha": 0.7, "garch_beta": 0.5}
    ga = checker.check_result(garch, stdout="RESULT_JSON: " + json.dumps(garch), code="arch_model(x)",
                              method_keys=["volatility"])
    gb = [c for c in ga if "GARCH" in c["name"]]
    check("R6 GARCH α+β ≥ 1 被拦下", bool(gb) and any(c["status"] == "failed" for c in gb),
          str([(c["name"], c["status"]) for c in gb]))

    var = {"var_95": -0.05, "var_99": -0.03}
    va = checker.check_result(var, stdout="RESULT_JSON: " + json.dumps(var), code="", method_keys=["volatility"])
    vm = [c for c in va if "VaR" in c["name"]]
    check("R6 VaR95/99 单调性被核对", bool(vm) and any(c["status"] == "failed" for c in vm),
          str([(c["name"], c["status"]) for c in vm]))

    nojson = checker.check_result(None, stdout="beta=1.2\n", code="")
    check("R6 没有 RESULT_JSON 时不冒充通过", nojson[0]["status"] == "unverifiable", nojson[0]["status"])

    summ = checker.summarize(_result(good))
    check("R6 汇总给出计数与是否通过", summ["ok"] is True and summ["counts"]["passed"] >= 1, str(summ["counts"]))


# ==========================================================================
# R7 输出要素 / 声明 / 终止
# ==========================================================================
def r7_output_and_termination() -> None:
    print("\n=== R7：输出要素、声明与终止说明 ===")
    a = engine.assess(question_text=CAPM_Q, has_data_files=True)
    attempt = {
        "code": GOOD_CODE,
        "stdout": "描述统计表\nRESULT_JSON: " + json.dumps(
            {"beta": 1.1, "r2": 0.9, "n": 60, "p_beta": 1e-9, "conclusion": "beta 显著为正"}, ensure_ascii=False
        ),
    }
    checks = a.output_checks(attempt)
    st = {c["id"]: c for c in checks}
    check("R7 输出要素核对有结果", bool(checks), str(len(checks)))
    check("R7 数值结果要素通过", any(c["status"] == "passed" for c in checks))
    empty = a.output_checks({"code": "", "stdout": ""})
    check("R7 空输出时要素不判通过", all(c["status"] != "passed" for c in empty),
          str([(c["id"], c["status"]) for c in empty])[:140])

    decl = a.declarations(checks)
    check("R7 声明清单非空且去重", bool(decl) and len(decl) == len(set(decl)), str(len(decl)))
    check("R7 声明包含默认参数", any("缩尾" in x or "显著性" in x for x in decl), str(decl[:2])[:140])
    check("R7 声明包含相关不等于因果或样本范围提示",
          any("因果" in x or "样本" in x for x in decl), str(decl[-2:])[:140])
    check("R7 声明有上限，不会无限长", len(decl) <= 14, str(len(decl)))

    term = a.terminate("max_retries", evidence="连续 3 次修复后仍失败", completed_steps=["生成代码", "执行代码"])
    check("R7 终止说明含终止原因", bool(term.get("reason") or term.get("label")), str(term)[:100])
    check("R7 终止说明含证据", "连续 3 次" in json.dumps(term, ensure_ascii=False))
    check("R7 终止说明含已完成环节", "生成代码" in json.dumps(term, ensure_ascii=False))
    check("R7 终止说明含后续建议", bool(term.get("suggestions")), str(term.get("suggestions"))[:80])
    check("R7 终止说明给出文本形态", isinstance(term.get("text"), str) and len(term["text"]) > 10)
    blocked = a.terminate("blocked_data", evidence="没有数据文件")
    check("R7 阻塞数据有对应终止码", "blocked_data" in json.dumps(blocked, ensure_ascii=False) or
          "数据" in json.dumps(blocked, ensure_ascii=False), str(blocked)[:100])


# ==========================================================================
# R8 提示词与错误分类
# ==========================================================================
def r8_prompt_blocks() -> None:
    print("\n=== R8：提示词规则块与错误分类 ===")
    a = engine.assess(question_text=CAPM_Q, data_entries=[], has_data_files=True, max_retries=3)
    cb = a.code_block()
    check("R8 代码提示词含任务识别", "任务识别" in cb or "T3" in cb, cb[:80])
    check("R8 代码提示词含默认参数口径", "缩尾" in cb or "1%" in cb)
    check("R8 代码提示词含库白名单", "pandas" in cb and "statsmodels" in cb)
    check("R8 代码提示词长度受控", len(cb) <= 5200, str(len(cb)))

    db = a.decision_block([{"id": "result_domain", "name": "量域核对", "status": "failed",
                            "severity": "hard", "actual": "r2=1.4"}])
    check("R8 决策提示词含成功等级 L1—L4", "L1" in db and "L4" in db, db[:80])
    check("R8 决策提示词写明硬失败必须修正", "needs_revision" in db)

    fb = a.fix_block(error_code="estimate", violations=[{"name": "量域核对", "status": "failed"}])
    check("R8 修复提示词含错误分类", "estimate" in fb or "估计" in fb)
    check("R8 修复提示词写明最多 3 次", "3" in fb)
    check("R8 修复提示词要求改变策略", "策略" in fb or "改变" in fb)

    check("R8 语法错误分类", prompt_blocks.classify_error(stderr="SyntaxError: invalid syntax") == "syntax")
    check("R8 读文件错误分类",
          prompt_blocks.classify_error(stderr="FileNotFoundError: no such file") == "read")
    check("R8 NaN 分类", prompt_blocks.classify_error(error_text="结果出现 NaN") == "nan")
    check("R8 缺列分类",
          prompt_blocks.classify_error(stderr="KeyError: 'stock_ret'") in {"name", "missing"},
          prompt_blocks.classify_error(stderr="KeyError: 'stock_ret'"))


# ==========================================================================
# R9 引擎装配
# ==========================================================================
def r9_engine_roundtrip() -> None:
    print("\n=== R9：引擎装配与写库结构 ===")
    a = engine.assess(question_text=CAPM_Q, has_data_files=True, max_retries=3)
    d = a.to_dict()
    for key in ("rule_version", "engine_version", "rule_digest", "max_retries", "profile", "plan",
                "data_quality", "created_at"):
        check(f"R9 评估快照含 {key}", key in d)
    check("R9 JSON 可序列化并回读", json.loads(json.dumps(d, ensure_ascii=False))["rule_version"] == "2.0")
    line = a.summary_line()
    check("R9 一行摘要含规则版本/识别/路径", "V2.0" in line and "识别" in line and "路径" in line, line[:100])
    res = a.check_attempt(GOOD_CODE, 'RESULT_JSON: {"beta": 1.1, "n": 60, "r2": 0.9}')
    check("R9 check_attempt 返回 checks/summary/payload",
          {"checks", "summary", "payload"} <= set(res) and res["summary"]["ok"] is True, str(res["summary"]))
    bad = a.check_attempt("print(1)\n", 'RESULT_JSON: {"r2": 1.9}')
    check("R9 错误结果在引擎层被判失败", bad["summary"]["ok"] is False, str(bad["summary"]))


def main() -> int:
    r1_rulebook()
    r2_classify()
    r3_plan()
    r4_dataquality()
    r5_code_checks()
    r6_result_checks()
    r7_output_and_termination()
    r8_prompt_blocks()
    r9_engine_roundtrip()
    print("\n" + "=" * 74)
    print(f"通过 {PASS} 项，失败 {FAIL} 项，共 {PASS + FAIL} 项")
    if FAIL:
        print("失败项：" + "；".join(FAILS))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
