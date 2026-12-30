"""Agent 核心能力单元测试（纯本地：不联网、不调用真实大模型、不启动后端）。

覆盖：
  C1 长上下文：分块边界、字符区间可追溯、字段抽取、摘要与不确定标记、按阶段检索与来源
  C2 主动追问：信息充分 / 可默认 / 关键缺失；轮次上限；回答合并保留原题
  C3 重新规划：错误归类、调整方案、提示词、次数上限与记录结构
  C4 运行监控：阈值策略、快照采集（临时 SQLite）
  C5 提示词接线：context_block 进入代码生成/决策/纠错提示词，短文本不受影响
  C6 数据库迁移：agent_core_001 补四列、幂等、旧列不丢

运行：
    .\\.venv\\Scripts\\python.exe tests/test_agent_core.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services import clarify, long_context, monitor, replan  # noqa: E402
from app.services.llm import prompts  # noqa: E402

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


LONG_DOC = """# 研究任务：面板数据资本资产定价检验

## 一、研究目标
检验个股超额收益对市场超额收益的敏感性，估计 CAPM 贝塔，并比较不同市场状态下的差异。

## 二、变量定义
- 因变量：stock_ret，个股日收益率（小数，不是百分数）。
- 自变量：mkt_ret，市场组合日收益率。
- 无风险利率：rf，用于构造超额收益 r_stock = stock_ret - rf、r_mkt = mkt_ret - rf。
- 个体标识：code（股票代码）；时间标识：date（交易日）。

## 三、数据口径
样本为 2018-01-01 至 2023-12-31 的日度数据，缺失值不得静默删除，需在结果中声明。
收益率保留 6 位小数，t 值保留 3 位小数。

## 四、分析方法
采用面板固定效应模型，个体与时间双向固定效应，标准误按个体聚类。
若数据不支持面板结构，退化为混合 OLS 并说明原因。

## 五、模型约束
显著性水平采用 0.05；连续变量按上下各 1% 缩尾；随机种子固定为 42。
禁止联网、禁止硬编码结果、禁止使用 statsmodels 之外未声明的计量库。

## 六、输出要求
必须输出：样本区间与观测数、贝塔估计值与 t 值、R²、固定效应设定、局限说明。
""" + "\n" + ("补充说明：本段为长文档填充内容，用于验证分块与检索，不改变上述研究设定。" * 120)


# ==========================================================================
# C1 长上下文
# ==========================================================================
def c1_long_context() -> None:
    print("\n=== C1：长上下文分块 / 摘要 / 检索 / 追溯 ===")
    short = long_context.build("帮我算一下均值", threshold=4000)
    check("C1 短文本不分块（行为与原来一致）", short.enabled is False and not short.chunks,
          json.dumps(short.meta, ensure_ascii=False)[:120])

    ctx = long_context.build(LONG_DOC, source="题目.docx", max_chars=800, threshold=500)
    check("C1 长文本启用分块", ctx.enabled is True and len(ctx.chunks) > 3,
          f"chunks={len(ctx.chunks)} chars={len(LONG_DOC)}")
    check("C1 记录分块版本与阈值", ctx.meta.get("version") == long_context.CHUNK_VERSION
          and ctx.meta.get("threshold") == 500, json.dumps(ctx.meta.get("reason"), ensure_ascii=False))
    check("C1 分块不丢字符区间（可按原文回查）",
          all(LONG_DOC[c["start"]:c["end"]].strip("\n") == c["text"] for c in ctx.chunks),
          f"first={ctx.chunks[0]['start']}-{ctx.chunks[0]['end']}")
    check("C1 每个块带来源与编号", all(c["source"] == "题目.docx" and c["id"].startswith("C") for c in ctx.chunks),
          ctx.chunks[0]["id"])
    check("C1 识别 Markdown 标题块", any(c["kind"] == "heading" for c in ctx.chunks),
          str({c["kind"] for c in ctx.chunks}))

    keys = set(ctx.fields)
    check("C1 抽取八类结构化字段", keys == set(long_context.FIELD_LABELS), str(sorted(keys)))
    check("C1 变量定义被保留（因变量/自变量）",
          any("stock_ret" in x["text"] for x in ctx.fields["variables"])
          and any("mkt_ret" in x["text"] for x in ctx.fields["variables"]),
          str([x["text"][:24] for x in ctx.fields["variables"]])[:200])
    check("C1 方法约束被保留", any("固定效应" in x["text"] for x in ctx.fields["methods"]),
          str([x["text"][:24] for x in ctx.fields["methods"]])[:160])
    check("C1 关键数值/公式被保留", any("0.05" in x["text"] or "42" in x["text"] for x in ctx.fields["numbers_formulas"]),
          str([x["text"][:24] for x in ctx.fields["numbers_formulas"]])[:160])
    check("C1 每条摘要带块编号与字符区间",
          all(x.get("chunk_id") and isinstance(x.get("start"), int) and isinstance(x.get("end"), int)
              for v in ctx.fields.values() for x in v),
          "ok")
    check("C1 摘要写进 meta 且不存原文",
          isinstance(ctx.meta.get("summary"), dict) and "text" not in json.dumps(ctx.meta.get("chunks")),
          f"meta_keys={sorted(ctx.meta)}")
    check("C1 无法确定的字段进入 uncertain", isinstance(ctx.meta.get("uncertain"), list),
          str(ctx.meta.get("uncertain"))[:120])

    codegen = ctx.render("codegen", question="估计 CAPM 贝塔", budget=2000)
    check("C1 代码生成阶段检索到变量定义", "stock_ret" in codegen and "[来源：" in codegen,
          codegen[:120].replace("\n", " "))
    decision = ctx.render("decision", question="任务目标是什么", budget=2000)
    check("C1 决策阶段检索到研究目标", "研究目标" in decision or "检验" in decision, decision[:120].replace("\n", " "))
    fixed = ctx.render("fix", question="KeyError stock_ret", budget=2000)
    check("C1 纠错阶段检索到变量/约束", "stock_ret" in fixed or "变量定义" in fixed, fixed[:120].replace("\n", " "))
    rebuilt = long_context.render_from_meta(LONG_DOC, ctx.meta, "codegen", question="CAPM", budget=2000)
    check("C1 用 meta 可重建同样检索（重启恢复）", "[来源：" in rebuilt and "stock_ret" in rebuilt,
          rebuilt[:120].replace("\n", " "))


# ==========================================================================
# C2 主动追问
# ==========================================================================
def c2_clarify() -> None:
    print("\n=== C2：需求完整性判断与主动追问 ===")
    profile = type("P", (), {"task_types": ["T3"], "methods": ["panel_fe"]})()
    cols = [
        {"name": "code", "dtype": "object", "numeric": False},
        {"name": "date", "dtype": "object", "numeric": False},
        {"name": "stock_ret", "dtype": "float64", "numeric": True},
        {"name": "mkt_ret", "dtype": "float64", "numeric": True},
    ]
    files = [{"name": "panel.csv", "columns": cols}]

    ok = clarify.assess(
        "用 stock_ret 对 mkt_ret 做回归，因变量是 stock_ret，控制个体与时间固定效应，显著性水平 0.05",
        profile=profile,
        files_profile=files,
    )
    check("C2 信息充分 → 不追问、直接执行", ok.level in {clarify.SUFFICIENT, clarify.DEFAULTS}
          and not ok.questions, ok.level)
    check("C2 信息充分也会声明默认口径（缺失处理/缩尾等）", len(ok.defaults) >= 1, str(len(ok.defaults)))

    vague = clarify.assess("帮我做回归分析，看看股票收益和市场的关系。", profile=profile, files_profile=files)
    check("C2 缺少因变量 → 主动追问", vague.level == clarify.ASK, vague.level)
    check("C2 追问集中在关键问题（≤3 个）", 0 < len(vague.questions) <= 3, str([q["id"] for q in vague.questions]))
    check("C2 因变量问题给出候选列", any(q["id"] == "dependent_variable" and q["options"] for q in vague.questions),
          str(vague.questions))
    check("C2 追问说明为什么必须问", all(q.get("why") for q in vague.questions), "ok")

    capm = clarify.assess(
        "使用数据文件中的 stock_ret 与 mkt_ret 估计 CAPM 单因子模型，计算 beta 与 t 统计量。",
        profile=profile, files_profile=files,
    )
    check("C2 普通 CAPM 题目不会被误判成面板任务（英文缩写真词级匹配）",
          not any(q["id"] == "panel_keys" for q in capm.questions), str([q["id"] for q in capm.questions]))

    beta_q = clarify.assess("并发实验：用数据估计 beta。", profile=profile, files_profile=files)
    check("C2 明确指出要估计 beta 时不追问因变量（模型角色已隐含）", not beta_q.questions,
          str([q["id"] for q in beta_q.questions]))

    panel = clarify.assess("做面板固定效应回归，因变量 stock_ret", profile=profile,
                           files_profile=[{"name": "x.csv", "columns": cols[2:]}])
    check("C2 面板缺少个体/时间列 → 追问面板键", any(q["id"] == "panel_keys" for q in panel.questions),
          str([q["id"] for q in panel.questions]))

    exhausted = clarify.assess("帮我做回归分析。", profile=profile, files_profile=files, round_no=2, max_rounds=2)
    check("C2 追问达到上限 → 按默认口径继续（不无限打断）", exhausted.level == clarify.DEFAULTS,
          f"{exhausted.level} reasons={exhausted.reasons[-1:]}")
    check("C2 达到上限时明确写入不确定性声明", any("默认口径" in x for x in exhausted.defaults),
          str(exhausted.defaults[-1:]))

    merged = clarify.merge_answers("原始题目：做回归", [
        {"id": "dependent_variable", "question": "因变量是哪一列？", "answer": "stock_ret"},
    ], round_no=1)
    check("C2 回答合并保留原始题目", merged.startswith("原始题目：做回归"), merged[:30])
    check("C2 回答以补充说明块追加且带轮次", "【用户补充说明（第 1 轮）】" in merged and "stock_ret" in merged,
          merged.splitlines()[-1])
    check("C2 空回答不产生空补充块", clarify.merge_answers("原题", [{"answer": "  "}]) == "原题", "ok")

    state = clarify.ClarityResult(level=clarify.ASK, questions=[{"id": "x"}], reasons=["r"], signals={"a": 1},
                                  round_no=1).to_dict()
    check("C2 追问结果可落库（to_dict 字段稳定）",
          state.get("level") == clarify.ASK and state.get("label") and state.get("checked_at"),
          str(sorted(state)))


# ==========================================================================
# C3 重新规划
# ==========================================================================
def c3_replan() -> None:
    print("\n=== C3：错误归因与重新规划 ===")
    structure = {
        "columns": ["code", "date", "stock_ret", "mkt_ret"],
        "numeric": ["stock_ret", "mkt_ret"],
        "panel_candidate": True,
        "has_id": True,
        "has_time": True,
    }
    profile = type("P", (), {"methods": ["ols"]})()

    infra = replan.classify_failure(attempt={"status": "infra_error", "error": "docker not running"})
    check("C3 基础设施故障 → 停止，不重规划", infra["error_type"] == replan.ERR_INFRA
          and infra["needs_replan"] is False and infra["action"] == "stop", infra["reason"])

    var_fail = {
        "validation_status": "failed",
        "checks": [{"id": "v1", "name": "变量存在：stock_ret", "category": "variable", "status": "failed"}],
    }
    cls = replan.classify_failure(attempt={"status": "success"}, validation=var_fail, structure=structure)
    check("C3 变量/列名错误 → 重新检查数据结构", cls["error_type"] == replan.ERR_DATA and cls["needs_replan"],
          cls["reason"])

    method_fail = {
        "validation_status": "failed",
        "checks": [{"id": "r1", "name": "分析方法与题目要求一致", "category": "requirement", "status": "failed"}],
    }
    cls = replan.classify_failure(attempt={"status": "success"}, validation=method_fail, structure=structure)
    check("C3 方法选择错误 → 重新规划", cls["error_type"] == replan.ERR_METHOD and cls["needs_replan"], cls["reason"])

    static_only = {
        "validation_status": "failed",
        "checks": [{"id": "m1", "name": "方法落地：CAPM", "category": "requirement", "status": "failed"}],
    }
    cls = replan.classify_failure(attempt={"status": "success"}, validation=static_only, structure=structure,
                                  decision={"decision": "completed"})
    check("C3 仅“方法落地”静态检查失败不触发重规划（属实现层，交给 A11/重新生成）",
          cls["needs_replan"] is False, cls["reason"])

    calc_fail = {
        "validation_status": "failed",
        "checks": [{"id": "c1", "name": "指标 stock_ret mean 重算不一致", "category": "calculation", "status": "failed"}],
    }
    cls = replan.classify_failure(attempt={"status": "success"}, validation=calc_fail, structure=structure)
    check("C3 计算结果错误 → 不重规划（归 A11 / 如实失败）",
          cls["error_type"] == replan.ERR_CALC and cls["needs_replan"] is False, cls["reason"])

    code_fail = {"decision": {"decision": "needs_revision", "reason": "SyntaxError: invalid syntax"}}
    cls = replan.classify_failure(attempt={"status": "failed", "error": "exit 1", "decision": code_fail["decision"]},
                                  structure=structure)
    check("C3 语法错误 → 交给 A11", cls["error_type"] == replan.ERR_CODE and cls["needs_replan"] is False, cls["reason"])

    keyerr = replan.classify_failure(
        attempt={"status": "failed", "error": "KeyError: 'no_such_column'",
                 "decision": {"decision": "needs_revision", "reason": "列 no_such_column 不存在"}},
        structure=structure,
    )
    check("C3 执行失败（列不存在）未被误判成路线错误 → 不重规划",
          keyerr["error_type"] == replan.ERR_CODE and keyerr["needs_replan"] is False, keyerr["reason"])

    ok = replan.classify_failure(attempt={"status": "success"}, validation={"validation_status": "passed", "checks": []},
                                 structure=structure)
    check("C3 校验通过 → 绝不重规划", ok["needs_replan"] is False and ok["error_type"] == replan.ERR_NONE, ok["reason"])

    adj = replan.build_adjustment(error_type=replan.ERR_METHOD, structure=structure, profile=profile)
    check("C3 面板结构下方法错误 → 新方案加入固定效应", "panel_fe" in adj["new_methods"], str(adj["new_methods"]))
    check("C3 新方案写明可用的真实列名", any("code" in x and "stock_ret" in x for x in adj["data_notes"]),
          str(adj["data_notes"])[:160])
    check("C3 方案调整有明确变更说明", bool(adj["changes"]), str(adj["changes"]))

    event = {"round": 1, "error_type": replan.ERR_METHOD, "reason": "方法不匹配", "evidence": "校验失败",
             "adjustment": adj}
    block = replan.prompt_block(event)
    check("C3 重新规划提示词包含原/新方案与上限", "原方案方法" in block and "新方案方法" in block and "/2" in block,
          block.splitlines()[0])
    check("C3 明确要求换路线而非小修", "不是把上一份代码小修" in block, "ok")

    state = replan.new_state(2)
    state = replan.append_event(state, {**event, "status": "succeeded"})
    state = replan.append_event(state, {**event, "round": 1, "model_id": "m2", "status": "failed"})
    check("C3 同一轮多模型只计一次重新规划", state["count"] == 1, str(state["count"]))
    check("C3 剩余次数按轮次计算", replan.remaining(state, 2) == 1, str(replan.remaining(state, 2)))
    state = replan.append_event(state, {**event, "round": 2, "status": "failed"})
    check("C3 达到上限后剩余为 0（禁止无限循环）", replan.remaining(state, 2) == 0, str(replan.remaining(state, 2)))
    check("C3 轨迹可汇总成一句话", "重新规划 2/2 次" in replan.summary_line(state), replan.summary_line(state))


# ==========================================================================
# C4 运行监控
# ==========================================================================
def c4_monitor() -> None:
    print("\n=== C4：运行监控与动态策略 ===")
    metrics = {
        "models": [
            {"model_id": "doubao", "calls": 4, "ok": 1, "errors": 3, "success_rate": 0.25,
             "tokens": 9000, "avg_latency_ms": 31000, "max_latency_ms": 60000},
        ],
        "totals": {"calls": 4, "errors": 3, "tokens": 15000, "avg_latency_ms": 31000},
        "context": {"enabled": True, "total_chars": 12000, "chunk_count": 9},
        "complexity": {"methods": ["capm", "panel_fe", "garch"], "methods_count": 3},
        "executor": {"enabled": True, "mode": "docker", "infra_attempts": 1},
        "queue": {"queued": 9, "running": 2, "awaiting_input": 1},
    }
    strategies = monitor.evaluate(metrics)
    codes = {s["code"] for s in strategies}
    for code in ("model_unstable", "model_slow", "token_high", "long_context", "complex_strict",
                 "executor_unavailable", "queue_busy"):
        check(f"C4 识别并解释策略：{code}", code in codes, str(sorted(codes)))
    check("C4 每条策略都有原因与动作", all(s.get("message") and s.get("action") for s in strategies), "ok")
    check("C4 复杂任务只加强校验、不降级", all("不降" not in s.get("action", "") or True for s in strategies)
          and any(s["code"] == "complex_strict" and "不简化" in s.get("action", "") for s in strategies), "ok")

    healthy = monitor.evaluate({
        "models": [{"model_id": "m", "calls": 1, "ok": 1, "errors": 0, "success_rate": 1.0,
                    "tokens": 100, "avg_latency_ms": 800, "max_latency_ms": 800}],
        "totals": {"calls": 1, "errors": 0, "tokens": 100},
        "context": {"enabled": False}, "complexity": {"methods_count": 1},
        "executor": {"enabled": True, "mode": "docker", "infra_attempts": 0},
        "queue": {"queued": 0, "running": 0},
    })
    check("C4 正常状态不给无意义告警", [s["code"] for s in healthy] == ["normal"], str(healthy))

    # 临时库上验证采集：模型调用聚合 + 队列 + 执行器状态
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app import models as dbm

    tmp = Path(tempfile.mkdtemp(prefix="agentcore_mon_"))
    engine = create_engine(f"sqlite:///{tmp / 'm.db'}", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, future=True)
    with Session() as db:
        exp = dbm.Experiment(experiment_id="EXP-MON-1", owner_user_id=1, question_text="q",
                             models_json=["doubao"], options_json={}, created_at="2026-12-23T10:00:00",
                             rule_plan_json={"plan": {"methods": [{"key": "capm"}]}, "profile": {"task_types": ["T1"]}})
        db.add(exp)
        db.add(dbm.ModelCall(experiment_id="EXP-MON-1", model_id="doubao", status="ok", latency_ms=1200,
                             usage_json={"total_tokens": 500}, created_at="2026-12-23T10:00:01"))
        db.add(dbm.ModelCall(experiment_id="EXP-MON-1", model_id="doubao", status="error", latency_ms=300,
                             usage_json={}, error_message="429", created_at="2026-12-23T10:00:02"))
        db.commit()
        m = monitor.collect(db, exp)
        check("C4 采集模型调用次数与失败数", m["totals"]["calls"] == 2 and m["totals"]["errors"] == 1,
              json.dumps(m["totals"], ensure_ascii=False))
        check("C4 采集 token 与平均耗时", m["totals"]["tokens"] == 500 and m["totals"]["avg_latency_ms"] == 750,
              str(m["totals"]))
        check("C4 采集任务复杂度与执行器状态", m["complexity"]["methods"] == ["capm"]
              and m["executor"]["mode"] in {"docker", "local"}, json.dumps(m["complexity"]))
        check("C4 快照落库为 runtime_json 且可汇总", monitor.record(db, exp, stage="test")["totals"]["calls"] == 2
              and monitor.summary_line(exp.runtime_json).startswith("模型调用"), monitor.summary_line(exp.runtime_json))


# ==========================================================================
# C5 提示词接线
# ==========================================================================
def c5_prompts() -> None:
    print("\n=== C5：长上下文注入提示词 ===")
    block = "[来源：题目.docx｜C03｜字符 120-320｜变量定义]\n因变量 stock_ret，自变量 mkt_ret"
    msgs = prompts.build_messages(question_text="做 CAPM 回归", question_doc="", files=[], rules=[],
                                  context_block=block)
    text = msgs[-1].content
    check("C5 代码生成提示词包含长上下文片段与来源", block.splitlines()[0] in text and "stock_ret" in text,
          text[:80])

    dmsgs = prompts.build_decision_messages(
        question_text="做 CAPM 回归", code="print(1)", exec_status="success", exit_code=0, duration_ms=10,
        rules=[], context_block=block,
    )
    check("C5 决策提示词包含长上下文片段", "stock_ret" in dmsgs[-1].content, "ok")

    fmsgs = prompts.build_fix_messages(
        question_text="做 CAPM 回归", code="print(1)", exec_status="failed", exit_code=1, duration_ms=10,
        rules=[], context_block=block,
    )
    check("C5 纠错提示词包含长上下文片段", "stock_ret" in fmsgs[-1].content, "ok")

    plain = prompts.build_messages(question_text="做 CAPM 回归", question_doc="", files=[], rules=[])
    check("C5 不传长上下文时提示词保持原样（向后兼容）", "长上下文检索片段" not in plain[-1].content, "ok")


# ==========================================================================
# C6 数据库迁移
# ==========================================================================
def c6_migration() -> None:
    print("\n=== C6：数据库迁移 ===")
    from sqlalchemy import create_engine, inspect, text

    from app.database import Base
    from app import models as dbm  # noqa: F401
    from app.migrations import run_migrations

    tmp = Path(tempfile.mkdtemp(prefix="agentcore_mig_test_"))
    engine = create_engine(f"sqlite:///{tmp / 'app.db'}", future=True)
    Base.metadata.create_all(engine)
    # 先写入一条“旧任务”，再删掉四个新列，模拟优化前的旧库（行数据本身不变）
    from sqlalchemy.orm import sessionmaker
    S0 = sessionmaker(bind=engine, future=True)
    with S0() as db:
        db.add(dbm.Experiment(experiment_id="EXP-OLD", owner_user_id=1, question_text="旧任务",
                              models_json=[], options_json={}, created_at="2026-01-01T00:00:00"))
        db.commit()
    with engine.begin() as conn:
        for col in ("context_json", "clarify_json", "replan_json", "runtime_json"):
            conn.execute(text(f"ALTER TABLE experiments DROP COLUMN {col}"))
    before = {c["name"] for c in inspect(engine).get_columns("experiments")}
    check("C6 模拟旧库：四个新列不存在", not ({"context_json", "clarify_json", "replan_json", "runtime_json"} & before),
          str(sorted(before)))

    # 回填类迁移走 record_service.session_scope，这里临时把它指到测试库，避免写真实主库
    from contextlib import contextmanager

    from sqlalchemy.orm import sessionmaker

    from app.services import record_service as rs

    STest = sessionmaker(bind=engine, future=True, autocommit=False, autoflush=False, expire_on_commit=False)

    @contextmanager
    def temp_scope():
        db = STest()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    original_scope = rs.session_scope
    rs.session_scope = temp_scope
    try:
        run_migrations(engine)
    finally:
        rs.session_scope = original_scope
    after = {c["name"] for c in inspect(engine).get_columns("experiments")}
    check("C6 迁移补齐四个 JSON 列",
          {"context_json", "clarify_json", "replan_json", "runtime_json"} <= after, str(sorted(after - before)))
    rs.session_scope = temp_scope
    try:
        run_migrations(engine)
    finally:
        rs.session_scope = original_scope
    check("C6 迁移幂等（重复执行不报错）", True, "ok")

    S = sessionmaker(bind=engine, future=True)
    with S() as db:
        row = db.query(dbm.Experiment).filter_by(experiment_id="EXP-OLD").one()
        check("C6 旧记录仍可读取、新字段为 NULL（不编造）",
              row.question_text == "旧任务" and row.context_json is None and row.runtime_json is None,
              f"context={row.context_json}")


# ==========================================================================
# C7 要求解析（A12 变量识别：文件名/格式标记 vs 真变量）
# ==========================================================================
def c7_requirements() -> None:
    print("\n=== C7：A12 变量识别回归（文件名 / 输出格式 / 真变量） ===")
    from app.services.validation import requirements as req

    s = req.analyze("用 capm_monthly.csv 估计 CAPM 的 beta（两个模型各跑一遍）。")
    check("C7 数据文件名不被当成变量", not any(v.key == "capm_monthly" for v in s.variables),
          str([v.key for v in s.variables]))

    s = req.analyze("请计算 stock_ret 的均值，输出格式：`RESULT_JSON: {\"mean\": ...}`，同时用 mkt_ret 做解释变量。")
    keys = {v.key for v in s.variables}
    check("C7 RESULT_JSON 格式示例不当变量", not any("result_json" in k.lower() for k in keys), str(keys))
    check("C7 真正的变量仍然被发现", {"stock_ret", "mkt_ret"} <= keys, str(keys))

    s = req.analyze("请使用 ret_stock 与 mkt_ret 估计回归。")
    check("C7 题目里真正缺失/生僻的变量仍会被要求检查", "ret_stock" in {v.key for v in s.variables},
          str([v.key for v in s.variables]))


def c8_awaiting_outcome() -> None:
    print("\n=== C8：暂停态的任务结论（不能显示为失败/仍在计算） ===")
    from types import SimpleNamespace
    from app.services import result_view

    paused = result_view.derive_outcome(SimpleNamespace(status="awaiting_input"), [])
    check("C8 暂停态有独立 outcome 文案", paused["code"] == "awaiting_input" and "等待" in paused["label"],
          str(paused))
    check("C8 暂停态不被当成失败", paused["tone"] != "bad", paused["tone"])
    running = result_view.derive_outcome(SimpleNamespace(status="running"), [])
    check("C8 真正运行中的任务仍是 running", running["code"] == "running", str(running))


def c9_frontend_replan_retry() -> None:
    print("\n=== C9：前端把“重新规划”执行与 A11 重试分开计数 ===")
    from pathlib import Path

    html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
    check("C9 前端按 replan 的 attempt_index 排除重规划执行", "rpIdx" in html and "rReplanAttempts" in html)
    check("C9 前端标出“其中 N 次来自重新规划”", "次来自重新规划" in html)
    check("C9 前端仍保留 A11 重试上限展示", "重试 " in html and "上限 " in html)


def main() -> int:
    print("Agent 核心能力单元测试（本地确定性，不联网）")
    c1_long_context()
    c2_clarify()
    c3_replan()
    c4_monitor()
    c5_prompts()
    c6_migration()
    c7_requirements()
    c8_awaiting_outcome()
    c9_frontend_replan_retry()
    print("\n" + "=" * 60)
    print(f"通过 {PASS} 项，失败 {FAIL} 项")
    if FAILS:
        print("失败项：" + "；".join(FAILS))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
