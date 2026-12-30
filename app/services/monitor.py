"""轻量化运行监控与动态适配（Agent 核心能力优化 · 能力四）。

只做三件事，不引入新的监控平台、不自动换模型：
    1) 采集：模型调用耗时/成功率/失败原因/token、任务复杂度、上下文长度、
       执行器状态、队列情况；
    2) 判断：用确定性阈值给出可解释的策略（info / warn / error）；
    3) 留痕：每次判断都写进 `experiments.runtime_json`，A14 记录/导出可追溯。

安全边界：
    - 不因为“省钱”降低 A12 校验强度；复杂任务只会**加强**校验；
    - 不自动切换到用户未选择的模型，只提示“当前模型不稳定，可自行更换”；
    - 不触碰执行器模式，Docker 不可用时只提示基础设施问题。
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import func, select

from app.config import settings
from app.models import Experiment, ModelCall, ModelRun
from app.services import executor

LEVEL_INFO = "info"
LEVEL_WARN = "warn"
LEVEL_ERROR = "error"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def collect(db, exp: Experiment, *, stage: str = "", attempts: list | None = None) -> dict:
    """采集一次运行状态快照（只读，不写库）。"""
    rows = db.scalars(
        select(ModelCall).where(ModelCall.experiment_id == exp.experiment_id).order_by(ModelCall.id)
    ).all()
    by_model: dict[str, dict] = {}
    total_tokens = 0
    total_latency = 0
    for call in rows:
        item = by_model.setdefault(
            call.model_id,
            {"model_id": call.model_id, "calls": 0, "ok": 0, "errors": 0, "tokens": 0,
             "latency_ms": 0, "max_latency_ms": 0, "last_status": "", "last_error": ""},
        )
        item["calls"] += 1
        if call.status == "ok":
            item["ok"] += 1
        else:
            item["errors"] += 1
        usage = call.usage_json or {}
        tokens = int(usage.get("total_tokens") or 0)
        item["tokens"] += tokens
        total_tokens += tokens
        latency = int(call.latency_ms or 0)
        item["latency_ms"] += latency
        item["max_latency_ms"] = max(item["max_latency_ms"], latency)
        total_latency += latency
        item["last_status"] = call.status
        item["last_error"] = call.error_message or ""

    for item in by_model.values():
        item["avg_latency_ms"] = int(item["latency_ms"] / item["calls"]) if item["calls"] else 0
        item["success_rate"] = round(item["ok"] / item["calls"], 3) if item["calls"] else None

    plans = (exp.rule_plan_json or {}).get("plan") or {}
    methods = [str(m.get("key") or "") for m in (plans.get("methods") or [])]
    context = exp.context_json or {}
    queue = {
        "queued": int(db.scalar(select(func.count(Experiment.id)).where(Experiment.status == "queued")) or 0),
        "running": int(db.scalar(select(func.count(Experiment.id)).where(Experiment.status == "running")) or 0),
        "awaiting_input": int(
            db.scalar(select(func.count(Experiment.id)).where(Experiment.status == "awaiting_input")) or 0
        ),
    }

    run_attempts = attempts
    if run_attempts is None:
        run_attempts = []
        for run in db.scalars(select(ModelRun).where(ModelRun.experiment_id == exp.experiment_id)):
            run_attempts.extend(run.attempts_json or [])
    infra_count = sum(1 for a in run_attempts if str(a.get("status")) in {"infra_error", "disabled"})
    exec_ms = sum(int(a.get("exec_duration_ms") or 0) for a in run_attempts)

    return {
        "version": "monitor-v1",
        "stage": stage,
        "generated_at": _now(),
        "models": list(by_model.values()),
        "totals": {
            "calls": len(rows),
            "errors": sum(1 for c in rows if c.status != "ok"),
            "tokens": total_tokens,
            "avg_latency_ms": int(total_latency / len(rows)) if rows else 0,
        },
        "context": {
            "enabled": bool(context.get("enabled")),
            "total_chars": int(context.get("total_chars") or len(exp.question_text or "")),
            "chunk_count": int(context.get("chunk_count") or 0),
            "threshold": context.get("threshold"),
        },
        "complexity": {
            "task_types": list((exp.rule_plan_json or {}).get("profile", {}).get("task_types") or [])
            if isinstance((exp.rule_plan_json or {}).get("profile"), dict)
            else [],
            "methods": methods,
            "data_files": len(exp.files or []),
            "methods_count": len(methods),
        },
        "executor": {
            "enabled": bool(settings.executor_enabled),
            "mode": executor.resolve_mode(),
            "infra_attempts": infra_count,
            "exec_ms": exec_ms,
        },
        "queue": queue,
    }


def evaluate(metrics: dict) -> list[dict]:
    """按阈值给出策略；每条都带原因，便于前端展示与追责。"""
    strategies: list[dict] = []
    slow_ms = int(getattr(settings, "monitor_slow_ms", 20000))
    token_warn = int(getattr(settings, "monitor_token_warn", 12000))
    queue_limit = max(2, int(settings.worker_threads) * 2)

    for item in metrics.get("models") or []:
        if item["calls"] >= 2 and (item["success_rate"] or 0) < 0.5:
            strategies.append(
                {
                    "code": "model_unstable",
                    "level": LEVEL_WARN,
                    "message": f"模型 {item['model_id']} 最近 {item['calls']} 次调用失败 {item['errors']} 次"
                               f"（成功率 {item['success_rate']}），当前不稳定；可改用其他模型重试",
                    "action": "提示用户更换模型（不自动切换，尊重用户选择）",
                }
            )
        if item["avg_latency_ms"] >= slow_ms:
            strategies.append(
                {
                    "code": "model_slow",
                    "level": LEVEL_INFO,
                    "message": f"模型 {item['model_id']} 平均响应 {item['avg_latency_ms']} ms，超过阈值 {slow_ms} ms",
                    "action": "提示响应较慢；不改变模型与安全设置",
                }
            )

    totals = metrics.get("totals") or {}
    if int(totals.get("tokens") or 0) >= token_warn:
        strategies.append(
            {
                "code": "token_high",
                "level": LEVEL_WARN,
                "message": f"本次已使用约 {totals.get('tokens')} tokens，超过提示阈值 {token_warn}",
                "action": "优先使用长上下文检索片段、减少无谓重试；不降低计算与校验标准",
            }
        )

    context = metrics.get("context") or {}
    if context.get("enabled"):
        strategies.append(
            {
                "code": "long_context",
                "level": LEVEL_INFO,
                "message": f"题目原文 {context.get('total_chars')} 字符，已分块 {context.get('chunk_count')} 块并按阶段检索",
                "action": "仅向模型发送相关片段，保留原文来源可回查",
            }
        )

    executor_info = metrics.get("executor") or {}
    if executor_info.get("infra_attempts"):
        strategies.append(
            {
                "code": "executor_unavailable",
                "level": LEVEL_ERROR,
                "message": f"检测到 {executor_info['infra_attempts']} 次执行环境故障（模式 {executor_info.get('mode')}）",
                "action": "提示基础设施问题，不通过改代码掩盖；不自动降级到 local",
            }
        )
    if not executor_info.get("enabled"):
        strategies.append(
            {
                "code": "executor_disabled",
                "level": LEVEL_ERROR,
                "message": "Python 执行器被关闭，无法进行真实计算",
                "action": "提示管理员开启执行器；模型不得代替真实计算",
            }
        )

    complexity = metrics.get("complexity") or {}
    if int(complexity.get("methods_count") or 0) >= 3:
        strategies.append(
            {
                "code": "complex_strict",
                "level": LEVEL_INFO,
                "message": f"识别到 {complexity.get('methods_count')} 个方法，属于复杂任务",
                "action": "保留完整数据质量检查与 A12 独立校验（只加强，不简化）",
            }
        )

    queue = metrics.get("queue") or {}
    if int(queue.get("queued") or 0) > queue_limit:
        strategies.append(
            {
                "code": "queue_busy",
                "level": LEVEL_INFO,
                "message": f"当前排队 {queue.get('queued')} 个任务（并发上限 {settings.worker_threads}）",
                "action": "提示排队情况；不跳过执行、不降低校验",
            }
        )

    if not strategies:
        strategies.append(
            {"code": "normal", "level": LEVEL_INFO, "message": "运行状态正常，无需调整", "action": "无"}
        )
    return strategies


def record(db, exp: Experiment, *, stage: str = "", attempts: list | None = None) -> dict:
    """采集 + 判断 + 落库（只写 runtime_json，不改任务状态）。"""
    metrics = collect(db, exp, stage=stage, attempts=attempts)
    metrics["strategies"] = evaluate(metrics)
    exp.runtime_json = metrics
    db.commit()
    return metrics


def summary_line(runtime: dict | None) -> str:
    if not runtime:
        return "暂无运行监控"
    totals = runtime.get("totals") or {}
    models = runtime.get("models") or []
    slowest = max(models, key=lambda m: m.get("avg_latency_ms") or 0) if models else None
    parts = [f"模型调用 {totals.get('calls', 0)} 次", f"tokens {totals.get('tokens', 0)}"]
    if slowest and slowest.get("avg_latency_ms"):
        parts.append(f"最慢 {slowest['model_id']} {slowest['avg_latency_ms']}ms")
    strategies = runtime.get("strategies") or []
    if strategies:
        parts.append("策略：" + "；".join(str(s.get("message") or "") for s in strategies[:2]))
    return "｜".join(parts)
