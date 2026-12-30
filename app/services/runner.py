"""后台任务执行器。

完整链路（A6—A14）：
接收任务 → 真实读取数据 → 加载规则 → 真实调用在线大模型生成 Python 代码
→ 真实执行代码（A9 执行器）→ 把真实执行日志发回**生成这段代码的同一个模型**判断任务是否完成（A10）
→ 判 needs_revision 且属可修代码问题时把真实错误反馈给模型改代码并重跑（A11，硬上限 3 次）
→ 独立结果校验（A12，确定性规则 + 原始数据重算，不依赖模型自评）
→ 输出最终答案（A13）与完整运行记录（A14）。

任务终态按真实结果分档（见 `_final_status`）：全部模型成功且独立校验通过 → succeeded；
部分模型失败或校验未全通过 → partial；无模型成功 → failed；执行环境故障 → error。
绝不编造 answer / metrics。
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import select, update

from app.config import settings
from app.database import SessionLocal, session_scope
from app.models import Experiment, ModelRun, Rule
from app.services import (
    clarify,
    codegen_service,
    data_profile,
    decision,
    executor,
    file_service,
    long_context,
    model_service,
    monitor,
    question_context,
    record_service,
    replan,
    repair_service,
    result_view,
    task_contract,
)
from app.services import experiment_service as exp_svc
from app.services import rules_v2
from app.services.validation import contract as validation_contract
from app.services.validation import metrics as validation_metrics
from app.services.validation import validator as validation
from app.services.llm import registry
from app.utils.time import now_iso

logger = logging.getLogger(__name__)

# 自动纠错状态的展示文案（与 repair_service 的状态码一一对应）
CORRECTION_LABELS = {
    repair_service.CORRECTION_NOT_NEEDED: "无需修正",
    repair_service.CORRECTION_REPAIRED: "修正后任务完成",
    repair_service.CORRECTION_PARTIAL: "修正后仍未完成",
    repair_service.CORRECTION_CANNOT: "无法通过改代码解决",
    repair_service.CORRECTION_MAX_RETRIES: "达到最大重试次数",
    repair_service.CORRECTION_REPAIR_FAILED: "修正调用失败",
    repair_service.CORRECTION_INFRA: "执行环境故障，未进入纠错",
    repair_service.CORRECTION_DECISION_FAILED: "完成度判断失败，未进入纠错",
    repair_service.CORRECTION_DISABLED: "自动纠错已关闭",
    repair_service.CORRECTION_ABORTED: "已中止",
    repair_service.CORRECTION_REGRESSION_ROLLBACK: "修复回退：保留上一次成功结果",
}

# A12 校验状态的展示文案
VALIDATION_LABELS = {
    "passed": "通过",
    "partial": "部分通过",
    "failed": "未通过",
    "unverifiable": "无法验证",
}


class Runner:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, settings.worker_threads), thread_name_prefix="exp")
        self._inflight: set[str] = set()
        self._lock = threading.Lock()

    # ---------------- 生命周期 ----------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="experiment-dispatcher", daemon=True)
        self._thread.start()
        logger.info("任务执行器已启动（并发 %s）", settings.worker_threads)

    def stop(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ---------------- 调度 ----------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._dispatch_once()
            except Exception:
                logger.exception("任务调度异常")
            self._stop.wait(max(0.2, settings.worker_poll_seconds))

    def _dispatch_once(self) -> None:
        with session_scope() as db:
            rows = db.scalars(
                select(Experiment)
                .where(Experiment.status == "queued")
                .order_by(Experiment.id)
                .limit(5)
            ).all()
            pending = [r.experiment_id for r in rows]

        for exp_id in pending:
            with self._lock:
                if exp_id in self._inflight:
                    continue
                self._inflight.add(exp_id)
            claimed = self._claim(exp_id)
            if not claimed:
                with self._lock:
                    self._inflight.discard(exp_id)
                continue
            self._pool.submit(self._guarded_run, exp_id)

    def _claim(self, exp_id: str) -> bool:
        """把 queued 原子地改成 running，避免重复执行同一个任务。"""
        with session_scope() as db:
            result = db.execute(
                update(Experiment)
                .where(Experiment.experiment_id == exp_id, Experiment.status == "queued")
                .values(status="running", started_at=now_iso())
            )
            return bool(result.rowcount)

    def _guarded_run(self, exp_id: str) -> None:
        try:
            self.run_experiment(exp_id)
        except Exception as exc:  # 兜底：绝不让任务永远停在 running
            logger.exception("任务 %s 执行异常", exp_id)
            with session_scope() as db:
                exp = db.scalar(select(Experiment).where(Experiment.experiment_id == exp_id))
                if exp and exp.status not in exp_svc.TERMINAL_STATUS:
                    exp_svc.emit_event(db, exp_id, "error", {"message": f"执行异常：{exc}"})
                    exp_svc.finish_experiment(db, exp, "error", error=f"执行异常：{exc}")
            # A14：异常也要留下已产生的记录与失败原因（不能让实验停在“看起来在跑”）
            record_service.finalize_experiment(exp_id)
        finally:
            with self._lock:
                self._inflight.discard(exp_id)

    # ---------------- 主流程 ----------------
    def run_experiment(self, exp_id: str) -> None:
        started = time.time()
        with session_scope() as db:
            exp = db.scalar(select(Experiment).where(Experiment.experiment_id == exp_id))
            if exp is None:
                return
            runs = db.scalars(select(ModelRun).where(ModelRun.experiment_id == exp_id)).all()
            rules = db.scalars(select(Rule)).all()
            files = [
                file_service.get_file(db, rel.file_id, include_deleted=True)
                for rel in exp.files
                if rel.role == "data"
            ]

            exp_svc.emit_event(db, exp_id, "snapshot", exp_svc.build_snapshot(db, exp))

            # A14：实验一开始就留下基本信息（标题、环境快照、提示词模板版本），
            # 并把数据文件的哈希/存储名同步进文件关联（不依赖此刻之前是否写过）。
            record_service.record_experiment_start(exp_id)
            record_service.refresh_file_meta(exp_id)

            # 步骤 1：接收任务
            self._step(db, exp_id, runs, "accept", "done", f"已接收任务，共 {len(files)} 个数据文件")

            # 步骤 2：真实读取数据文件
            missing_files = []
            read_lines = []
            for rel in exp.files:
                if rel.role != "data":
                    continue
                row = file_service.get_file(db, rel.file_id, include_deleted=True)
                if row is None:
                    missing_files.append(rel.file_id)
                    continue
                path = file_service.absolute_path(row)
                try:
                    with path.open("rb") as fh:
                        fh.read(65536)
                except OSError as exc:
                    missing_files.append(f"{row.original_name}（{exc}）")
                    continue
                read_lines.append(
                    f"{row.original_name}：{row.rows if row.rows is not None else '未知'} 行 × "
                    f"{row.cols if row.cols is not None else '未知'} 列"
                )

            if missing_files:
                msg = "以下数据文件在服务器上不存在或不可读：" + "、".join(missing_files)
                self._step(db, exp_id, runs, "read_data", "err", msg)
                for run in runs:
                    self._fail_run(run, msg, stage="read_data")
                exp_svc.emit_event(db, exp_id, "error", {"message": msg})
                exp_svc.finish_experiment(db, exp, "failed", error=msg)
                record_service.finalize_experiment(exp_id)
                logger.warning("任务 %s 因数据文件缺失失败", exp_id)
                return

            self._step(
                db,
                exp_id,
                runs,
                "read_data",
                "done",
                "；".join(read_lines) if read_lines else "本次任务没有数据文件",
            )

            # 步骤 3：真实加载规则 + 规则 V2.0 评估（任务识别 → 规划 → 数据质量 → 方法/参数）
            exp.rules_json = {
                r.key: {"key": r.key, "name": r.name, "version": r.version, "updated": r.updated_at}
                for r in rules
            }
            rule_payload = [
                {"key": r.key, "name": r.name, "version": r.version, "text": r.text} for r in rules
            ]
            profiles = data_profile.profile_experiment_files(db, exp)
            planned_names, decision_files = self._plan_data_files(files, profiles)
            entries = self._validation_entries(files, planned_names)
            ctx = question_context.load_question_context(db, exp)
            max_retries = repair_service.effective_max_retries(
                (exp.options_json or {}).get("max_retries")
            )
            assessment = rules_v2.assess(
                question_text=ctx.text,
                question_doc=ctx.doc,
                data_entries=entries,
                has_data_files=bool(entries),
                max_retries=max_retries,
            )
            # 规则评估快照写库：识别结果、执行计划、数据质量、方法参数（旧记录为 NULL，读取方容忍）
            exp.rule_plan_json = assessment.to_dict()
            db.commit()
            rules_msg = "、".join(f"{r.name} {r.version}" for r in rules) or "规则尚未初始化"
            self._step(
                db, exp_id, runs, "load_rules", "done",
                f"已加载：{rules_msg}｜{assessment.summary_line()}"[:900],
            )
            # A14：记录本次实验实际加载的规则文本与哈希（之后规则改版不影响这条记录）
            record_service.record_rules(exp_id, rule_payload)

            # ---- Agent 能力二：长上下文（只处理题目文本/题目文件，不动数据文件） ----
            # 短题目不做分块（enabled=False），行为与原来完全一致。
            if settings.long_context_enabled:
                source = ctx.file_name or "文本题目"
                raw_doc = (ctx.text or "") + (("\n\n" + ctx.doc) if ctx.doc else "")
                long_ctx = long_context.build(
                    raw_doc,
                    source=source,
                    max_chars=int(settings.long_context_chunk_chars),
                    threshold=int(settings.long_context_threshold),
                )
                exp.context_json = long_ctx.meta_for_record()
                db.commit()
                if long_ctx.enabled:
                    exp_svc.emit_event(
                        db,
                        exp_id,
                        "context",
                        {
                            "enabled": True,
                            "total_chars": long_ctx.meta.get("total_chars"),
                            "chunk_count": long_ctx.meta.get("chunk_count"),
                            "summary_fields": list((long_ctx.meta.get("summary") or {}).keys()),
                            "note": "题目原文已分块并按阶段检索，原文不落库、可按来源回查",
                        },
                    )

            # ---- Agent 能力三：需求完整性判断（充分 → 直接执行；可默认 → 声明默认值；关键缺失 → 暂停追问） ----
            if settings.clarify_enabled:
                clarify_state = dict(exp.clarify_json or {})
                round_no = int(clarify_state.get("rounds") or 0)
                clarity = clarify.assess(
                    ctx.text,
                    doc=ctx.doc,
                    profile=assessment.profile,
                    files_profile=profiles,
                    round_no=round_no,
                    max_rounds=int(settings.clarify_max_rounds),
                )
                new_state = {
                    **clarity.to_dict(),
                    "rounds": round_no,
                    "history": list(clarify_state.get("history") or []),
                    "enabled": True,
                }
                if clarity.level == clarify.ASK:
                    new_state["status"] = "awaiting_input"
                    new_state["asked_at"] = new_state.get("asked_at") or now_iso()
                    exp.clarify_json = new_state
                    db.commit()
                    self._pause_for_clarify(db, exp, runs, clarity)
                    return
                new_state["status"] = "answered" if round_no else "checked"
                exp.clarify_json = new_state
                db.commit()
                if clarity.level == clarify.DEFAULTS:
                    exp_svc.emit_event(
                        db,
                        exp_id,
                        "clarify",
                        {
                            "status": "defaults",
                            "questions": [],
                            "defaults": clarity.defaults,
                            "reasons": clarity.reasons,
                        },
                    )
                record_service.record_clarification(exp_id, new_state)

            # 第三章阻塞性信息：明确要做数据分析但没有任何数据文件 → 必须向用户提问，不得假设数据
            blocking_no_data = [b for b in assessment.plan.blocking if str(b.get("key")) == "no_data"]
            if blocking_no_data:
                term = assessment.terminate(
                    "blocked_data",
                    evidence="；".join(str(b.get("label")) for b in blocking_no_data),
                    completed_steps=["接收任务", "读取上传数据", "加载规则与任务识别"],
                    suggestions="；".join(str(b.get("ask")) for b in blocking_no_data),
                )
                exp.rule_plan_json = {**assessment.to_dict(), "termination": term}
                db.commit()
                for run in runs:
                    self._fail_run(run, term["text"], stage="load_rules")
                self._step(db, exp_id, runs, "load_rules", "err", term["text"][:900])
                self._step(
                    db, exp_id, runs, "generate_code", "skipped",
                    "阻塞性信息缺失（没有数据文件），按规则第三章未进入代码生成",
                )
                exp_svc.emit_event(db, exp_id, "error", {"message": term["text"]})
                exp_svc.finish_experiment(db, exp, "failed", error=term["text"])
                record_service.finalize_experiment(exp_id)
                logger.warning("任务 %s 因阻塞性信息缺失终止：%s", exp_id, term["text"])
                return

            # 步骤 4：调用在线大模型生成 Python 代码（第二阶段）
            self._step(db, exp_id, runs, "generate_code", "running", "正在检查模型服务可用性")
            available, errors = self._check_models(db, exp)
            db.commit()

            if not available:
                msg = "；".join(errors)
                for run in runs:
                    # run.error 是 _check_models 针对该模型写的具体原因（缺哪个密钥/被停用/不存在）
                    self._fail_run(run, run.error or "；".join(errors), stage="generate_code")
                self._step(db, exp_id, runs, "generate_code", "err", msg, keep_existing_message=True)
                db.commit()
                exp_svc.emit_event(db, exp_id, "progress", {"finished": 0, "total": len(runs)})
                exp_svc.emit_event(db, exp_id, "error", {"message": msg})
                exp_svc.finish_experiment(db, exp, "failed", error=msg)
                record_service.finalize_experiment(exp_id)
                logger.info("任务 %s 结束：%s", exp_id, msg)
                return

            total = len(runs)
            finished = 0
            generated: dict[str, codegen_service.GeneratedCode] = {}

            for run in runs:
                if exp_svc.is_cancelled(db, exp_id):
                    db.commit()
                    logger.info("任务 %s 已被取消，停止后续模型调用", exp_id)
                    return

                finished += 1
                if run.model_id not in available:
                    # _check_models 已经写好该模型不可用的具体原因，这里不再重复调用
                    self._step_one(
                        db, exp_id, run, "generate_code", "err", run.error or "模型不可用"
                    )
                    exp_svc.emit_event(db, exp_id, "progress", {"finished": finished, "total": total})
                    continue

                api_model = registry.api_model_for(run.model_id) or "未配置模型名"
                self._step_one(
                    db,
                    exp_id,
                    run,
                    "generate_code",
                    "running",
                    f"正在调用 {run.model_name}（{api_model}）生成 Python 代码",
                )
                run.status = "running"
                run.started_at = run.started_at or now_iso()
                db.commit()
                exp_svc.emit_event(
                    db, exp_id, "model", {"model_id": run.model_id, "status": "running"}
                )

                call_started = time.time()
                result = codegen_service.generate_for_run(
                    db, run=run, experiment=exp, rules=rule_payload, files_profile=profiles,
                    rule_block=assessment.code_block(),
                    context_block=self._context_block(db, exp, "codegen", question=ctx),
                )
                duration = int((time.time() - call_started) * 1000)
                generated[run.model_id] = result
                run.duration_ms = duration

                if result.ok:
                    # 真实拿到代码：写进 attempts 第 1 条，前端可直接展示
                    self._attach_code(run, result)
                    self._step_one(
                        db, exp_id, run, "generate_code", "done", result.user_message(),
                        duration_ms=duration,
                    )
                else:
                    self._fail_run(
                        run, result.user_message(), stage="generate_code", duration_ms=duration
                    )

                db.commit()
                exp_svc.emit_event(db, exp_id, "progress", {"finished": finished, "total": total})
                exp_svc.emit_event(
                    db,
                    exp_id,
                    "model",
                    {
                        "model_id": run.model_id,
                        "status": run.status,
                        "error": run.error or "",
                        "code_lines": result.code_lines,
                    },
                )

            # 步骤 5/6/7（A9 + A10 + A11）：
            # 执行 → 判断 →（A10 判 needs_revision 且属于可修代码问题时）自动修正 → 再执行 → 再判断
            # 最多 retries 次修正（代码层硬上限 3），初次执行不计入重试次数。
            exec_summary, infra_error, corrections = self._run_corrections(
                db, exp, runs, rule_payload, files, planned_names, decision_files,
                assessment=assessment,
            )
            db.commit()

            if exp_svc.is_cancelled(db, exp_id):
                logger.info("任务 %s 在执行/纠错阶段被取消", exp_id)
                return

            # 步骤 7（A12）：独立结果校验——对每个模型最后一次真实执行做确定性检查
            validations = self._validate_runs(
                db, exp, runs, files, planned_names, assessment=assessment
            )
            db.commit()

            if exp_svc.is_cancelled(db, exp_id):
                logger.info("任务 %s 在校验阶段被取消", exp_id)
                return

            # 能力一：A11 之后仍失败 → 归因；属于“路线错误”则重新规划（独立上限），再跑 A12。
            # 基础设施故障、纯计算错误、代码语法错误都不在这里重规划。
            pre_status = self._final_status(runs, validations, infra_error, exec_summary)
            if settings.replan_enabled and pre_status in {"partial", "failed"} and not infra_error:
                changed, replan_infra = self._run_replan(
                    db, exp, runs, rule_payload, files, planned_names, decision_files,
                    assessment, validations, corrections,
                )
                infra_error = infra_error or replan_infra
                if changed:
                    db.commit()
                    # 重新规划可能追加了失败尝试；如果此前已有真实成功执行，
                    # 最终结果仍应指向那次成功，不能被后面的失败尝试覆盖。
                    for run in runs:
                        self._restore_success_baseline(run)
                    validations = self._validate_runs(
                        db, exp, runs, files, planned_names, assessment=assessment
                    )
                    db.commit()
                    for run in runs:
                        if run.status == "succeeded":
                            last = (run.attempts_json or [{}])[-1]
                            exec_summary[run.model_id] = (
                                f"执行成功：exit_code={last.get('exit_code')}，"
                                f"{last.get('exec_duration_ms') or 0} ms"
                            )

            # 能力四：运行监控（只记录与提示，不自动换模型、不改执行器模式）
            if settings.monitor_enabled:
                monitor.record(db, exp, stage="post_validate")

            # 收尾：A11 自动纠错、A12 独立校验、A13 最终答案、A14 运行记录都已在链路上真实执行，
            # finalize 步骤按真实结果标记（不再写“尚未实现”这类过时文案）。
            parts: list[str] = []
            for run in runs:
                name = run.model_name or run.model_id
                if run.status == "succeeded":
                    line = f"{name}：{exec_summary.get(run.model_id, '代码已执行完成')}"
                else:
                    line = f"{name}：{run.error}"
                corr = corrections.get(run.model_id) or {}
                if corr:
                    retried = int(corr.get("retry_count") or 0)
                    status_label = CORRECTION_LABELS.get(str(corr.get("status") or ""), corr.get("status") or "")
                    if retried or str(corr.get("status") or "") not in {"not_needed", ""}:
                        line += f"｜自动纠错 {retried}/{corr.get('max_retries')} 次（{status_label}）"
                dec = corr.get("decision")
                if dec is not None:
                    if dec.ok:
                        verdict = (
                            "已完成"
                            if dec.decision == decision.DECISION_COMPLETED
                            else "需要修正"
                        )
                        line += f"｜决策：{verdict}（confidence={dec.confidence or '未给出'}）"
                    else:
                        line += "｜决策：判断失败（详见日志）"
                report = validations.get(run.model_id) or {}
                if report:
                    label = VALIDATION_LABELS.get(
                        str(report.get("validation_status") or ""), str(report.get("validation_status") or "")
                    )
                    line += (
                        f"｜独立校验：{label}（通过 {report.get('passed_count', 0)} / "
                        f"失败 {report.get('failed_count', 0)} / 无法验证 {report.get('unverifiable_count', 0)}）"
                    )
                events = [
                    e for e in ((exp.replan_json or {}).get("events") or [])
                    if str(e.get("model_id") or "") == run.model_id
                ]
                if events:
                    last_event = events[-1]
                    line += (
                        f"｜重新规划 {len(events)} 次（{last_event.get('error_label') or ''}："
                        f"{str(last_event.get('reason') or '')[:120]}）"
                    )
                parts.append(line)
            db.commit()

            msg = "；".join(parts)
            exp_svc.emit_event(db, exp_id, "progress", {"finished": total, "total": total})
            final_status = self._final_status(runs, validations, infra_error, exec_summary)

            # 规则 V2.0：声明清单（9.5）与异常终止说明（第十章）写入规则快照，A14 记录/导出可追溯
            plan_snapshot = dict(exp.rule_plan_json or {})
            declarations_by_model: dict[str, list[str]] = {}
            for run in runs:
                attempts = copy.deepcopy(run.attempts_json or [])
                last = attempts[-1] if attempts else {}
                checks = list(last.get("rule_checks") or [])
                declarations_by_model[run.model_id] = assessment.declarations(checks)
            plan_snapshot["declarations"] = declarations_by_model
            plan_snapshot["checks"] = {
                run.model_id: {
                    "attempt": int((run.attempts_json or [{}])[-1].get("index") or 0)
                    if run.attempts_json else 0,
                    "summary": (run.attempts_json or [{}])[-1].get("rule_check_summary") or {},
                    "checks": (run.attempts_json or [{}])[-1].get("rule_checks") or [],
                }
                for run in runs
            }
            if final_status in {"failed", "error"}:
                statuses = {str((c or {}).get("status") or "") for c in corrections.values()}
                reason = (
                    "max_retries"
                    if repair_service.CORRECTION_MAX_RETRIES in statuses
                    else "exec_failed"
                )
                completed = [
                    str(step.get("label") or step.get("key"))
                    for step in (runs[0].steps_json if runs else []) or []
                    if step.get("status") == "done"
                ]
                term = assessment.terminate(reason, evidence=msg[:500], completed_steps=completed)
                plan_snapshot["termination"] = term
                msg = msg + "｜终止判定：" + term["text"]
            exp.rule_plan_json = plan_snapshot
            db.commit()

            exp_svc.finish_experiment(db, exp, final_status, error=msg)
            # A14：收尾写最终输出（结论 / 指标 / 最终代码 / 最终日志）与记录状态
            outcome = record_service.finalize_experiment(exp_id)
            # 最终答案与运行记录的真实状态写回 finalize 步骤
            self._close_steps_after_decision(db, exp_id, runs, final_status, outcome)
            if settings.monitor_enabled:
                monitor.record(db, exp, stage="finalize")
            logger.info(
                "任务 %s 结束（%s）：%s 个模型，生成代码 %s 个，执行成功 %s 个，用时 %.1fs",
                exp_id,
                final_status,
                total,
                sum(1 for r in generated.values() if r.ok),
                sum(1 for r in runs if r.status == "succeeded"),
                time.time() - started,
            )
            return

    # ---------------- 辅助 ----------------
    def _pause_for_clarify(self, db, exp: Experiment, runs, clarity) -> None:
        """关键信息缺失：暂停任务（awaiting_input，非失败），把问题交给用户。"""
        exp_id = exp.experiment_id
        exp.status = "awaiting_input"
        exp.record_state = "waiting"
        exp.error = ""
        questions = list(clarity.questions or [])
        text = "需要你补充关键信息后才能继续：" + "；".join(
            str(q.get("question") or "") for q in questions
        )
        self._step(db, exp_id, runs, "generate_code", "wait", text[:900])
        exp_svc.emit_event(
            db,
            exp_id,
            "clarify",
            {
                "status": "awaiting_input",
                "questions": questions,
                "reasons": clarity.reasons,
                "defaults": clarity.defaults,
                "message": "任务已暂停，等待你补充关键信息；补充后从原任务继续，不会重新开始",
            },
        )
        exp_svc.emit_event(db, exp_id, "snapshot", exp_svc.build_snapshot(db, exp))
        db.commit()
        logger.info("任务 %s 暂停等待用户补充信息：%s", exp_id, text[:200])

    def _context_block(self, db, exp: Experiment, stage: str, question=None) -> str:
        """按阶段检索长上下文；短题目或未启用时返回空串（调用方行为不变）。"""
        if not settings.long_context_enabled:
            return ""
        meta = exp.context_json or {}
        if not meta.get("enabled"):
            return ""
        q = question or question_context.load_question_context(db, exp)
        text = (q.text or "") + (("\n\n" + q.doc) if q.doc else "")
        budgets = {
            "codegen": settings.context_codegen_budget,
            "decision": settings.context_decision_budget,
            "fix": settings.context_fix_budget,
            "validate": settings.context_validate_budget,
        }
        return long_context.render_from_meta(
            text,
            meta,
            stage,
            question=q.text or "",
            budget=int(budgets.get(stage, settings.context_codegen_budget)),
        )

    def _check_models(self, db, exp: Experiment) -> tuple[list[str], list[str]]:
        available: list[str] = []
        errors: list[str] = []
        selected = list(exp.models_json or [])
        for run in db.scalars(select(ModelRun).where(ModelRun.experiment_id == exp.experiment_id)):
            cfg = model_service.get(db, run.model_id)
            if cfg is None:
                run.model_name = run.model_id
                run.status = "failed"
                run.error = f"模型 {run.model_id} 不在模型目录中"
                errors.append(run.error)
                continue
            run.model_name = cfg.name
            run.version = cfg.version
            run.provider = cfg.provider
            if not cfg.enabled:
                run.status = "failed"
                run.error = f"模型 {cfg.name} 已被管理员停用"
                errors.append(run.error)
                continue
            if not model_service.is_configured(cfg.id):
                run.status = "failed"
                run.error = (
                    f"模型 {cfg.name} 未配置 API Key（请在 .env 中设置 {model_service.env_name(cfg.id)}），"
                    "无法生成分析代码"
                )
                errors.append(run.error)
                continue
            available.append(cfg.id)
        for mid in selected:
            if model_service.get(db, mid) is None and not any(mid in e for e in errors):
                errors.append(f"模型 {mid} 不在模型目录中")
        db.commit()
        return available, errors

    def _step(
        self,
        db,
        exp_id: str,
        runs,
        key: str,
        status: str,
        message: str,
        *,
        keep_existing_message: bool = False,
    ) -> None:
        now = now_iso()
        for run in runs:
            # 必须 deepcopy 后再赋值：直接改原 list 里的 dict，
            # SQLAlchemy 的 JSON 列检测不到变化（旧值和新值是同一对象），不会写库。
            steps = copy.deepcopy(run.steps_json or [])
            for step in steps:
                if step.get("key") != key:
                    continue
                step["status"] = status
                if message and not (keep_existing_message and step.get("message")):
                    step["message"] = message
                if not step.get("started_at"):
                    step["started_at"] = now
                if status in {"done", "err", "skipped"}:
                    step["ended_at"] = now
            run.steps_json = steps
        db.commit()
        exp_svc.emit_event(
            db,
            exp_id,
            "step",
            {"step": {"key": key, "label": exp_svc.STEP_LABELS.get(key, key), "status": status, "message": message}},
        )

    def _fail_run(
        self, run: ModelRun, message: str, *, stage: str, duration_ms: int | None = None
    ) -> None:
        run.status = "failed"
        run.error = message
        run.finished_at = now_iso()
        if duration_ms is not None:
            run.duration_ms = duration_ms
        steps = copy.deepcopy(run.steps_json or [])
        for step in steps:
            if step.get("key") == stage:
                step["status"] = "err"
                step["message"] = message
                step["ended_at"] = now_iso()
                if duration_ms is not None:
                    step["duration_ms"] = duration_ms
            elif step.get("status") == "pending":
                step["status"] = "skipped"
        run.steps_json = steps

    def _step_one(
        self,
        db,
        exp_id: str,
        run: ModelRun,
        key: str,
        status: str,
        message: str,
        *,
        duration_ms: int | None = None,
    ) -> None:
        """只更新一个模型的某个步骤（多个模型并行/顺序调用时消息互不覆盖）。"""
        steps = copy.deepcopy(run.steps_json or [])
        exp_svc.set_step(steps, key, status, message, duration_ms)
        run.steps_json = steps
        db.commit()
        exp_svc.emit_event(
            db,
            exp_id,
            "step",
            {
                "model_id": run.model_id,
                "step": {
                    "key": key,
                    "label": exp_svc.STEP_LABELS.get(key, key),
                    "status": status,
                    "message": message,
                    "duration_ms": duration_ms,
                },
            },
        )

    def _attach_code(self, run: ModelRun, result) -> None:
        """把真实生成的代码写进 attempts 第 1 条（前端据此展示“已生成的代码”）。

        status="generated" 且 exit_code=None：诚实地表示“代码还没跑”。
        A9 执行器跑完后，会在同一条 attempt 上补齐 stdout / stderr / exit_code。
        """
        run.attempts_json = [
            {
                "index": 1,
                "code": result.code,
                "stdout": "",
                "stderr": "",
                "error": "",
                "error_type": "",
                "exit_code": None,
                "status": "generated",
                "duration_ms": result.latency_ms,
                "fix_note": "已由模型生成，等待第三阶段执行器运行",
                "created_at": now_iso(),
            }
        ]
        run.error = result.user_message()
        # A14：初始生成的代码先落一条执行记录（status=generated，尚未执行）
        record_service.sync_attempt(
            run.experiment_id, run.model_id, run.attempts_json[0], model_name=run.model_name
        )

    def _plan_data_files(
        self, files: list, profiles: list[dict]
    ) -> tuple[list[str], list[dict]]:
        """算出数据文件在执行工作目录里的真实文件名，并把画像改写成同一份名字。

        - 返回 (planned_names, decision_files)；
        - 同名文件按 plan_data_names 的规则变成 name__2.csv，模型在代码生成和决策阶段
          看到的都是这个名字，执行器也按这个名字落盘，不会出现“静默改名”；
        - 题目文件不在 files 里（files 只含 role=data），所以不会被写进数据清单。
        """
        data_rows = [row for row in files if row is not None]
        planned_names = executor.plan_data_names([row.original_name for row in data_rows])
        pending: dict[str, list[str]] = {}
        for row, actual in zip(data_rows, planned_names):
            pending.setdefault(row.original_name, []).append(actual)
        for profile in profiles:
            original = str(profile.get("name") or "")
            queue = pending.get(original) or []
            if queue:
                profile["name"] = queue.pop(0)
                if profile["name"] != original:
                    profile["original_name"] = original
        decision_files = [
            {
                "name": p.get("name"),
                "format": p.get("format"),
                "rows": p.get("rows"),
                "cols": p.get("cols"),
            }
            for p in profiles
        ]
        return planned_names, decision_files

    def _prepare_staged_files(
        self, files, planned_names: list[str] | None = None
    ) -> tuple[list, list[str]]:
        """把本次实验的数据文件整理成执行器要暂存的清单（文件名与提示词完全一致）。

        返回 (staged_files, file_notes)；file_notes 记录路径不合法等异常（不中断其它文件）。
        """
        staged_files: list = []
        file_notes: list[str] = []
        plan = list(planned_names or [])
        index = 0
        for row in files:
            if row is None:
                continue
            try:
                staged_files.append(
                    executor.DataFile(
                        row.original_name,
                        file_service.absolute_path(row),
                        target_name=(plan[index] if index < len(plan) else ""),
                    )
                )
            except HTTPException as exc:
                file_notes.append(f"{row.original_name}：{exc.detail}")
            index += 1
        return staged_files, file_notes

    def _execute_attempt(
        self,
        db,
        exp_id: str,
        run: ModelRun,
        attempts: list,
        code: str,
        staged_files: list,
        *,
        timeout: int,
        mode: str,
        assessment=None,
    ):
        """执行**一次**代码，并把真实结果写进 attempts[-1]（A9 唯一执行入口）。

        初次执行与每次重试都走同一条路径：同一个执行器、同一份数据文件、同样的超时。
        返回 ExecResult（真实结果，失败也不抛异常）。
        """
        name = run.model_name or run.model_id
        index = int(attempts[-1].get("index") or len(attempts))
        self._step_one(
            db, exp_id, run, "execute_code", "running",
            f"正在执行 {name} 第 {index} 次代码（{mode} 模式，超时 {timeout}s）",
        )
        result = executor.run_code(
            code,
            files=staged_files,
            experiment_id=exp_id,
            timeout=timeout,
        )

        attempt = attempts[-1]
        # 生成/修复耗时记在 duration_ms 上；执行耗时单独记 exec_duration_ms，两者相加进 total。
        generate_ms = int(attempt.get("duration_ms") or 0)
        exec_ms = int(result.duration_ms or 0)
        is_retry = index > 1
        attempt.update(
            {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "stdout_bytes": result.stdout_bytes,
                "stderr_bytes": result.stderr_bytes,
                "output_truncated": bool(result.truncated),
                "error": result.error,
                "error_type": result.error_code,
                "exit_code": result.exit_code,
                "status": "success" if result.ok else result.status,
                "exec_mode": result.mode,
                "exec_files": list(result.files),
                "generate_duration_ms": generate_ms,
                "exec_duration_ms": exec_ms,
                "total_duration_ms": generate_ms + exec_ms,
                "executed_at": now_iso(),
                "fix_note": (
                    ("已由 A9 执行器真实运行（第 %d 次，修复后重跑）" % index)
                    if result.ok and is_retry
                    else "已由 A9 执行器真实运行"
                    if result.ok
                    else (
                        "运行失败，真实错误见 stderr（已进入自动纠错判断）" if is_retry
                        else "运行失败，真实错误见 stderr（A11 会据此判断是否修正）"
                    )
                ),
            }
        )
        # 规则 V2.0：对本次真实代码与真实输出做 7.5/8.3 机器核对（确定性，不调用模型）
        if assessment is not None:
            try:
                rule_result = assessment.check_attempt(code, result.stdout or "")
                attempt["rule_checks"] = rule_result["checks"]
                attempt["rule_check_summary"] = rule_result["summary"]
            except Exception:  # 规则核对自身异常不得影响执行结果落库
                logger.exception("规则核对异常 experiment=%s model=%s", exp_id, run.model_id)
                attempt["rule_checks"] = []
        run.attempts_json = copy.deepcopy(attempts)  # 赋新对象，避免 SQLAlchemy 认为「没变化」而不写库
        run.finished_at = now_iso()
        run.duration_ms = generate_ms + exec_ms
        if attempt.get("decision"):
            run.duration_ms += int((attempt.get("decision") or {}).get("latency_ms") or 0)
        # A14：把这次真实执行的 stdout / stderr / exit_code / 耗时写进执行记录（与代码同一条）
        record_service.sync_attempt(exp_id, run.model_id, attempt, model_name=run.model_name)

        if result.ok:
            run.status = "succeeded"
            run.error = ""
            out_lines = len([ln for ln in (result.stdout or "").splitlines() if ln.strip()])
            line = f"执行成功：exit_code=0，{result.duration_ms} ms，输出 {out_lines} 行"
            self._step_one(
                db, exp_id, run, "execute_code", "done",
                f"{name}：第 {index} 次执行成功：exit_code=0，{result.duration_ms} ms，输出 {out_lines} 行",
                duration_ms=result.duration_ms,
            )
        else:
            if result.status == executor.STATUS_TIMEOUT:
                run.status = "timeout"
            elif result.status == executor.STATUS_INFRA_ERROR:
                run.status = "error"
            else:
                run.status = "failed"

            tail = [ln for ln in (result.stderr or "").strip().splitlines() if ln.strip()]
            reason = result.error or "执行失败"
            if tail:
                reason += "｜" + tail[-1][:300]
            run.error = (
                f"代码执行失败：{reason}" if result.status != executor.STATUS_INFRA_ERROR else reason
            )
            self._step_one(
                db, exp_id, run, "execute_code", "err",
                f"{name}：第 {index} 次执行失败：{reason}"[:600],
                duration_ms=result.duration_ms,
            )
        db.commit()
        return result

    def _execute_generated(
        self,
        db,
        exp: Experiment,
        runs,
        files,
        planned_names: list[str] | None = None,
    ) -> tuple[dict[str, str], str]:
        """步骤 5（A9）：把每个模型生成的代码真实跑一遍（不带自动纠错的老入口）。

        planned_names：与 files 一一对应的真实落盘文件名（plan_data_names 的结果）。

        返回 (每个模型的一句话小结, 环境级错误)。主流程现在走 _run_corrections()，
        本方法保留给单测与需要“只执行、不纠错”的调用方。
        """
        exp_id = exp.experiment_id
        timeout = int(settings.executor_timeout_seconds)
        mode = executor.resolve_mode()
        staged_files, file_notes = self._prepare_staged_files(files, planned_names)

        todo: list[tuple[ModelRun, list]] = []
        for run in runs:
            if run.status == "failed":
                continue
            attempts = copy.deepcopy(run.attempts_json or [])
            code = (attempts[0].get("code") if attempts else "") or ""
            if not code.strip():
                self._step_one(db, exp_id, run, "execute_code", "skipped", "该模型没有产出可执行代码")
                continue
            todo.append((run, attempts))

        if not todo:
            note = "没有可执行的代码（生成阶段全部失败）"
            if file_notes:
                note += "；文件异常：" + "、".join(file_notes)
            self._step(db, exp_id, runs, "execute_code", "skipped", note)
            return {}, ""

        summary: dict[str, str] = {}
        infra_error = ""
        for run, attempts in todo:
            result = self._execute_attempt(
                db, exp_id, run, attempts, attempts[0].get("code") or "",
                staged_files, timeout=timeout, mode=mode,
            )
            if result.ok:
                out_lines = len([ln for ln in (result.stdout or "").splitlines() if ln.strip()])
                summary[run.model_id] = f"执行成功：exit_code=0，{result.duration_ms} ms，输出 {out_lines} 行"
            else:
                if result.status == executor.STATUS_INFRA_ERROR:
                    infra_error = infra_error or result.error
                summary[run.model_id] = run.error

        return summary, infra_error

    def _decide_one(
        self,
        db,
        exp: Experiment,
        run: ModelRun,
        rules: list[dict],
        data_files: list[dict] | None = None,
        attempts: list | None = None,
        assessment=None,
    ):
        """对某条执行记录做**一次**完成度判断（A10 唯一入口），返回 DecisionResult 或 None。

        attempts：调用方持有的同一条 attempts 列表（纠错循环里必须传，保证决策写回同一条记录）；
        不传时按 run.attempts_json 复制一份。
        所有前置条件不满足时返回 None（并在 inspect 步骤写明原因），调用方据此决定是否纠错。
        """
        exp_id = exp.experiment_id
        name = run.model_name or run.model_id
        if attempts is None:
            attempts = copy.deepcopy(run.attempts_json or [])
        if not attempts or not str(attempts[-1].get("code") or "").strip():
            self._step_one(
                db, exp_id, run, "inspect", "skipped",
                f"{name}：没有生成可执行代码，没有执行日志可以判断",
            )
            return None
        if not attempts[-1].get("executed_at"):
            self._step_one(
                db, exp_id, run, "inspect", "skipped",
                f"{name}：该模型的代码没有真正执行，没有执行日志可以判断",
            )
            return None

        # 环境级故障不交给模型判断：没有有效执行结果时，模型的任何结论都不可信
        exec_status = str(attempts[-1].get("status") or "")
        if exec_status in {executor.STATUS_INFRA_ERROR, executor.STATUS_DISABLED}:
            reason = attempts[-1].get("error") or "执行环境不可用"
            self._step_one(
                db, exp_id, run, "inspect", "skipped",
                f"{name}：执行环境故障（{attempts[-1].get('error_type') or exec_status}），"
                f"不进入完成度判断：{reason}"[:600],
            )
            return None

        api_model = registry.api_model_for(run.model_id) or "未配置模型名"
        index = int(attempts[-1].get("index") or len(attempts))
        self._step_one(
            db, exp_id, run, "inspect", "running",
            f"{name}：正在把第 {index} 次执行日志发回同一模型（{api_model}）判断任务是否完成",
        )
        db.commit()

        rule_block = (
            assessment.decision_block(list(attempts[-1].get("rule_checks") or []))
            if assessment is not None
            else ""
        )
        ctx_block = self._context_block(db, exp, "decision")
        if ctx_block:
            rule_block = (rule_block + "\n\n" if rule_block else "") + (
                "【题目长上下文检索片段（决策阶段：任务目标与要求，含来源）】\n" + ctx_block
            )
        dec = decision.decide_for_run(
            db,
            run=run,
            experiment=exp,
            rules=rules,
            attempt=attempts[-1],
            data_files=data_files,
            rule_block=rule_block,
        )
        self._attach_decision(run, dec, attempts)
        db.commit()

        if dec.ok:
            if dec.decision == decision.DECISION_COMPLETED:
                message = (
                    f"{name}：模型判断任务已完成（confidence={dec.confidence or '未给出'}）"
                    f"｜{dec.reason}"
                )
            else:
                missing = "；".join(dec.missing_requirements) or dec.reason
                message = (
                    f"{name}：模型判断需要修正（confidence={dec.confidence or '未给出'}）"
                    f"｜{missing}"
                )
            self._step_one(db, exp_id, run, "inspect", "done", message[:600], duration_ms=dec.latency_ms)
        else:
            self._step_one(
                db, exp_id, run, "inspect", "err",
                f"{name}：完成度判断失败：{dec.error_message}"[:600],
                duration_ms=dec.latency_ms,
            )
        db.commit()
        return dec

    def _contract_gate(self, db, exp: Experiment, run: ModelRun, attempt: dict):
        """A11 前置的确定性任务契约门禁。

        为什么放在 A10 之后：A10 是模型自评，第三轮已经出现“A10 说完成、A12 也
        passed，但样本/单位/诊断与题目不符”的情况。这里用题面能确定的约束做一次
        硬检查；只要契约项 fatal failed，就把决策改写成 needs_revision，让 A11 带着
        具体失败项继续修，而不是等到 A12 才判失败、失去修复机会。

        不改变 A10 的真实记录：A10 的 decision 仍留在 attempts 里；契约门禁单独写
        `contract_gate` 字段，便于追溯“为什么 A10 说完成还要修”。
        """
        if str(attempt.get("status")) != "success" or not attempt.get("executed_at"):
            return None
        question = question_context.load_question_context(db, exp)
        if not question.has_content:
            return None
        contract = task_contract.extract(question.text, question.doc)
        if contract.empty:
            return None
        try:
            bundle = validation_metrics.extract_metrics(str(attempt.get("stdout") or ""))
            checks = validation_contract.check_contract(
                contract, str(attempt.get("code") or ""), bundle
            )
        except Exception:  # pragma: no cover - 门禁自身异常不能打断主流程
            logger.exception("任务契约门禁异常 experiment=%s model=%s", exp.experiment_id, run.model_id)
            return None
        failed = [c for c in checks if c.status == "failed" and c.fatal]
        attempt["contract_gate"] = {
            "checked_at": now_iso(),
            "contract": contract.as_dict(),
            "failed": [
                {"name": c.name, "expected": c.expected, "actual": c.actual, "message": c.message}
                for c in failed
            ],
            "passed_count": sum(1 for c in checks if c.status == "passed"),
            "failed_count": len(failed),
        }
        if not failed:
            return None
        missing = [
            f"{c.name}：{c.message or c.actual or c.expected}"[:220] for c in failed[:8]
        ]
        gate = decision.DecisionResult(
            model_id=run.model_id,
            model_name=run.model_name or run.model_id,
            provider="deterministic-contract",
            api_model="task-contract",
            ok=True,
            decision=decision.DECISION_NEEDS_REVISION,
            reason="任务契约硬检查未通过：" + "；".join(missing)[:800],
            evidence=[f"{c.name}={c.actual}" for c in failed[:8]],
            missing_requirements=missing,
            confidence="high",
            call_status=decision.CALL_OK,
            parse_status=decision.PARSE_OK,
            decided_at=now_iso(),
        )
        self._step_one(
            db, exp.experiment_id, run, "inspect", "done",
            f"{run.model_name or run.model_id}：任务契约门禁未通过，转 A11 修正｜"
            + "；".join(missing)[:420],
        )
        db.commit()
        return gate

    def _decide_generated(
        self, db, exp: Experiment, runs, rules: list[dict], data_files: list[dict] | None = None
    ) -> dict:
        """步骤 6（A10）：把真实执行日志发回对应模型，判断任务是否完成。

        硬约束：
        - 每个模型只用自己的代码与日志，独立调用、独立落库，绝不串模型；
        - 判断结果写在同一条 attempt 的 "decision" 字段里（复用现有 JSON 列，不改表结构）；
        - 决策调用失败 → 该模型 inspect 步骤标 err 并写明原因，绝不默认“已完成”；
        - **执行基础设施错误（infra_error / disabled）不进入完成度判断**；
        - 一个模型失败不影响其他模型已落库的执行结果。
        """
        exp_id = exp.experiment_id
        results: dict = {}

        if not settings.decision_enabled:
            self._step(
                db, exp_id, runs, "inspect", "skipped",
                "决策循环已关闭（DECISION_ENABLED=false），本次只返回执行日志",
            )
            return results

        for run in runs:
            if exp_svc.is_cancelled(db, exp_id):
                logger.info("任务 %s 在决策阶段被取消", exp_id)
                break
            dec = self._decide_one(db, exp, run, rules, data_files)
            if dec is not None:
                results[run.model_id] = dec
        return results

    # ------------------------------------------------------------------
    # A11：执行 → 判断 →（必要时）修正 → 再执行 → 再判断
    # ------------------------------------------------------------------
    def _run_corrections(
        self,
        db,
        exp: Experiment,
        runs,
        rules: list[dict],
        files,
        planned_names: list[str] | None = None,
        data_files: list[dict] | None = None,
        assessment=None,
    ) -> tuple[dict[str, str], str, dict]:
        """A9 + A10 + A11 的闭环：逐个模型独立地“执行 → 判断 → 修正 → 重跑 → 再判断”。

        硬约束（都在代码里，不靠提示词）：
        - 初次执行不计入重试；`retry_count < max_retries` 才可能再修一次；
        - max_retries 由 repair_service.effective_max_retries 计算，上限硬编码为 3；
        - 因此单个模型的 attempts 最多 1+3=4 条，模型修复请求最多 3 次；
        - 环境级错误（infra_error/disabled/数据文件缺失/决策失败）不进入修正；
        - 每次重跑都重新调用 A10，绝不沿用上一次的判断结论；
        - 修正代码仍走同一个 A9 执行器和同一份数据文件。

        返回 (每个模型的小结, 环境级错误, 每个模型的纠错信息)。
        """
        exp_id = exp.experiment_id
        timeout = int(settings.executor_timeout_seconds)
        mode = executor.resolve_mode()
        options = exp.options_json or {}
        max_retries = repair_service.effective_max_retries(options.get("max_retries"))
        staged_files, file_notes = self._prepare_staged_files(files, planned_names)

        summary: dict[str, str] = {}
        infra_error = ""
        corrections: dict[str, dict] = {}

        todo: list[tuple[ModelRun, list]] = []
        for run in runs:
            if run.status == "failed":  # 代码生成阶段就失败的模型，没有代码可执行
                continue
            attempts = copy.deepcopy(run.attempts_json or [])
            code = (attempts[0].get("code") if attempts else "") or ""
            if not code.strip():
                self._step_one(db, exp_id, run, "execute_code", "skipped", "该模型没有产出可执行代码")
                self._step_one(db, exp_id, run, "inspect", "skipped", "没有执行日志可以判断")
                self._step_one(db, exp_id, run, "fix_code", "skipped", "没有可修复的代码")
                corrections[run.model_id] = {
                    "initial_attempt": 0,
                    "retry_count": 0,
                    "max_retries": max_retries,
                    "attempt_no": 0,
                    "status": repair_service.CORRECTION_ABORTED,
                    "reason": "该模型没有生成可执行代码",
                }
                continue
            todo.append((run, attempts))

        if not todo:
            note = "没有可执行的代码（生成阶段全部失败）"
            if file_notes:
                note += "；文件异常：" + "、".join(file_notes)
            self._step(db, exp_id, runs, "execute_code", "skipped", note)
            self._step(db, exp_id, runs, "fix_code", "skipped", "没有可修复的代码")
            return {}, "", corrections

        for run, attempts in todo:
            if exp_svc.is_cancelled(db, exp_id):
                logger.info("任务 %s 在纠错阶段被取消", exp_id)
                corrections.setdefault(run.model_id, {})["status"] = repair_service.CORRECTION_ABORTED
                break

            name = run.model_name or run.model_id
            correction = {
                "initial_attempt": 1,
                "retry_count": 0,
                "max_retries": max_retries,
                "attempt_no": 1,
                "status": "",
                "reason": "",
                "fix_calls": 0,
            }
            corrections[run.model_id] = correction

            # ---- ① 初次执行（不计入重试） ----
            result = self._execute_attempt(
                db, exp_id, run, attempts, attempts[0].get("code") or "",
                staged_files, timeout=timeout, mode=mode, assessment=assessment,
            )
            if result.status == executor.STATUS_INFRA_ERROR:
                infra_error = infra_error or result.error

            # ①' 环境故障：不判断完成度、不进入修正（改代码解决不了 Docker/权限问题）
            if result.status in {executor.STATUS_INFRA_ERROR, executor.STATUS_DISABLED}:
                reason = result.error or "执行环境不可用"
                correction.update(
                    status=repair_service.CORRECTION_INFRA,
                    reason=f"执行环境故障（{result.error_code or result.status}），不进入自动纠错：{reason}",
                )
                self._step_one(
                    db, exp_id, run, "inspect", "skipped",
                    f"{name}：执行环境故障（{result.error_code or result.status}），不进入完成度判断"[:600],
                )
                self._step_one(
                    db, exp_id, run, "fix_code", "skipped",
                    f"{name}：执行环境故障，不进入自动纠错｜{reason}"[:600],
                )
                self._finalize_correction(run, attempts, correction, summary)
                continue

            # ---- ② 完成度判断（A10） ----
            dec = (
                self._decide_one(db, exp, run, rules, data_files, attempts=attempts, assessment=assessment)
                if settings.decision_enabled else None
            )
            if dec is not None and dec.ok:
                gate_dec = self._contract_gate(db, exp, run, attempts[-1])
                if gate_dec is not None:
                    dec = gate_dec
            if not settings.decision_enabled:
                self._step_one(
                    db, exp_id, run, "inspect", "skipped",
                    "决策循环已关闭（DECISION_ENABLED=false），无法判断是否需要修正",
                )
                correction.update(
                    status=repair_service.CORRECTION_DECISION_FAILED,
                    reason="决策循环已关闭，无法判断任务是否完成",
                )
                self._step_one(db, exp_id, run, "fix_code", "skipped", "决策循环已关闭，未进入自动纠错")
                self._finalize_correction(run, attempts, correction, summary)
                continue

            # ---- ③④ 修正 → 重跑 → 再判断（最多 max_retries 次） ----
            while True:
                gate = repair_service.gate(attempts=attempts, decision=dec, max_retries=max_retries)
                if not gate.allow:
                    correction.update(status=gate.correction_status, reason=gate.reason)
                    state = "done" if gate.code == "completed" else (
                        "skipped" if gate.correction_status in {
                            repair_service.CORRECTION_NOT_NEEDED,
                            repair_service.CORRECTION_INFRA,
                            repair_service.CORRECTION_DISABLED,
                            repair_service.CORRECTION_DECISION_FAILED,
                        } else "err"
                    )
                    self._step_one(
                        db, exp_id, run, "fix_code", state,
                        f"{name}：未进入/停止自动纠错｜{gate.reason}"[:600],
                    )
                    break

                if exp_svc.is_cancelled(db, exp_id):
                    correction.update(
                        status=repair_service.CORRECTION_ABORTED,
                        reason="任务被取消，停止自动纠错",
                    )
                    self._step_one(db, exp_id, run, "fix_code", "err", "任务被取消，停止自动纠错")
                    break

                retry_count = int(correction["retry_count"]) + 1
                next_index = len(attempts) + 1
                self._step_one(
                    db, exp_id, run, "fix_code", "running",
                    f"{name}：第 {retry_count}/{max_retries} 次自动修正——"
                    f"正在把第 {next_index - 1} 次执行的真实错误日志与 A10 判断发回同一模型",
                )
                db.commit()

                fix = repair_service.repair_for_run(
                    db,
                    run=run,
                    experiment=exp,
                    rules=rules,
                    attempt=attempts[-1],
                    decision=dec,
                    data_files=data_files,
                    attempt_no=next_index,
                    max_retries=max_retries,
                    rule_block=(
                        assessment.fix_block(
                            error_code=assessment.classify_error(
                                stderr=str(attempts[-1].get("stderr") or ""),
                                error_text=str(attempts[-1].get("error") or ""),
                                status=str(attempts[-1].get("status") or ""),
                            ),
                            violations=[
                                c for c in (attempts[-1].get("rule_checks") or [])
                                if str(c.get("status")) in {"failed", "partial"}
                            ],
                        )
                        if assessment is not None else ""
                    ),
                    context_block=self._context_block(db, exp, "fix"),
                )
                correction["fix_calls"] = int(correction.get("fix_calls") or 0) + 1
                correction["last_fix"] = {
                    "status": fix.status or "",
                    "ok": bool(fix.ok),
                    "error_code": fix.error_code,
                    "error_message": fix.error_message,
                    "explanation": fix.explanation,
                    "changed_points": list(fix.changed_points),
                    "unresolved_issues": list(fix.unresolved_issues),
                    "latency_ms": fix.latency_ms,
                    "model": fix.model_id,
                    "created_at": fix.created_at,
                    "attempt_no": next_index,
                }

                # A14：每次修复单独落一条记录（修复前代码哈希 → 修复后完整代码，成功失败都记）
                record_service.record_repair(
                    exp_id,
                    run.model_id,
                    repair_no=retry_count,
                    base_attempt_no=next_index - 1,
                    before_code=str(attempts[-1].get("code") or ""),
                    fix=fix,
                    result_attempt_no=next_index,
                )

                # 没拿到合法修复 → 不再重试同一个模型（避免无限请求）
                if not fix.repaired:
                    if fix.ok and fix.status == "cannot_repair":
                        status = repair_service.CORRECTION_CANNOT
                        reason = f"模型判断无法通过修改代码解决：{fix.explanation or '未说明原因'}"
                        state = "err"
                    else:
                        status = repair_service.CORRECTION_REPAIR_FAILED
                        reason = fix.error_message or "模型没有返回可执行的修复代码"
                        state = "err"
                    correction.update(
                        status=status,
                        reason=reason,
                        retry_count=retry_count,
                        attempt_no=next_index - 1,
                    )
                    self._step_one(
                        db, exp_id, run, "fix_code", state,
                        f"{name}：第 {retry_count} 次自动修正失败｜{reason}"[:600],
                        duration_ms=fix.latency_ms,
                    )
                    break

                # 第八章硬约束：每次重试必须改变具体策略，禁止拿同一份代码重复无效重试
                if fix.code.strip() == str(attempts[-1].get("code") or "").strip():
                    reason = "修复返回的代码与上一次完全相同，属于无效重试，按规则第八章停止"
                    correction.update(
                        status=repair_service.CORRECTION_REPAIR_FAILED,
                        reason=reason,
                        retry_count=retry_count,
                        attempt_no=next_index - 1,
                    )
                    self._step_one(
                        db, exp_id, run, "fix_code", "err",
                        f"{name}：第 {retry_count} 次自动修正被拒绝｜{reason}"[:600],
                        duration_ms=fix.latency_ms,
                    )
                    break

                self._step_one(
                    db, exp_id, run, "fix_code", "running",
                    f"{name}：已拿到修复代码（{len(fix.code.splitlines())} 行），"
                    f"变更 {len(fix.changed_points)} 处，交由 A9 重新执行"[:600],
                    duration_ms=fix.latency_ms,
                )
                # 追加独立 attempt（绝不覆盖上一份代码与日志）
                new_attempt = {
                    "index": next_index,
                    "code": fix.code,
                    "status": "generated",
                    "generated_by": "fix",
                    "duration_ms": int(fix.latency_ms or 0),
                    "generated_at": fix.created_at or now_iso(),
                    "prompt_version": fix.prompt_version,
                    "fix_model": fix.model_id,
                    "fix_model_name": fix.model_name,
                    "fix_explanation": fix.explanation,
                    "fix_changed_points": list(fix.changed_points),
                    "fix_unresolved_issues": list(fix.unresolved_issues),
                    "fix_of_attempt": next_index - 1,
                    "fix_usage": dict(fix.usage or {}),
                }
                attempts.append(new_attempt)
                run.attempts_json = copy.deepcopy(attempts)  # 赋新对象，避免 SQLAlchemy 认为「没变化」而不写库
                db.commit()
                # A14：修复后的新代码先落一条记录，执行完再由 _execute_attempt 补齐日志
                record_service.sync_attempt(exp_id, run.model_id, new_attempt, model_name=run.model_name)

                # 用 A9 重新执行（同一份数据文件、同样的超时与安全限制）
                result = self._execute_attempt(
                    db, exp_id, run, attempts, fix.code,
                    staged_files, timeout=timeout, mode=mode, assessment=assessment,
                )
                if result.status == executor.STATUS_INFRA_ERROR:
                    infra_error = infra_error or result.error

                correction.update(retry_count=retry_count, attempt_no=next_index)

                # 修复后仍遇到环境故障：不再继续修（不是代码问题）
                if result.status in {executor.STATUS_INFRA_ERROR, executor.STATUS_DISABLED}:
                    correction.update(
                        status=repair_service.CORRECTION_INFRA,
                        reason=f"修复后重新执行时执行环境故障（{result.error_code or result.status}），停止纠错",
                    )
                    self._step_one(
                        db, exp_id, run, "fix_code", "err",
                        f"{name}：修复后重新执行时执行环境故障，停止自动纠错"[:600],
                    )
                    break

                # 重跑后必须重新判断（绝不沿用上一次结论）
                dec = self._decide_one(
                    db, exp, run, rules, data_files, attempts=attempts, assessment=assessment
                )
                if dec is not None and dec.ok:
                    gate_dec = self._contract_gate(db, exp, run, attempts[-1])
                    if gate_dec is not None:
                        dec = gate_dec

                if dec is not None and dec.ok and dec.decision == decision.DECISION_COMPLETED:
                    correction.update(
                        status=repair_service.CORRECTION_REPAIRED,
                        reason=f"第 {retry_count} 次自动修正后，A10 判断任务已完成：{dec.reason}",
                    )
                    self._step_one(
                        db, exp_id, run, "fix_code", "done",
                        f"{name}：第 {retry_count} 次自动修正后重新执行并判断——任务已完成"[:600],
                    )
                    break

                # 未完成：进入下一轮（下一轮 gate 会先检查额度与可修性）
                continue

            self._finalize_correction(run, attempts, correction, summary)

        return summary, infra_error, corrections

    # ------------------------------------------------------------------
    # Agent 能力一：错误回退与重新规划（A11 之后仍失败才触发，有独立上限）
    # ------------------------------------------------------------------
    def _run_replan(
        self,
        db,
        exp: Experiment,
        runs,
        rules: list[dict],
        files,
        planned_names: list[str] | None,
        data_files: list[dict] | None,
        assessment,
        validations: dict[str, dict],
        corrections: dict[str, dict],
    ) -> tuple[bool, str]:
        """归因 → 生成新方案 → 重写代码 → 重跑 → 再判断/再校验。

        - 只处理“路线级”失败（数据/方法/任务理解/输出缺失），代码错误仍归 A11；
        - 基础设施故障直接停止，绝不通过改代码掩盖；
        - 同一模型同一类失败只重规划一次，避免无意义循环；
        - 次数上限来自 settings.replan_max（默认 2），并写进 replan_json。
        """
        if not settings.replan_enabled or not runs:
            return False, ""
        exp_id = exp.experiment_id
        max_replans = max(1, int(settings.replan_max))
        state = dict(exp.replan_json or replan.new_state(max_replans))
        state.setdefault("events", [])
        structure = replan.structure_of(self._validation_entries(files, planned_names))
        timeout = int(settings.executor_timeout_seconds)
        mode = executor.resolve_mode()
        staged_files, _ = self._prepare_staged_files(files, planned_names)
        profiles = data_profile.profile_experiment_files(db, exp)
        max_fix = repair_service.effective_max_retries((exp.options_json or {}).get("max_retries"))

        changed = False
        infra_error = ""
        tried_sigs: set[tuple[str, str]] = {
            (str(e.get("model_id") or ""), str(e.get("error_type") or ""))
            for e in state.get("events") or []
        }

        while replan.remaining(state, max_replans) > 0:
            if exp_svc.is_cancelled(db, exp_id):
                break
            targets = []
            for run in runs:
                if run.status == "failed" and not (run.attempts_json or []):
                    continue
                attempts = copy.deepcopy(run.attempts_json or [])
                if not attempts:
                    continue
                last = attempts[-1]
                # 代码根本没跑通（执行失败/超时）时，问题在代码实现，属于 A11 的范围；
                # 重规划只处理“代码跑通了、但路线/口径/变量与题目不匹配”的情况。
                if str(last.get("status")) != "success":
                    continue
                cls = replan.classify_failure(
                    attempt=last,
                    validation=validations.get(run.model_id),
                    profile=getattr(assessment, "profile", None),
                    structure=structure,
                    decision=last.get("decision"),
                )
                if not cls["needs_replan"]:
                    continue
                sig = (run.model_id, str(cls["error_type"]))
                if sig in tried_sigs:
                    continue
                targets.append((run, attempts, cls, sig))
            if not targets:
                break

            round_no = int(state.get("count") or 0) + 1
            for run, attempts, cls, sig in targets:
                name = run.model_name or run.model_id
                event = {
                    "round": round_no,
                    "model_id": run.model_id,
                    "model_name": name,
                    "error_type": cls["error_type"],
                    "error_label": replan.ERROR_LABELS.get(cls["error_type"], cls["error_type"]),
                    "reason": cls["reason"],
                    "evidence": str(cls.get("evidence") or "")[:600],
                    "status": "running",
                    "at": now_iso(),
                }
                event["adjustment"] = replan.build_adjustment(
                    error_type=cls["error_type"],
                    structure=structure,
                    profile=getattr(assessment, "profile", None),
                    validation=validations.get(run.model_id),
                )
                tried_sigs.add(sig)
                self._step_one(
                    db, exp_id, run, "generate_code", "running",
                    f"{name}：触发重新规划（第 {round_no}/{max_replans} 次）——{cls['reason']}"
                    f"｜新方案：{'、'.join(event['adjustment'].get('new_methods') or []) or '保持原方法'}"[:600],
                )
                db.commit()

                replan_block = replan.prompt_block(event, max_replans=max_replans)
                result = codegen_service.generate_for_run(
                    db,
                    run=run,
                    experiment=exp,
                    rules=rules,
                    files_profile=profiles,
                    rule_block=(assessment.code_block() + "\n\n" + replan_block) if assessment else replan_block,
                    context_block=self._context_block(db, exp, "codegen"),
                )
                if not result.ok:
                    event.update(status="failed", error=result.user_message()[:400])
                    state = replan.append_event(state, event)
                    exp.replan_json = state
                    db.commit()
                    continue

                new_index = len(attempts) + 1
                new_attempt = {
                    "index": new_index,
                    "code": result.code,
                    "status": "generated",
                    "generated_by": "replan",
                    "replan_round": round_no,
                    "replan_reason": cls["reason"],
                    "replan_changes": list(event["adjustment"].get("changes") or []),
                    "duration_ms": int(result.latency_ms or 0),
                    "generated_at": now_iso(),
                    "prompt_version": result.prompt_version,
                }
                attempts.append(new_attempt)
                run.attempts_json = copy.deepcopy(attempts)
                db.commit()
                record_service.sync_attempt(exp_id, run.model_id, new_attempt, model_name=run.model_name)

                result_exec = self._execute_attempt(
                    db, exp_id, run, attempts, result.code,
                    staged_files, timeout=timeout, mode=mode, assessment=assessment,
                )
                if result_exec.status in {executor.STATUS_INFRA_ERROR, executor.STATUS_DISABLED}:
                    infra_error = infra_error or result_exec.error
                    event.update(status="failed", error=(result_exec.error or "")[:400])
                    state = replan.append_event(state, event)
                    exp.replan_json = state
                    db.commit()
                    continue

                dec = (
                    self._decide_one(
                        db, exp, run, rules, data_files, attempts=attempts, assessment=assessment
                    )
                    if settings.decision_enabled
                    else None
                )

                # 重新规划后仍被 A10 判未完成：给一次 A11 机会（总额度仍受硬上限约束）
                if dec is not None and dec.ok and dec.decision == decision.DECISION_NEEDS_REVISION:
                    gate = repair_service.gate(attempts=attempts, decision=dec, max_retries=max_fix)
                    if gate.allow:
                        fix = repair_service.repair_for_run(
                            db,
                            run=run,
                            experiment=exp,
                            rules=rules,
                            attempt=attempts[-1],
                            decision=dec,
                            data_files=data_files,
                            attempt_no=len(attempts) + 1,
                            max_retries=max_fix,
                            rule_block=(
                                assessment.fix_block(
                                    error_code=assessment.classify_error(
                                        stderr=str(attempts[-1].get("stderr") or ""),
                                        error_text=str(attempts[-1].get("error") or ""),
                                        status=str(attempts[-1].get("status") or ""),
                                    ),
                                    violations=[
                                        c for c in (attempts[-1].get("rule_checks") or [])
                                        if str(c.get("status")) in {"failed", "partial"}
                                    ],
                                )
                                if assessment is not None else ""
                            ),
                            context_block=self._context_block(db, exp, "fix"),
                        )
                        if fix.repaired:
                            nxt = {
                                "index": len(attempts) + 1,
                                "code": fix.code,
                                "status": "generated",
                                "generated_by": "fix",
                                "fix_of_attempt": attempts[-1].get("index"),
                                "replan_round": round_no,
                                "duration_ms": int(fix.latency_ms or 0),
                                "generated_at": fix.created_at or now_iso(),
                                "prompt_version": fix.prompt_version,
                                "fix_explanation": fix.explanation,
                                "fix_changed_points": list(fix.changed_points),
                            }
                            attempts.append(nxt)
                            run.attempts_json = copy.deepcopy(attempts)
                            db.commit()
                            record_service.sync_attempt(exp_id, run.model_id, nxt, model_name=run.model_name)
                            result_exec = self._execute_attempt(
                                db, exp_id, run, attempts, fix.code,
                                staged_files, timeout=timeout, mode=mode, assessment=assessment,
                            )
                            if result_exec.status in {executor.STATUS_INFRA_ERROR, executor.STATUS_DISABLED}:
                                infra_error = infra_error or result_exec.error
                            dec = (
                                self._decide_one(
                                    db, exp, run, rules, data_files, attempts=attempts,
                                    assessment=assessment,
                                )
                                if settings.decision_enabled else None
                            )

                event.update(
                    status="succeeded" if run.status == "succeeded" else "failed",
                    exec_status=str(result_exec.status),
                    decision=(dec.decision if dec is not None and dec.ok else ""),
                    attempt_index=int((run.attempts_json or [{}])[-1].get("index") or 0),
                    finished_at=now_iso(),
                )
                state = replan.append_event(state, event)
                exp.replan_json = state
                db.commit()
                changed = True

        exp.replan_json = state
        db.commit()
        if changed:
            logger.info(
                "任务 %s 完成重新规划：%s", exp_id, replan.summary_line(state)
            )
        return changed, infra_error

    def _restore_success_baseline(self, run: ModelRun) -> None:
        """重新规划后若最后一次失败、但前面有真实成功，则把最终结果指回成功那次。"""
        attempts = list(run.attempts_json or [])
        if not attempts:
            return
        last = attempts[-1]
        if str(last.get("status")) == "success":
            return
        successes = [a for a in attempts if str(a.get("status")) == "success"]
        if not successes:
            return
        chosen = successes[-1]
        for a in attempts:
            a.pop("selected_for_final", None)
        chosen["selected_for_final"] = True
        run.attempts_json = attempts
        run.status = "succeeded"
        run.error = (
            f"重新规划后的最后一次执行失败（第 {last.get('index')} 次），"
            f"已回退到第 {chosen.get('index')} 次的真实成功结果；失败尝试完整保留"
        )

    def _finalize_correction(
        self, run: ModelRun, attempts: list, correction: dict, summary: dict[str, str]
    ) -> None:
        """把纠错结论写进最后一条 attempt，并生成本模型的一句话小结。"""
        name = run.model_name or run.model_id
        status = str(correction.get("status") or "")
        # 成功基线保护：Q016/Q028 都出现过“第 4 次已经成功，A10 仍要求改，
        # 第 5 次把索引/模型代码改坏”的情况。真实成功结果不能被一次失败的修复覆盖。
        # 这里不伪造成功：保留全部 attempts，只把最终选中的结果指回真实成功的那一次。
        successes = [a for a in attempts if str(a.get("status")) == "success"]
        last = attempts[-1] if attempts else {}
        if successes and str(last.get("status")) != "success":
            chosen = successes[-1]
            for a in attempts:
                a.pop("selected_for_final", None)
            chosen["selected_for_final"] = True
            correction["selected_attempt_index"] = chosen.get("index")
            correction["status"] = repair_service.CORRECTION_REGRESSION_ROLLBACK
            correction["reason"] = (
                f"最后一次修复执行失败（第 {last.get('index')} 次），"
                f"已回退到第 {chosen.get('index')} 次的真实成功结果；失败尝试完整保留在记录中"
            )
            run.status = "succeeded"
            run.error = correction["reason"]
            status = repair_service.CORRECTION_REGRESSION_ROLLBACK
        if status == repair_service.CORRECTION_REPAIRED:
            summary[run.model_id] = (
                f"第 {correction.get('retry_count')} 次自动修正后执行成功，A10 判断任务已完成"
                "（随后进入 A12 独立校验与 A13 最终答案输出）"
            )
        elif run.status == "succeeded":
            summary[run.model_id] = f"执行成功：{correction.get('reason') or '代码跑通'}"
        else:
            summary[run.model_id] = run.error or "执行失败"

        correction["run_status"] = run.status or ""
        correction["finished_at"] = now_iso()
        last = attempts[-1] if attempts else {}
        if last:
            last["correction"] = copy.deepcopy(correction)
        run.attempts_json = copy.deepcopy(attempts)  # 赋新对象，避免 SQLAlchemy 认为「没变化」而不写库
        if status in {repair_service.CORRECTION_MAX_RETRIES, repair_service.CORRECTION_CANNOT,
                      repair_service.CORRECTION_REPAIR_FAILED}:
            tail = f"自动纠错{ CORRECTION_LABELS.get(status, status) }：{correction.get('reason') or ''}"
            run.error = (run.error + "｜" + tail) if run.error else tail
        logger.info(
            "纠错结束 experiment=%s model=%s status=%s retries=%s/%s attempts=%s run_status=%s",
            run.experiment_id, run.model_id, status,
            correction.get("retry_count"), correction.get("max_retries"), len(attempts), run.status,
        )

    # ------------------------------------------------------------------
    # A12：独立结果校验（不调用模型、不改代码、不重跑）
    # ------------------------------------------------------------------
    def _validation_entries(self, files, planned_names: list[str] | None) -> list[dict]:
        """本次任务的数据文件 → 独立校验用的读取清单（原始名 + 服务器路径 + 执行时的真名）。"""
        entries: list[dict] = []
        plan = list(planned_names or [])
        index = 0
        for row in files:
            if row is None:
                continue
            try:
                path = file_service.absolute_path(row)
            except HTTPException as exc:
                index += 1
                logger.warning("A12 跳过不可读文件 %s：%s", getattr(row, "original_name", ""), exc.detail)
                continue
            entries.append(
                {
                    "name": row.original_name,
                    "path": str(path),
                    "ext": row.ext,
                    "staged_name": plan[index] if index < len(plan) else "",
                }
            )
            index += 1
        return entries

    def _validate_runs(
        self,
        db,
        exp: Experiment,
        runs,
        files,
        planned_names: list[str] | None = None,
        assessment=None,
    ) -> dict[str, dict]:
        """A12：对每个模型**最后一次真实执行**做独立校验。

        硬约束：
        - 先跑 A11 才有 A12：只校验 A11 结束后落库的 attempts，不再执行任何代码；
        - 每个模型只看自己的 attempts 与本次任务的数据，绝不串模型；
        - 校验器异常、数据读不出来、执行环境故障 → 明确记 unverifiable，绝不当成通过；
        - 校验结论（failed / unverifiable）会写进步骤与 A14，任务终态由 `_final_status` 按真实结果分档。
        """
        exp_id = exp.experiment_id

        if not settings.validation_enabled:
            self._step(
                db, exp_id, runs, "validate", "skipped",
                "独立结果校验已关闭（VALIDATION_ENABLED=false），本次只保留执行结果与模型判断",
            )
            return {}

        ctx = question_context.load_question_context(db, exp)
        entries = self._validation_entries(files, planned_names)
        # A14：校验报告要能追溯“当时用的是哪份数据”，这里算一次文件哈希
        data_hashes = [
            {"name": e["name"], "sha256": record_service.file_sha256(e["path"])[0]} for e in entries
        ]
        results: dict[str, dict] = {}

        for run in runs:
            if exp_svc.is_cancelled(db, exp_id):
                logger.info("任务 %s 在校验阶段被取消", exp_id)
                break
            name = run.model_name or run.model_id
            attempts = copy.deepcopy(run.attempts_json or [])
            attempt, index = validation.final_attempt(attempts)
            self._step_one(
                db, exp_id, run, "validate", "running",
                f"{name}：正在独立校验第 {index} 次执行结果（确定性规则，不调用模型）",
            )
            db.commit()

            try:
                # 规则 V2.0：把该模型最后一次执行的机器核对（7.5/8.3）与输出要素核对（9.2）
                # 一并交给 A12，作为确定性检查项参与最终结论（只增不减）
                rule_checks: list[dict] = list((attempt or {}).get("rule_checks") or [])
                if assessment is not None and attempt:
                    try:
                        rule_checks = rule_checks + assessment.output_checks(attempt)
                    except Exception:
                        logger.exception(
                            "规则输出要素核对异常 experiment=%s model=%s", exp_id, run.model_id
                        )
                report = validation.validate_run(
                    attempts=attempts,
                    question_text=ctx.text,
                    question_doc=ctx.doc,
                    data_entries=entries,
                    model_id=run.model_id,
                    model_name=run.model_name or "",
                    rule_checks=rule_checks,
                )
            except Exception as exc:  # noqa: BLE001 —— 校验器自己崩了才是“程序执行错误”
                logger.exception("独立校验执行异常 experiment=%s model=%s", exp_id, run.model_id)
                payload = {
                    "validation_status": "unverifiable",
                    "summary": f"校验程序执行出错：{type(exc).__name__}: {exc}",
                    "passed_count": 0, "failed_count": 0, "partial_count": 0, "unverifiable_count": 0,
                    "checks": [], "version": validation.VALIDATION_VERSION,
                    "duration_ms": 0, "attempt_index": index, "checked_at": now_iso(),
                    "model_id": run.model_id, "overall_score": None,
                }
                results[run.model_id] = payload
                self._step_one(
                    db, exp_id, run, "validate", "err",
                    f"{name}：独立校验程序执行出错，无法给出校验结论（{type(exc).__name__}）"[:600],
                )
                db.commit()
                continue
            payload = report.as_dict()
            results[run.model_id] = payload

            # 摘要写进最后一条 attempt（完整报告在 experiments.validation_json）
            if attempts:
                attempts[-1]["validation"] = {
                    "status": payload["validation_status"],
                    "summary": payload["summary"],
                    "version": payload["version"],
                    "checked_at": payload["checked_at"],
                    "attempt_index": payload["attempt_index"],
                    "passed_count": payload["passed_count"],
                    "failed_count": payload["failed_count"],
                    "partial_count": payload["partial_count"],
                    "unverifiable_count": payload["unverifiable_count"],
                }
                run.attempts_json = copy.deepcopy(attempts)  # 赋新对象，确保落库

            # A14：完整校验报告单独落库（按版本追加：重跑校验不会覆盖旧报告）
            final_code = str((attempt or {}).get("code") or "")
            record_service.record_validation(
                exp_id,
                run.model_id,
                payload,
                attempt_no=index,
                code_sha256=record_service.sha256_text(final_code),
                data_hashes=data_hashes,
                duration_ms=int(payload.get("duration_ms") or 0),
            )

            label = VALIDATION_LABELS.get(payload["validation_status"], payload["validation_status"])
            # 校验**跑完了**就算 done：failed/unverifiable 是“校验结论”，不是程序执行错误。
            # 只有校验器本身抛异常时才用 err（见上面的 try/except）。
            # P3（验收修复）：failed 时再区分「程序没跑通」与「跑通了但结果不对」。
            exec_status = str((attempt or {}).get("status") or "")
            if payload["validation_status"] == "failed" and exec_status and exec_status != "success":
                verdict = f"程序执行失败（exec_status={exec_status}），因此校验不通过"
            elif payload["validation_status"] == "failed":
                verdict = "校验未通过（程序已跑通，是计算结果/要求未达标）"
            else:
                verdict = f"校验{label}"
            self._step_one(
                db, exp_id, run, "validate", "done",
                f"{name}：{verdict}｜{payload['summary']}"[:600],
                duration_ms=int(payload.get("duration_ms") or 0),
            )
            db.commit()

        exp.validation_json = {
            "version": validation.VALIDATION_VERSION,
            "checked_at": now_iso(),
            "enabled": True,
            "question_sources": ctx.sources,
            "data_files": [e["name"] for e in entries],
            "models": results,
        }
        db.commit()
        exp_svc.emit_event(db, exp_id, "snapshot", exp_svc.build_snapshot(db, exp))
        return results

    def _attach_decision(self, run: ModelRun, dec, attempts: list) -> None:
        """把决策结果写进 attempts 最后一条（A11 以后每次尝试都会有自己的 decision）。"""
        last = attempts[-1]
        last["decision"] = dec.store_dict(
            exec_info={
                "attempt_index": last.get("index"),
                "exec_status": last.get("status"),
                "exit_code": last.get("exit_code"),
                "exec_duration_ms": last.get("exec_duration_ms"),
                "exec_mode": last.get("exec_mode"),
            }
        )
        last["decision_note"] = dec.user_message()
        # 决策耗时单独记，并把总耗时补齐（生成 + 执行 + 判断），不覆盖前两段
        last["decide_duration_ms"] = int(dec.latency_ms or 0)
        total = (
            int(last.get("generate_duration_ms") or 0)
            + int(last.get("exec_duration_ms") or 0)
            + int(dec.latency_ms or 0)
        )
        last["total_duration_ms"] = total
        run.attempts_json = copy.deepcopy(attempts)  # 赋新对象，避免 SQLAlchemy 认为「没变化」而不写库
        # A14：这次决策绑定到具体执行序号，能查到它是基于哪次真实执行做出的判断
        record_service.record_decision(
            run.experiment_id, run.model_id, int(last.get("index") or len(attempts)), dec
        )
        if total:
            run.duration_ms = total
        if not dec.ok:
            # 判断失败也要让用户看见：写进 run.error 的尾部，不覆盖执行阶段的错误
            tail = f"完成度判断失败：{dec.error_message}"
            run.error = (run.error + "｜" + tail) if run.error else tail

    def _close_steps_after_decision(
        self,
        db,
        exp_id: str,
        runs,
        final_status: str,
        outcome: dict | None = None,
    ) -> None:
        """收尾：把 A11~A14 之后的步骤按真实结果落定。

        不撒谎的地方：
        - `fix_code` 没被触发 → skipped，并写明"无需修正"；
        - 模型执行失败 → `finalize` skipped，并写明没有可输出的最终答案；
        - 模型执行成功 → `finalize` done，消息写真实产出（最终答案字符数/指标数）与
          A14 记录状态（record_state + experiment_id）。
        """
        rec_state = str((outcome or {}).get("record_state") or "")
        if rec_state:
            rec_tail = f"A14 运行记录已保存（{exp_id}，record_state={rec_state}）"
        else:
            rec_tail = "A14 运行记录状态未返回（记录写入失败或未执行，详见后端日志）"
        for run in runs:
            steps = copy.deepcopy(run.steps_json or [])
            name = run.model_name or run.model_id
            ok = run.status == "succeeded"
            for step in steps:
                if step.get("status") not in {"pending", "running"}:
                    continue
                key = step.get("key")
                if key == "finalize":
                    continue  # 下面统一按真实结果置状态
                if key == "fix_code":
                    step["status"] = "skipped"
                    step["message"] = (
                        "无需修正：执行成功且完成度判断未要求改代码"
                        if ok
                        else f"未进入修正：{run.error or '执行未成功'}"
                    )
                elif key == "validate":
                    step["status"] = "skipped"
                    step["message"] = "校验未执行：任务在进入独立校验前就已结束"
                else:
                    step["status"] = "skipped"
                    step["message"] = "前序步骤未完成，本步骤未执行"
                step["ended_at"] = now_iso()
            if ok:
                view = result_view.derive_final_output(list(run.attempts_json or []))
                answer = str(view.get("final_answer") or "")
                n_metrics = len(view.get("result_metrics") or [])
                if answer:
                    head = f"已输出最终答案（{len(answer)} 字，指标 {n_metrics} 项）"
                else:
                    head = "已收尾：本次执行没有 RESULT_JSON 结论，最终答案为空（不编造）"
                exp_svc.set_step(
                    steps, "finalize", "done",
                    f"{name}：{head}；{rec_tail}"[:600],
                )
            else:
                exp_svc.set_step(
                    steps, "finalize", "skipped",
                    f"{name}：任务终态 {final_status}，该模型没有可输出的最终答案"
                    f"（{run.error or '执行未成功'}）"[:600],
                )
            run.steps_json = steps
        db.commit()
        if runs:
            exp_svc.emit_event(
                db,
                exp_id,
                "step",
                {"step": {"key": "finalize", "label": exp_svc.STEP_LABELS.get("finalize", "finalize"),
                          "status": "done" if any(r.status == "succeeded" for r in runs) else "skipped",
                          "message": rec_tail}},
            )

    def _final_status(self, runs, validations: dict[str, dict], infra_error: str, exec_summary: dict) -> str:
        """任务终态：真实反映结果，不再一律 partial。

        - 有 infra_error → error（执行环境问题，不是代码逻辑）
        - 没有任何模型产出执行摘要 → failed
        - 没有模型执行成功 → failed
        - 全部模型执行成功且每个模型的独立校验都 passed → succeeded
        - 其余（部分模型失败 / 校验 partial / 校验 failed / 无法验证）→ partial
        """
        if infra_error:
            return "error"
        if not exec_summary or not runs:
            return "failed"
        ok_runs = [r for r in runs if r.status == "succeeded"]
        if not ok_runs:
            return "failed"
        if len(ok_runs) != len(runs):
            return "partial"
        statuses = []
        for run in ok_runs:
            rep = validations.get(run.model_id) or {}
            statuses.append(str(rep.get("validation_status") or ""))
        if statuses and all(s == "passed" for s in statuses):
            return "succeeded"
        return "partial"


runner = Runner()


def reset_stale_experiments() -> int:
    """服务启动时把上次未跑完的任务标为 error，避免永远停在 running。

    这是真实状态：这些任务确实没有执行完（进程已退出），不能假装成功。
    """
    count = 0
    with session_scope() as db:
        rows = db.scalars(
            select(Experiment).where(Experiment.status.in_(["queued", "running"]))
        ).all()
        for exp in rows:
            exp.status = "error"
            exp.error = "后端服务重启，任务已中断，请重新提交"
            exp.finished_at = now_iso()
            exp.record_state = "interrupted"  # A14：记录状态如实标为中断，不冒充成功
            count += 1
        db.commit()
    if count:
        # A14：收尾写一次输出（把中断前已经发生的步骤保留成可查询的记录）
        with session_scope() as db:
            ids = list(
                db.scalars(
                    select(Experiment.experiment_id).where(Experiment.record_state == "interrupted")
                ).all()
            )
        for exp_id in ids:
            record_service.finalize_experiment(exp_id, record_state="interrupted")
    return count


def executor_health() -> dict:
    return executor.self_test()

