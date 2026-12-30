"""数据库表结构（SQLAlchemy ORM）。

表一览：
- users / user_tokens           普通用户（访客）与其会话令牌
- admin_users / admin_tokens    管理员账号与其令牌
- files                         上传文件的元数据（真实内容在 uploads/ 目录）
- experiments                   实验任务主表
- experiment_files              任务与文件的关联表（多对多）
- model_runs                    每个模型在一次任务中的执行记录
- experiment_events             SSE 事件日志（保证事件 id 稳定可重放）
- stream_tickets                一次性 SSE 连接票据
- model_configs                 模型目录（密钥不在此表，只在环境变量）
- model_calls                   在线大模型调用记录（第二阶段新增，不含密钥）
- rules / rule_versions         四类规则与版本历史
- eval_items                    评测题
- eval_tasks                    评测任务
- eval_results                  评测结果明细

A14 运行记录（全部是**新增表/新增字段**，不改旧表语义、不动旧数据）：
- prompt_templates              提示词模板版本仓库（类型 + 版本 + 内容哈希 + 全文）
- record_envs                   每次实验的运行环境快照（Python / 依赖 / 执行器模式）
- experiment_rule_snapshots     每次实验实际使用的规则文本与哈希
- record_attempts               每次代码执行（含代码、stdout/stderr、exit_code、哈希）
- record_decisions              A10 每次决策（对应到具体执行序号）
- record_repairs                A11 每次修复（修复前代码哈希 → 修复后完整代码）
- validation_records            A12 校验报告（按版本追加，不覆盖旧报告）
- experiment_outputs            最终输出（结论 / 指标 / 最终代码 / 最终日志，按版本追加）
- schema_migrations             迁移版本表（保证迁移可重复执行）
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    public_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120), default="访客")
    role: Mapped[str] = mapped_column(String(32), default="user")
    created_at: Mapped[str] = mapped_column(String(40))
    last_seen_at: Mapped[str | None] = mapped_column(String(40), nullable=True)

    tokens: Mapped[list["UserToken"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class UserToken(Base):
    __tablename__ = "user_tokens"

    token: Mapped[str] = mapped_column(String(120), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[str] = mapped_column(String(40))
    expires_at: Mapped[str] = mapped_column(String(40))
    last_used_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)

    user: Mapped[User] = relationship(back_populates="tokens")


class AdminUser(Base):
    __tablename__ = "admin_users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    public_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    name: Mapped[str] = mapped_column(String(120), default="管理员")
    role: Mapped[str] = mapped_column(String(32), default="admin")
    created_at: Mapped[str] = mapped_column(String(40))
    last_login_at: Mapped[str | None] = mapped_column(String(40), nullable=True)


class AdminToken(Base):
    __tablename__ = "admin_tokens"

    token: Mapped[str] = mapped_column(String(120), primary_key=True)
    admin_id: Mapped[int] = mapped_column(ForeignKey("admin_users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[str] = mapped_column(String(40))
    expires_at: Mapped[str] = mapped_column(String(40))
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)


class UploadedFile(Base):
    __tablename__ = "files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_id: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    owner_user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    owner_role: Mapped[str] = mapped_column(String(16), default="user")  # user / admin
    kind: Mapped[str] = mapped_column(String(16), default="data")  # question / data / eval
    original_name: Mapped[str] = mapped_column(String(200))
    stored_name: Mapped[str] = mapped_column(String(120))
    relative_path: Mapped[str] = mapped_column(String(400))
    ext: Mapped[str] = mapped_column(String(16))
    size: Mapped[int] = mapped_column(Integer, default=0)
    sha256: Mapped[str] = mapped_column(String(64), default="")
    rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cols: Mapped[int | None] = mapped_column(Integer, nullable=True)
    missing: Mapped[int | None] = mapped_column(Integer, nullable=True)
    columns_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    preview_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    sheet: Mapped[str | None] = mapped_column(String(120), nullable=True)
    encoding: Mapped[str | None] = mapped_column(String(40), nullable=True)
    text_preview: Mapped[str | None] = mapped_column(Text, nullable=True)
    pages: Mapped[int | None] = mapped_column(Integer, nullable=True)
    parse_note: Mapped[str | None] = mapped_column(String(400), nullable=True)
    created_at: Mapped[str] = mapped_column(String(40))
    deleted_at: Mapped[str | None] = mapped_column(String(40), nullable=True)

    owner: Mapped[User] = relationship()


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    owner_user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    question_text: Mapped[str] = mapped_column(Text, default="")
    question_file_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    question_file_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    models_json: Mapped[list] = mapped_column(JSON, default=list)
    options_json: Mapped[dict] = mapped_column(JSON, default=dict)
    rules_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    comparison_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    validation_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[str] = mapped_column(String(40), index=True)
    started_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    finished_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    event_seq: Mapped[int] = mapped_column(Integer, default=0)  # 事件序号计数器（避免每次聚合查询）
    # ---- A14 新增（迁移里 ALTER 补列，旧库自动升级，旧行给默认值） ----
    title: Mapped[str] = mapped_column(String(300), default="")
    outcome_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # live / final / interrupted：记录生命周期，用于识别“中断的实验”
    record_state: Mapped[str] = mapped_column(String(16), default="live")
    # ---- 规则 V2.0 接入（迁移 rules_v2_001 补列） ----
    # 任务识别 + 执行计划 + 数据质量 + 方法参数 + 终止说明的快照；
    # 旧库/旧记录为 NULL，读取方必须容忍缺失（不参与任何状态判定）
    rule_plan_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # ---- Agent 核心能力优化（迁移 agent_core_001 补列） ----
    # 长上下文索引/摘要（不存原文）、追问状态与回答、重新规划轨迹、运行监控快照。
    # 全部可空：旧记录为 NULL，读取方按“未记录”展示，不参与状态判定。
    context_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    clarify_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    replan_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    runtime_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    owner: Mapped[User] = relationship()
    files: Mapped[list["ExperimentFile"]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan"
    )
    runs: Mapped[list["ModelRun"]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan", order_by="ModelRun.id"
    )


class ExperimentFile(Base):
    __tablename__ = "experiment_files"
    __table_args__ = (UniqueConstraint("experiment_id", "file_id", "role", name="uq_exp_file_role"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), index=True
    )
    file_id: Mapped[str] = mapped_column(String(40), index=True)
    role: Mapped[str] = mapped_column(String(16), default="data")  # data / question
    name: Mapped[str] = mapped_column(String(200), default="")
    format: Mapped[str] = mapped_column(String(16), default="")
    size: Mapped[int] = mapped_column(Integer, default=0)
    rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cols: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # ---- A14 新增：文件追溯（哈希 / 存储名 / MIME / 校验结果） ----
    sha256: Mapped[str] = mapped_column(String(64), default="")
    stored_name: Mapped[str] = mapped_column(String(200), default="")
    mime_type: Mapped[str] = mapped_column(String(120), default="")
    uploaded_at: Mapped[str] = mapped_column(String(40), default="")
    verify_status: Mapped[str] = mapped_column(String(20), default="unverified")  # ok / mismatch / missing / unverified
    verified_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    verified_sha256: Mapped[str] = mapped_column(String(64), default="")

    experiment: Mapped[Experiment] = relationship(back_populates="files")


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[str] = mapped_column(String(60))
    model_name: Mapped[str] = mapped_column(String(120), default="")
    version: Mapped[str] = mapped_column(String(120), default="")
    provider: Mapped[str] = mapped_column(String(120), default="")
    status: Mapped[str] = mapped_column(String(20), default="queued")
    steps_json: Mapped[list] = mapped_column(JSON, default=list)
    attempts_json: Mapped[list] = mapped_column(JSON, default=list)
    answer: Mapped[str] = mapped_column(Text, default="")
    metrics_json: Mapped[list] = mapped_column(JSON, default=list)
    error: Mapped[str] = mapped_column(Text, default="")
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    started_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    finished_at: Mapped[str | None] = mapped_column(String(40), nullable=True)

    experiment: Mapped[Experiment] = relationship(back_populates="runs")


class ExperimentEvent(Base):
    __tablename__ = "experiment_events"
    __table_args__ = (
        UniqueConstraint("experiment_id", "seq", name="uq_event_seq"),
        Index("ix_event_exp_seq", "experiment_id", "seq"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(String(40), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    event: Mapped[str] = mapped_column(String(32))
    data_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[str] = mapped_column(String(40))


class StreamTicket(Base):
    __tablename__ = "stream_tickets"

    ticket: Mapped[str] = mapped_column(String(80), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(40), index=True)
    principal_type: Mapped[str] = mapped_column(String(16))  # user / admin
    principal_id: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[str] = mapped_column(String(40))
    expires_at: Mapped[str] = mapped_column(String(40))
    used_at: Mapped[str | None] = mapped_column(String(40), nullable=True)


class ModelConfig(Base):
    __tablename__ = "model_configs"

    id: Mapped[str] = mapped_column(String(60), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    version: Mapped[str] = mapped_column(String(120), default="")
    provider: Mapped[str] = mapped_column(String(120), default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    status: Mapped[str] = mapped_column(String(20), default="unknown")  # online/offline/unconfigured/unknown
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    note: Mapped[str] = mapped_column(String(400), default="")
    base_url: Mapped[str] = mapped_column(String(300), default="")
    sort: Mapped[int] = mapped_column(Integer, default=100)
    updated_at: Mapped[str] = mapped_column(String(40))


class ModelCall(Base):
    """一次在线大模型调用（第二阶段）。

    只做「留痕」：谁、用哪个模型、发出去的提示词、拿回来的原文、抽出的代码、
    用了多少 token、耗时多久、失败原因。**不存任何 API Key**（提示词与响应里也没有）。

    不放到 model_runs 里的原因：model_runs 是给前端看的执行记录（含 attempts），
    这里还要存完整提示词和原始响应，两者寿命、体积、可见性都不同；
    而且是**新增表**，不改任何已有表结构，老库 create_all 时会自动补建。
    """

    __tablename__ = "model_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(String(40), index=True)
    model_id: Mapped[str] = mapped_column(String(60), index=True)
    purpose: Mapped[str] = mapped_column(String(24), default="generate_code")
    attempt_no: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(16), default="error")  # ok / error
    provider: Mapped[str] = mapped_column(String(120), default="")
    api_model: Mapped[str] = mapped_column(String(120), default="")
    prompt_version: Mapped[str] = mapped_column(String(40), default="")
    prompt_text: Mapped[str] = mapped_column(Text, default="")
    code: Mapped[str] = mapped_column(Text, default="")
    raw_text: Mapped[str] = mapped_column(Text, default="")
    usage_json: Mapped[dict] = mapped_column(JSON, default=dict)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    finish_reason: Mapped[str] = mapped_column(String(40), default="")
    error_code: Mapped[str] = mapped_column(String(40), default="")
    error_message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[str] = mapped_column(String(40))
    # ---- A14 新增：可追溯的调用参数与提示词哈希（仍然不存任何密钥） ----
    prompt_hash: Mapped[str] = mapped_column(String(64), default="")
    prompt_chars: Mapped[int] = mapped_column(Integer, default=0)
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # ---- 验收修复 P2-4：该次调用**实际使用**的采样参数（None 表示旧记录没记） ----
    top_p: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_retries: Mapped[int | None] = mapped_column(Integer, nullable=True)
    params_json: Mapped[dict] = mapped_column(JSON, default=dict)
    request_id: Mapped[str] = mapped_column(String(120), default="")
    base_url: Mapped[str] = mapped_column(String(300), default="")  # 已脱敏：去掉 query 与 userinfo


class Rule(Base):
    __tablename__ = "rules"

    key: Mapped[str] = mapped_column(String(32), primary_key=True)  # answer / data / calc / verify
    name: Mapped[str] = mapped_column(String(120))
    version: Mapped[str] = mapped_column(String(40), default="v1")
    text: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[str] = mapped_column(String(40))


class RuleVersion(Base):
    __tablename__ = "rule_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(32), index=True)
    version: Mapped[str] = mapped_column(String(40))
    text: Mapped[str] = mapped_column(Text, default="")
    note: Mapped[str] = mapped_column(String(400), default="")
    by: Mapped[str] = mapped_column(String(120), default="admin")
    created_at: Mapped[str] = mapped_column(String(40))


class EvalItem(Base):
    __tablename__ = "eval_items"

    id: Mapped[str] = mapped_column(String(60), primary_key=True)
    question: Mapped[str] = mapped_column(Text, default="")
    category: Mapped[str] = mapped_column(String(120), default="")
    difficulty: Mapped[str] = mapped_column(String(60), default="")
    dataset: Mapped[str] = mapped_column(String(300), default="")
    file_id: Mapped[str] = mapped_column(String(400), default="")
    files_json: Mapped[list] = mapped_column(JSON, default=list)
    standard_answer: Mapped[str] = mapped_column(Text, default="")
    metrics_json: Mapped[list] = mapped_column(JSON, default=list)
    scoring: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[str] = mapped_column(String(40))
    updated_at: Mapped[str] = mapped_column(String(40))


class EvalTask(Base):
    __tablename__ = "eval_tasks"

    task_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    system: Mapped[str] = mapped_column(String(20), default="agent", index=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")
    total: Mapped[int] = mapped_column(Integer, default=0)
    done: Mapped[int] = mapped_column(Integer, default=0)
    failed: Mapped[int] = mapped_column(Integer, default=0)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str] = mapped_column(Text, default="")
    items_json: Mapped[list] = mapped_column(JSON, default=list)
    started_at: Mapped[str] = mapped_column(String(40))
    updated_at: Mapped[str | None] = mapped_column(String(40), nullable=True)
    finished_at: Mapped[str | None] = mapped_column(String(40), nullable=True)


class EvalResult(Base):
    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    system: Mapped[str] = mapped_column(String(20), index=True)
    task_id: Mapped[str] = mapped_column(String(40), index=True)
    item_id: Mapped[str] = mapped_column(String(60), default="")
    question: Mapped[str] = mapped_column(Text, default="")
    output: Mapped[str] = mapped_column(Text, default="")
    standard_answer: Mapped[str] = mapped_column(Text, default="")
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[str] = mapped_column(String(40))


# ==========================================================================
# A14 运行记录
# --------------------------------------------------------------------------
# 设计原则：
# 1. 只新增表 / 新增列，不改任何旧列含义，也不删除旧数据；
# 2. 需要筛选的字段（状态、模型、时间、哈希）落独立列，其余明细放 JSON；
# 3. 记录逐步写入（生成代码 / 每次执行 / 每次决策 / 每次修复 / 校验 / 收尾），
#    不等到任务结束才一次性写，进程中断也能留下已发生的步骤；
# 4. 同一实验 + 同一模型 + 同一序号 唯一，重复写入只更新同一行，不产生重复记录。
# ==========================================================================
class PromptTemplate(Base):
    """提示词模板版本仓库：以后能确认 codegen-v1 到底是哪段文字。"""

    __tablename__ = "prompt_templates"
    __table_args__ = (UniqueConstraint("prompt_type", "version", "sha256", name="uq_prompt_tpl"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prompt_type: Mapped[str] = mapped_column(String(32), index=True)  # generate_code / decide / fix_code
    version: Mapped[str] = mapped_column(String(60), index=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    chars: Mapped[int] = mapped_column(Integer, default=0)
    text: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[str] = mapped_column(String(40))


class RecordEnv(Base):
    """一次实验的运行环境快照（用于“能追溯当时环境”，不承诺完全复现）。"""

    __tablename__ = "record_envs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), unique=True, index=True
    )
    python_version: Mapped[str] = mapped_column(String(60), default="")
    platform: Mapped[str] = mapped_column(String(200), default="")
    executor_mode: Mapped[str] = mapped_column(String(20), default="")
    packages_json: Mapped[dict] = mapped_column(JSON, default=dict)
    settings_json: Mapped[dict] = mapped_column(JSON, default=dict)  # 已脱敏：不含任何密钥
    created_at: Mapped[str] = mapped_column(String(40))


class RuleSnapshot(Base):
    """本次实验实际加载的后台规则文本与哈希（之后规则改版也不影响旧记录）。"""

    __tablename__ = "experiment_rule_snapshots"
    __table_args__ = (UniqueConstraint("experiment_id", "rule_key", "version", name="uq_rule_snap"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), index=True
    )
    rule_key: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(120), default="")
    version: Mapped[str] = mapped_column(String(40), default="")
    text: Mapped[str] = mapped_column(Text, default="")
    text_sha256: Mapped[str] = mapped_column(String(64), default="")
    rule_updated_at: Mapped[str] = mapped_column(String(40), default="")
    created_at: Mapped[str] = mapped_column(String(40))


class RecordAttempt(Base):
    """一次代码执行（首次执行与每次重试各一行，永不覆盖别人的尝试）。"""

    __tablename__ = "record_attempts"
    __table_args__ = (
        UniqueConstraint("experiment_id", "model_id", "attempt_no", name="uq_record_attempt"),
        Index("ix_record_attempt_exp_model", "experiment_id", "model_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    attempt_id: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[str] = mapped_column(String(60), index=True)
    model_name: Mapped[str] = mapped_column(String(120), default="")
    attempt_no: Mapped[int] = mapped_column(Integer, default=1)
    code: Mapped[str] = mapped_column(Text, default="")
    code_sha256: Mapped[str] = mapped_column(String(64), default="")
    code_lines: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(20), default="generated", index=True)
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stdout: Mapped[str] = mapped_column(Text, default="")
    stderr: Mapped[str] = mapped_column(Text, default="")
    stdout_bytes: Mapped[int] = mapped_column(Integer, default=0)
    stderr_bytes: Mapped[int] = mapped_column(Integer, default=0)
    output_truncated: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str] = mapped_column(Text, default="")
    error_type: Mapped[str] = mapped_column(String(40), default="")
    exec_mode: Mapped[str] = mapped_column(String(20), default="")
    exec_files_json: Mapped[list] = mapped_column(JSON, default=list)
    generate_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    exec_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    generated_by: Mapped[str] = mapped_column(String(20), default="model")  # model / fix / backfill
    fix_json: Mapped[dict] = mapped_column(JSON, default=dict)
    origin: Mapped[str] = mapped_column(String(12), default="live")  # live / backfill
    created_at: Mapped[str] = mapped_column(String(40))
    updated_at: Mapped[str] = mapped_column(String(40))


class RecordDecision(Base):
    """A10 的一次决策，绑定到具体执行序号。"""

    __tablename__ = "record_decisions"
    __table_args__ = (UniqueConstraint("experiment_id", "model_id", "attempt_no", name="uq_record_decision"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[str] = mapped_column(String(60), index=True)
    attempt_no: Mapped[int] = mapped_column(Integer, default=1)
    decision: Mapped[str] = mapped_column(String(40), default="", index=True)
    ok: Mapped[bool] = mapped_column(Boolean, default=False)
    reason: Mapped[str] = mapped_column(Text, default="")
    evidence_json: Mapped[list] = mapped_column(JSON, default=list)
    missing_json: Mapped[list] = mapped_column(JSON, default=list)
    confidence: Mapped[str] = mapped_column(String(20), default="")
    call_status: Mapped[str] = mapped_column(String(20), default="")
    parse_status: Mapped[str] = mapped_column(String(20), default="")
    error_code: Mapped[str] = mapped_column(String(40), default="")
    error_message: Mapped[str] = mapped_column(Text, default="")
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    usage_json: Mapped[dict] = mapped_column(JSON, default=dict)
    prompt_version: Mapped[str] = mapped_column(String(60), default="")
    model_name: Mapped[str] = mapped_column(String(120), default="")
    api_model: Mapped[str] = mapped_column(String(120), default="")
    origin: Mapped[str] = mapped_column(String(12), default="live")
    decided_at: Mapped[str] = mapped_column(String(40))


class RecordRepair(Base):
    """A11 的一次修复：修复前代码哈希 → 修复后完整代码。"""

    __tablename__ = "record_repairs"
    __table_args__ = (UniqueConstraint("experiment_id", "model_id", "repair_no", name="uq_record_repair"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[str] = mapped_column(String(60), index=True)
    repair_no: Mapped[int] = mapped_column(Integer, default=1)
    base_attempt_no: Mapped[int] = mapped_column(Integer, default=1)
    result_attempt_no: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(30), default="")
    ok: Mapped[bool] = mapped_column(Boolean, default=False)
    error_code: Mapped[str] = mapped_column(String(40), default="")
    error_message: Mapped[str] = mapped_column(Text, default="")
    explanation: Mapped[str] = mapped_column(Text, default="")
    changed_json: Mapped[list] = mapped_column(JSON, default=list)
    unresolved_json: Mapped[list] = mapped_column(JSON, default=list)
    before_code_sha256: Mapped[str] = mapped_column(String(64), default="")
    after_code: Mapped[str] = mapped_column(Text, default="")
    after_code_sha256: Mapped[str] = mapped_column(String(64), default="")
    model_name: Mapped[str] = mapped_column(String(120), default="")
    prompt_version: Mapped[str] = mapped_column(String(60), default="")
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    usage_json: Mapped[dict] = mapped_column(JSON, default=dict)
    origin: Mapped[str] = mapped_column(String(12), default="live")
    created_at: Mapped[str] = mapped_column(String(40))


class ValidationRecord(Base):
    """A12 校验报告（每次校验追加一个版本，不覆盖旧报告）。"""

    __tablename__ = "validation_records"
    __table_args__ = (
        UniqueConstraint("experiment_id", "model_id", "version_no", name="uq_validation_version"),
        Index("ix_validation_exp_model", "experiment_id", "model_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[str] = mapped_column(String(60), index=True)
    version_no: Mapped[int] = mapped_column(Integer, default=1)
    validation_status: Mapped[str] = mapped_column(String(20), default="", index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    checks_json: Mapped[list] = mapped_column(JSON, default=list)
    passed_count: Mapped[int] = mapped_column(Integer, default=0)
    failed_count: Mapped[int] = mapped_column(Integer, default=0)
    partial_count: Mapped[int] = mapped_column(Integer, default=0)
    unverifiable_count: Mapped[int] = mapped_column(Integer, default=0)
    issues_json: Mapped[list] = mapped_column(JSON, default=list)
    warnings_json: Mapped[list] = mapped_column(JSON, default=list)
    rule_version: Mapped[str] = mapped_column(String(60), default="")
    rule_sha256: Mapped[str] = mapped_column(String(64), default="")
    code_sha256: Mapped[str] = mapped_column(String(64), default="")
    data_hashes_json: Mapped[list] = mapped_column(JSON, default=list)
    attempt_no: Mapped[int | None] = mapped_column(Integer, nullable=True)
    exec_status: Mapped[str] = mapped_column(String(20), default="")
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    origin: Mapped[str] = mapped_column(String(12), default="live")
    checked_at: Mapped[str] = mapped_column(String(40))


class ExperimentOutput(Base):
    """最终输出（按版本追加）：结论 / 指标 / 最终代码 / 最终日志，失败也保存已有部分。"""

    __tablename__ = "experiment_outputs"
    __table_args__ = (
        UniqueConstraint("experiment_id", "model_id", "version_no", name="uq_output_version"),
        Index("ix_output_exp_model", "experiment_id", "model_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), index=True
    )
    model_id: Mapped[str] = mapped_column(String(60), index=True)  # "" = 实验级汇总
    version_no: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(20), default="")
    outcome_code: Mapped[str] = mapped_column(String(30), default="")
    outcome_label: Mapped[str] = mapped_column(String(60), default="")
    answer: Mapped[str] = mapped_column(Text, default="")
    answer_source: Mapped[str] = mapped_column(String(30), default="")
    metrics_json: Mapped[list] = mapped_column(JSON, default=list)
    result_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    result_json_ok: Mapped[bool] = mapped_column(Boolean, default=False)
    result_json_error: Mapped[str] = mapped_column(String(400), default="")
    final_code: Mapped[str] = mapped_column(Text, default="")
    final_code_sha256: Mapped[str] = mapped_column(String(64), default="")
    final_attempt_no: Mapped[int | None] = mapped_column(Integer, nullable=True)
    final_stdout: Mapped[str] = mapped_column(Text, default="")
    final_stderr: Mapped[str] = mapped_column(Text, default="")
    sample_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str] = mapped_column(Text, default="")
    origin: Mapped[str] = mapped_column(String(12), default="live")
    created_at: Mapped[str] = mapped_column(String(40))


class SchemaMigration(Base):
    """迁移版本表：每个版本只执行一次，可重复启动。"""

    __tablename__ = "schema_migrations"

    version: Mapped[str] = mapped_column(String(60), primary_key=True)
    applied_at: Mapped[str] = mapped_column(String(40))
    note: Mapped[str] = mapped_column(String(400), default="")
