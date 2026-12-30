"""全局配置：全部来自 .env 或环境变量，代码里不出现任何密钥。

初学者提示：
- 这个文件只负责“读配置”，不写业务逻辑。
- 想改端口、数据库位置、上传大小上限，改 .env 即可，不用改代码。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ 目录（app/config.py 的上一级）
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------- 服务信息 ----------
    app_name: str = "金融计量分析多模型 Agent 后端"
    app_version: str = "0.9.2"
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = True

    # ---------- 存储 ----------
    # SQLite 数据库文件；相对路径以 backend/ 为基准
    database_url: str = ""
    upload_dir: str = ""
    static_dir: str = ""
    data_dir: str = ""

    # 单个文件大小上限（MB）。超过直接返回 413，不会落盘。
    max_upload_size_mb: int = 50

    # ---------- 身份与令牌 ----------
    admin_username: str = "admin"
    admin_password: str = "admin123456"
    user_token_ttl_days: int = 30
    admin_token_ttl_hours: int = 12
    stream_ticket_ttl_seconds: int = 60

    # ---------- 跨域 ----------
    # 逗号分隔；默认 * 表示允许任意来源（本地开发用）
    cors_origins: str = "*"

    # ---------- Python 执行器（A9） ----------
    executor_enabled: bool = True
    executor_timeout_seconds: int = 60
    # 执行模式：
    #   docker —— 默认且唯一安全的模式：模型生成的代码只在一次性容器里跑，
    #             --network none、只挂载本次任务工作目录、非 root、cap-drop ALL、资源受限；
    #   local  —— 本机子进程，**不是沙箱**，审计钩子只能提高门槛、不能作为安全边界。
    #             只有显式设置 EXECUTOR_ALLOW_INSECURE_LOCAL=true 且 mode=local 时才允许，
    #             用于无法安装 Docker 的开发调试环境。
    # 硬规则：选了 docker 但 Docker 不可用时直接返回 infra_error，绝不自动降级到 local。
    executor_mode: str = "docker"
    # 显式接受 local 模式的风险（默认 false：请求 local 会被拒绝并返回 infra_error）
    executor_allow_insecure_local: bool = False
    executor_docker_image: str = "fma-executor:py313"
    # 容器内运行代码的 uid:gid（镜像里内置的普通用户，默认 10001）
    executor_docker_user: str = "10001:10001"
    # 每次执行的工作目录根；留空 = backend/data/exec_work
    executor_work_dir: str = ""
    # local 模式是否启用审计钩子（阻断越界读写、联网、起子进程）
    executor_local_guard: bool = True
    # stdout / stderr 各自最多回传多少 KB（超出截断，明确标注）
    executor_max_output_kb: int = 64
    # 执行完是否保留工作目录（排查用；默认 False = 清理）
    executor_keep_artifacts: bool = False
    # docker 模式的资源限制
    executor_memory_mb: int = 1024
    executor_cpus: float = 1.0
    executor_pids_limit: int = 128

    # ---------- 后台执行 ----------
    # 同时执行的任务数（本阶段任务会在“未配置模型”处停止，不会真的跑分析）
    worker_threads: int = 2
    # 后台轮询待执行任务的间隔（秒）
    worker_poll_seconds: float = 1.0

    # ---------- 模型服务（密钥只从环境变量读取，不进数据库、不进前端） ----------
    doubao_api_key: str = ""
    doubao_base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    kimi_api_key: str = ""
    kimi_base_url: str = "https://api.moonshot.cn/v1"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    qwen_api_key: str = ""
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # ---------- 大模型调用（第二阶段新增，全部可选、留空即用默认值） ----------
    # 真正传给 API 的 model 参数。注意 DOUBAO_MODEL 必须是 Ark 控制台里的
    # 推理接入点 ID（ep- 开头）或具体模型 ID，填“Doubao-pro”这类展示名会 400。
    doubao_model: str = ""
    kimi_model: str = "moonshot-v1-8k"
    deepseek_model: str = "deepseek-chat"
    qwen_model: str = "qwen-max"

    # 单次调用读超时（代码生成输出较长，60 秒偏紧）
    llm_timeout_seconds: int = 90
    # 仅“传输层”重试次数（429 / 5xx / 超时 / 网络不可达），与代码纠错重试无关
    llm_max_retries: int = 2
    llm_retry_backoff_seconds: float = 1.5
    llm_temperature: float = 0.2
    # 通用模型调用的输出上限。代码生成单独用 codegen_max_tokens：
    # 4096 在 30 题实测中把 Q010/Q028/Q030 的脚本截断在未闭合语法处，
    # 因此代码生成给到 8192，决策/普通调用仍沿用本值。
    llm_max_tokens: int = 4096
    codegen_max_tokens: int = 8192

    # 仅测试用：启用假适配器（不联网、不消耗额度）。生产环境必须保持 false。
    llm_fake: bool = False
    # 假适配器行为：ok / auth / rate_limit / timeout / bad_response / no_code
    llm_fake_mode: str = "ok"
    # 假适配器对“决策请求”的行为：completed / needs_revision / bad_json / missing_field / empty / fail
    llm_fake_decision: str = "completed"

    # ---------- 决策循环（第十阶段 A10，全部可选、留空即用默认值） ----------
    # 关闭后执行完代码就停在 A9 的状态（决策步骤如实标为 skipped），不会假装判断过。
    decision_enabled: bool = True
    # 决策调用是“读日志 → 吐一小段 JSON”，超时与输出预算都比代码生成小得多
    decision_timeout_seconds: int = 60
    decision_max_tokens: int = 1200
    decision_temperature: float = 0.0
    # 决策请求的传输层重试次数（默认 0）：一次“读日志出 JSON”的判断，
    # 失败就如实记 error，不值得把 60s 超时叠加成几分钟。
    decision_max_retries: int = 0

    # ---------- 自动纠错（A11） ----------
    # 关闭后：A10 判 needs_revision 也只记录，不改代码、不重跑（退回 A10 的行为）。
    fix_enabled: bool = True
    # 最大重试次数（初次执行不计入）。代码里还有一层硬上限 HARD_MAX_RETRIES=3，
    # 请求里的 options.max_retries 只能在这个范围内**调小**，不能调大。
    fix_max_retries: int = 3

    # ---------- Agent 核心能力优化（长上下文 / 追问 / 重规划 / 监控） ----------
    # 长上下文：超过阈值才分块，短文本行为与原来完全一致
    long_context_enabled: bool = True
    long_context_threshold: int = 4000
    long_context_chunk_chars: int = 1200
    context_codegen_budget: int = 2600
    context_decision_budget: int = 2200
    context_fix_budget: int = 2200
    context_validate_budget: int = 2400
    # 主动追问：同一任务最多追问几轮（超过后按规则默认口径继续并声明）
    clarify_enabled: bool = True
    clarify_max_rounds: int = 2
    # 重新规划：A11 之后仍失败时最多重新规划几次
    replan_enabled: bool = True
    replan_max: int = 2
    # 运行监控：只做提示，不自动换模型、不降级执行器
    monitor_enabled: bool = True
    monitor_slow_ms: int = 20000
    monitor_token_warn: int = 12000
    # 修复请求的输出较长（一整段脚本），超时与 token 预算比决策大
    fix_timeout_seconds: int = 120
    # 修复请求的输出较长（一整段脚本 + JSON 包装），token 预算比决策大得多：
    # 4k 曾导致完整脚本被截断（finish_reason=length），这里给到 8192
    fix_max_tokens: int = 8192
    fix_temperature: float = 0.2
    # 修复请求的传输层重试次数（默认 0）：修不好就如实记录，不叠加多次等待
    fix_llm_max_retries: int = 0

    # ---------- 独立结果校验（A12） ----------
    # 关闭后：A11 结束直接收尾，validate 步骤如实标 skipped，validation_json 不写。
    validation_enabled: bool = True
    # 独立校验最多读多少行、单个文件最大多少 MB（防止大文件拖死后端）
    validation_max_rows: int = 200000
    validation_max_file_mb: int = 64
    # 数值比较容差：按指标类型分开，不共用一个数
    validation_coef_rel_tol: float = 0.01   # 回归系数/alpha/beta
    validation_coef_abs_tol: float = 1e-4   # 系数绝对兜底（收益率量级约 1 个基点）
    validation_stat_rel_tol: float = 0.05   # t / F 统计量
    validation_p_abs_tol: float = 0.01       # p 值
    validation_fit_abs_tol: float = 0.01     # R² / 调整 R²
    validation_desc_rel_tol: float = 0.01    # 均值/标准差等
    validation_risk_rel_tol: float = 0.05    # 年化收益/波动/夏普

    # ---------------- 派生路径 ----------------
    @property
    def base_dir(self) -> Path:
        return BASE_DIR

    @property
    def upload_path(self) -> Path:
        raw = self.upload_dir.strip()
        p = Path(raw) if raw else BASE_DIR / "uploads"
        return p if p.is_absolute() else (BASE_DIR / p)

    @property
    def static_path(self) -> Path:
        raw = self.static_dir.strip()
        p = Path(raw) if raw else BASE_DIR / "static"
        return p if p.is_absolute() else (BASE_DIR / p)

    @property
    def data_path(self) -> Path:
        raw = self.data_dir.strip()
        p = Path(raw) if raw else BASE_DIR / "data"
        return p if p.is_absolute() else (BASE_DIR / p)

    @property
    def executor_work_path(self) -> Path:
        """执行器工作目录根；每次执行在其下建独立子目录，执行完删除。"""
        raw = self.executor_work_dir.strip()
        p = Path(raw) if raw else BASE_DIR / "data" / "exec_work"
        return p if p.is_absolute() else (BASE_DIR / p)

    @property
    def sqlalchemy_url(self) -> str:
        """未显式配置时，数据库放在 backend/data/app.db。"""
        if self.database_url.strip():
            return self.database_url.strip()
        db_file = self.data_path / "app.db"
        return "sqlite:///" + db_file.as_posix()

    @property
    def max_upload_bytes(self) -> int:
        return max(1, self.max_upload_size_mb) * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        raw = (self.cors_origins or "*").strip()
        if raw == "*":
            return ["*"]
        return [x.strip() for x in raw.split(",") if x.strip()]

    def model_api_key(self, model_id: str) -> str:
        return (getattr(self, f"{model_id}_api_key", "") or "").strip()

    def model_base_url(self, model_id: str) -> str:
        return (getattr(self, f"{model_id}_base_url", "") or "").strip()

    def model_api_name(self, model_id: str) -> str:
        """环境变量里配置的 API 模型名；留空由适配器内置默认值兜底。"""
        return (getattr(self, f"{model_id}_model", "") or "").strip()

    @property
    def is_sqlite(self) -> bool:
        return self.sqlalchemy_url.startswith("sqlite")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
