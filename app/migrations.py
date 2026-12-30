"""A14 数据库非破坏迁移。

为什么需要它：项目原来的建库方式是 ``Base.metadata.create_all``，它只会**新建缺失的表**，
不会给已经存在的旧表补列（旧库里的 experiments / experiment_files / model_calls 就是这种情况）。
A14 需要在这三张旧表上补少量列，所以这里补一个最小的迁移层：

* 只做 ``ALTER TABLE ... ADD COLUMN``，**不删除列、不删除表、不重命名、不清空数据**；
* 每个版本执行一次，记录在 ``schema_migrations``，重复启动无副作用；
* 真要动结构之前，先把 SQLite 文件整体复制到 ``data/backups/``（失败可原样拷回）；
* 迁移失败抛 ``MigrationError`` 并打印明确信息，不会半途静默继续；
* 旧实验里原本就没保存的信息（例如历史环境快照）**不伪造补齐**，只在读取时标“未记录”。

用法：``app.main.init_db()`` 里 ``create_all`` 之后调用 ``run_migrations(engine)``。
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

log = logging.getLogger("a14.migrations")

# 版本号 → 说明。顺序执行；已执行过的跳过。
MIGRATIONS: list[tuple[str, str]] = [
    ("a14_001_columns", "A14：experiments / experiment_files / model_calls 补列（记录追溯）"),
    ("a14_002_backfill", "A14：把旧实验里已经存在的数据复制到可查询的记录表（只复制，不编造）"),
    ("a14_003_call_hash", "A14：为历史 model_calls 补提示词哈希"),
    ("a14_004_call_params", "验收修复 P2-4：model_calls 补 top_p / max_retries / params_json（实际调用参数）"),
    ("rules_v2_001_plan", "规则 V2.0 接入：experiments 补 rule_plan_json（识别/计划/数据质量/参数/终止快照）"),
    ("agent_core_001_state", "Agent 核心能力：experiments 补 context/clarify/replan/runtime 四个 JSON（可空，旧记录不受影响）"),
]

# 需要补的列：表名 → [(列名, SQLite 类型与默认值)]
NEW_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "experiments": [
        ("title", "VARCHAR(300) DEFAULT ''"),
        ("outcome_json", "JSON"),
        ("record_state", "VARCHAR(16) DEFAULT 'live'"),
        ("rule_plan_json", "JSON"),
        ("context_json", "JSON"),
        ("clarify_json", "JSON"),
        ("replan_json", "JSON"),
        ("runtime_json", "JSON"),
    ],
    "experiment_files": [
        ("sha256", "VARCHAR(64) DEFAULT ''"),
        ("stored_name", "VARCHAR(200) DEFAULT ''"),
        ("mime_type", "VARCHAR(120) DEFAULT ''"),
        ("uploaded_at", "VARCHAR(40) DEFAULT ''"),
        ("verify_status", "VARCHAR(20) DEFAULT 'unverified'"),
        ("verified_at", "VARCHAR(40)"),
        ("verified_sha256", "VARCHAR(64) DEFAULT ''"),
    ],
    "model_calls": [
        ("prompt_hash", "VARCHAR(64) DEFAULT ''"),
        ("prompt_chars", "INTEGER DEFAULT 0"),
        ("temperature", "FLOAT"),
        ("max_tokens", "INTEGER"),
        ("request_id", "VARCHAR(120) DEFAULT ''"),
        ("base_url", "VARCHAR(300) DEFAULT ''"),
        # 验收修复 P2-4
        ("top_p", "FLOAT"),
        ("max_retries", "INTEGER"),
        ("params_json", "JSON"),
    ],
}

# 会改表结构的迁移版本（执行前必须备份数据库）
_COLUMN_VERSIONS = {"a14_001_columns", "a14_004_call_params", "rules_v2_001_plan", "agent_core_001_state"}


class MigrationError(RuntimeError):
    """迁移失败。信息里会带版本号，方便人工处理/回滚。"""


def _sqlite_path(engine: Engine) -> Path | None:
    if not engine.url.get_backend_name().startswith("sqlite"):
        return None
    db = engine.url.database
    if not db or db == ":memory:":
        return None
    p = Path(db)
    return p if p.exists() else None


def _backup(engine: Engine, version: str) -> Path | None:
    src = _sqlite_path(engine)
    if src is None:
        return None
    dst_dir = src.parent / "backups"
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dst = dst_dir / f"{src.stem}-before-{version}-{stamp}{src.suffix}"
        shutil.copy2(src, dst)
        log.warning("A14 迁移前已备份数据库：%s", dst)
        return dst
    except OSError as exc:  # 备份失败时必须停手，不能带着未知状态改结构
        raise MigrationError(f"迁移 {version} 备份数据库失败：{exc}") from exc


def _applied(conn, version: str) -> bool:
    row = conn.execute(
        text("SELECT 1 FROM schema_migrations WHERE version = :v"), {"v": version}
    ).first()
    return row is not None


def _mark(conn, version: str, note: str) -> None:
    conn.execute(
        text(
            "INSERT INTO schema_migrations (version, applied_at, note) VALUES (:v, :t, :n) "
            "ON CONFLICT(version) DO NOTHING"
        ),
        {"v": version, "t": datetime.now().isoformat(timespec="seconds"), "n": note},
    )


def pending_columns(engine: Engine) -> dict[str, list[str]]:
    """返回每张表还缺哪些列（用于测试与启动日志）。"""
    insp = inspect(engine)
    tables = set(insp.get_table_names())
    out: dict[str, list[str]] = {}
    for table, cols in NEW_COLUMNS.items():
        if table not in tables:
            continue
        have = {c["name"] for c in insp.get_columns(table)}
        missing = [name for name, _ in cols if name not in have]
        if missing:
            out[table] = missing
    return out


def _add_columns(engine: Engine) -> None:
    insp = inspect(engine)
    tables = set(insp.get_table_names())
    with engine.begin() as conn:
        for table, cols in NEW_COLUMNS.items():
            if table not in tables:
                continue  # 新库由 create_all 直接建好，无需 ALTER
            have = {c["name"] for c in insp.get_columns(table)}
            for name, ddl in cols:
                if name in have:
                    continue
                conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {ddl}'))
                log.warning("A14 迁移：%s 增加列 %s", table, name)


def run_migrations(engine: Engine, *, backfill: bool = True) -> list[str]:
    """执行所有未应用的迁移，返回本次实际执行的版本列表。"""
    # schema_migrations 由 create_all 建好；万一没有（极端情况）就补建
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version VARCHAR(60) PRIMARY KEY, applied_at VARCHAR(40), note VARCHAR(400))"
            )
        )

    with engine.connect() as conn:
        done = {v for v, _ in MIGRATIONS if _applied(conn, v)}

    todo = [(v, n) for v, n in MIGRATIONS if v not in done]

    # 先补齐列再做其它迁移：迁移里的回填会走 ORM 查询（SELECT 包含模型全部列），
    # 若旧库还缺列、而迁移版本记录又不完整（例如手工恢复过的库），回填会直接失败。
    # 这里先幂等补列，保证后续步骤看到的就是当前模型的结构。
    if pending_columns(engine):
        _backup(engine, "columns")
        _add_columns(engine)

    if not todo:
        return []

    applied: list[str] = []
    for version, note in todo:
        try:
            if version in _COLUMN_VERSIONS:
                _add_columns(engine)
            elif version == "a14_002_backfill" and backfill:
                from app.services.record_service import backfill_legacy_records

                stats = backfill_legacy_records()
                log.warning("A14 回填旧实验：%s", stats)
            elif version == "a14_003_call_hash":
                from app.services.record_service import backfill_call_hash

                stats = backfill_call_hash()
                log.warning("A14 回填提示词哈希：%s", stats)
            with engine.begin() as conn:
                _mark(conn, version, note)
            applied.append(version)
        except Exception as exc:  # noqa: BLE001 —— 迁移失败必须显式暴露
            raise MigrationError(f"迁移 {version} 失败：{exc}") from exc
    return applied
