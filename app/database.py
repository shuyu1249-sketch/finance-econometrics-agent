"""数据库连接与会话管理（SQLAlchemy 2.x + SQLite）。

设计要点：
- SQLite 文件持久保存，服务重启后数据仍在；
- 每个请求一个 Session（依赖注入 get_db），后台线程用 session_scope() 自己开；
- 打开外键约束与 WAL 模式，避免并发写互相阻塞。
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


engine: Engine = create_engine(
    settings.sqlalchemy_url,
    connect_args={"check_same_thread": False, "timeout": 15} if settings.is_sqlite else {},
    pool_pre_ping=True,
    future=True,
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


@event.listens_for(engine, "connect")
def _sqlite_pragmas(dbapi_connection, connection_record):  # pragma: no cover - 取决于数据库
    if not settings.is_sqlite:
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
    finally:
        cursor.close()


def get_db() -> Iterator[Session]:
    """FastAPI 依赖：请求结束后自动关闭会话。"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """后台线程用：自动提交 / 回滚 / 关闭。"""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """建目录 + 建表 + A14 非破坏迁移。已存在的表不会被清空，数据不会丢。"""
    settings.data_path.mkdir(parents=True, exist_ok=True)
    settings.upload_path.mkdir(parents=True, exist_ok=True)

    # 必须先 import models，让 Base 知道有哪些表
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)

    # create_all 只建缺失的表，不会给旧表补列；A14 需要给三张旧表加少量列，
    # 由 migrations 做（幂等、只 ADD COLUMN、动结构前先备份、失败抛错不静默）。
    try:
        from app.migrations import run_migrations

        applied = run_migrations(engine)
        if applied:
            logger.warning("已执行数据库迁移：%s", ", ".join(applied))
    except Exception:
        logger.exception("数据库迁移失败，请查看 data/backups 下的备份并人工处理")
        raise

    logger.info("数据库已就绪：%s", settings.sqlalchemy_url)


def check_database() -> bool:
    """健康检查用：真实执行一次 SELECT 1。"""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:  # pragma: no cover
        logger.warning("数据库连接检查失败：%s", exc)
        return False
