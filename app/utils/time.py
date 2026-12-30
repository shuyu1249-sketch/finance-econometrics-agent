"""时间工具：统一输出带时区的 ISO8601 字符串（前端 fmtTime 直接可解析）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def now() -> datetime:
    return datetime.now().astimezone()


def now_iso() -> str:
    return now().isoformat(timespec="seconds")


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone().isoformat(timespec="seconds")


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt


def days_later_iso(days: int) -> str:
    return (now() + timedelta(days=days)).isoformat(timespec="seconds")


def hours_later_iso(hours: int) -> str:
    return (now() + timedelta(hours=hours)).isoformat(timespec="seconds")


def seconds_later_iso(seconds: int) -> str:
    return (now() + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def is_expired(value: str | None) -> bool:
    dt = parse_iso(value)
    if dt is None:
        return True
    return dt <= datetime.now(timezone.utc).astimezone(dt.tzinfo)
