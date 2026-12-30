"""安全工具：随机令牌、口令哈希（仅标准库，无需额外依赖）。"""

from __future__ import annotations

import hashlib
import hmac
import secrets

PBKDF2_ITERATIONS = 200_000
PBKDF2_ALGO = "pbkdf2_sha256"


def new_user_token() -> str:
    return "usr_" + secrets.token_urlsafe(32)


def new_admin_token() -> str:
    return "adm_" + secrets.token_urlsafe(32)


def new_ticket() -> str:
    return "tk_" + secrets.token_hex(8)


def new_file_id() -> str:
    return "file_" + secrets.token_hex(4)


def hash_password(password: str, *, iterations: int = PBKDF2_ITERATIONS) -> str:
    """返回 pbkdf2_sha256$迭代次数$salt$hash，可直接存数据库。"""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return f"{PBKDF2_ALGO}${iterations}${salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt, digest = stored.split("$", 3)
    except (ValueError, AttributeError):
        return False
    if algo != PBKDF2_ALGO:
        return False
    try:
        calc = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iterations))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(calc.hex(), digest)


def mask_token(token: str) -> str:
    """日志里不要打印完整令牌。"""
    if not token:
        return ""
    if len(token) <= 8:
        return "***"
    return token[:4] + "***" + token[-4:]
