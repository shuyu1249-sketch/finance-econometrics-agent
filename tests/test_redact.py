r"""验收修复回归测试：P2-3 脱敏 / P2-2 执行器启动预检 / P3 语义区分。

不联网、不调模型、不执行模型代码；只验证：
  1. redact_secrets / redact_tree：ak- org- proj- ep- sk- Bearer 与 api_key= 都被替换，
     普通错误文本（429、Docker 未找到）保持可读；
  2. 运行时真实 Key 登记（register_secret）后即使没有前缀也能脱敏；
  3. record_service.sanitize_text 是"先脱敏再截断"（密钥被截成两半也必须先打码）；
  4. five 个写入口共用的 param_float / param_int 容错；
  5. executor.startup_precheck 三种启动情形（docker 不可用 / local 未授权 / local 已授权）；
  6. A12 校验摘要区分"程序执行失败"与"跑通了但结果不达标"。

运行：
    .\.venv\Scripts\python.exe tests\test_redact.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TMP = Path(tempfile.mkdtemp(prefix="fma_redact_"))
os.environ["DATABASE_URL"] = "sqlite:///" + (TMP / "app.db").as_posix()
os.environ["UPLOAD_DIR"] = str(TMP / "uploads")
os.environ["DATA_DIR"] = str(TMP / "data")
os.environ["LOG_LEVEL"] = "error"

from app.config import settings  # noqa: E402
from app.services import executor  # noqa: E402
from app.services import record_service  # noqa: E402
from app.services.llm.base import param_float, param_int  # noqa: E402
from app.services.validation import validator  # noqa: E402
from app.services.validation.models import Check, ValidationReport  # noqa: E402
from app.utils import redact  # noqa: E402

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, cond, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"  [OK] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name}" + (f" -> {detail}" if detail else ""))


# --------------------------------------------------------------------------
# 1. 文本脱敏
# --------------------------------------------------------------------------
def test_text_redaction() -> None:
    print("\n== 1. 文本脱敏（ak-/org-/proj-/ep-/sk-/Bearer/api_key=） ==")
    raw = (
        "HTTP 401 from provider: account ak-1a2b3c4d5e6f is invalid; "
        "org-9f8e7d6c5b4a not in good standing; proj-abc123def456 disabled; "
        "endpoint ep-20260101abc rejected; key sk-abcdef123456 leaked; "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig"
    )
    out = redact.redact_secrets(raw)
    for token in ("ak-1a2b3c4d5e6f", "org-9f8e7d6c5b4a", "proj-abc123def456",
                  "ep-20260101abc", "sk-abcdef123456", "eyJhbGciOiJIUzI1NiJ9"):
        check(f"1 {token[:12]}… 已被打码", token not in out, out[:160])
    check("1 保留了 HTTP 401 与错误原因", "HTTP 401" in out and "not in good standing" in out)
    check("1 前缀本身保留（便于看是哪类标识）", "ak-" in out and "org-" in out and "proj-" in out)
    check("1 Bearer 关键字保留", "Bearer" in out and "Bearer ******" in out)

    kv = 'api_key="sk-live-abcdef123456", access_token: tok_abcdef123456, authorization: Bearer abcdefghijklmnop'
    out2 = redact.redact_secrets(kv)
    check("1 api_key= 的值被打码", "sk-live-abcdef123456" not in out2, out2)
    check("1 access_token: 的值被打码", "tok_abcdef123456" not in out2, out2)
    check("1 authorization: 的值被打码", "abcdefghijklmnop" not in out2, out2)

    plain = "Docker 守护进程不可用：Cannot connect to the Docker daemon at unix:///var/run/docker.sock；429 rate limit, retry after 20s"
    check("1 普通错误信息原样可读（不是一律截断）", redact.redact_secrets(plain) == plain)

    already = "api_key = ******"
    check("1 二次脱敏不会破坏已打码文本", redact.redact_secrets(already) == already)

    tree = redact.redact_tree({"a": ["org-111111111111", {"err": "Bearer abcdefghijkl"}], "n": 3, "b": None})
    check("1 redact_tree 递归处理 dict/list/str",
          "org-111111111111" not in str(tree) and "abcdefghijkl" not in str(tree) and tree["n"] == 3)


def test_registered_secret() -> None:
    print("\n== 2. 运行时 Key 登记（无前缀也能脱敏） ==")
    key = "6f0d3c9a71b24e58ad0c9e71f3b64a20"
    redact.register_secret(key)
    out = redact.redact_secrets(f"provider said: invalid api key {key} (no prefix)")
    check("2 已登记的真实 Key 被替换", key not in out, out)
    check("2 该 Key 前后文字仍保留", "provider said" in out and "(no prefix)" in out)
    check("2 过短的字符串不会被登记（避免误伤）",
          (redact.register_secret("abc123") or True) and "abc123" not in redact.known_secrets())


def test_sanitize_text_order() -> None:
    print("\n== 3. sanitize_text 先脱敏再截断 ==")
    secret = "ak-0123456789abcdef0123456789abcdef"
    filler = "x" * 3000
    text = filler + " " + secret + " " + filler
    out, cut = record_service.sanitize_text(text, limit=400)
    check("3 超长文本被标记为截断", cut is True)
    check("3 截断后仍不包含完整密钥", secret not in out)
    check("3 截断后不残留密钥片段（先打码后切）",
          "ak-0123456789abc" not in out and "0123456789abcdef" not in out, out[:200])
    short, cut2 = record_service.sanitize_text(f"error {secret}", limit=4000)
    check("3 短文本不截断也脱敏", cut2 is False and secret not in short and "error" in short)


def test_param_helpers() -> None:
    print("\n== 4. 参数快照工具函数容错 ==")
    check("4 param_float 正常值", param_float("0.35") == 0.35)
    check("4 param_float None 用默认值", param_float(None, 0.2) == 0.2)
    check("4 param_float 非法值用默认值", param_float("abc", 0.2) == 0.2)
    check("4 param_int 正常值", param_int("4096") == 4096)
    check("4 param_int 非法值返回 None", param_int("x") is None)
    check("4 param_int 默认值", param_int("", 3) == 3)


# --------------------------------------------------------------------------
# 5. 执行器启动预检
# --------------------------------------------------------------------------
def test_executor_precheck() -> None:
    print("\n== 5. 执行器启动预检（P2-2） ==")
    old = (settings.executor_mode, settings.executor_allow_insecure_local, settings.executor_enabled,
           executor.docker_available, executor.resolve_mode)
    try:
        # 5.1 docker 模式 + Docker 不可用：必须报阻塞、给出修复方式、绝不提"自动降级"
        settings.executor_mode = "docker"
        settings.executor_enabled = True
        executor.docker_available = lambda: (False, "未找到 docker 命令（未安装 Docker Desktop 或未加入 PATH）")
        p = executor.startup_precheck(force=True)
        check("5 docker 不可用 → blocking=True", p["blocking"] is True and p["level"] == "error", str(p))
        check("5 docker 不可用 → 模式仍是 docker（没有偷偷降级）", p["mode"] == "docker")
        check("5 docker 不可用 → 提示包含 Docker Desktop / 构建镜像",
              "Docker Desktop" in p["message"] and "build-executor.bat" in p["message"])
        check("5 docker 不可用 → 明确说明不会自动降级", "不会自动降级" in p["message"])
        check("5 docker 不可用 → 给出两种安全差异说明", "docker 模式" in p["security"] and "local 模式" not in p["security"])

        # 5.2 docker 模式 + Docker 可用
        executor.docker_available = lambda: (True, "27.1.1")
        p = executor.startup_precheck(force=True)
        check("5 docker 可用 → 不阻塞", p["blocking"] is False and p["docker_available"] is True)
        check("5 docker 可用 → 提示写出 daemon 版本", "27.1.1" in p["message"])

        # 5.3 local 模式但没打开授权：执行会被拒绝
        settings.executor_mode = "local"
        settings.executor_allow_insecure_local = False
        p = executor.startup_precheck(force=True)
        check("5 local 未授权 → 阻塞且指向 insecure_local_disabled", p["blocking"] is True and "EXECUTOR_ALLOW_INSECURE_LOCAL" in p["message"])

        # 5.4 local 已授权：只警告，且必须写明"不是沙箱"
        settings.executor_allow_insecure_local = True
        p = executor.startup_precheck(force=True)
        check("5 local 已授权 → 不阻塞但为 warning", p["blocking"] is False and p["level"] == "warning")
        check("5 local 已授权 → 明说不是沙箱", "不是沙箱" in p["security"] and "审计钩子" in p["security"])

        # 5.5 执行器整体禁用
        settings.executor_enabled = False
        p = executor.startup_precheck(force=True)
        check("5 执行器禁用 → blocking 且说明原因", p["blocking"] is True and "EXECUTOR_ENABLED" in p["message"])
    finally:
        (settings.executor_mode, settings.executor_allow_insecure_local, settings.executor_enabled,
         executor.docker_available, executor.resolve_mode) = old
        executor.startup_precheck(force=True)


# --------------------------------------------------------------------------
# 6. A12 摘要区分"程序失败"与"结果不达标"
# --------------------------------------------------------------------------
def test_validation_summary_language() -> None:
    print("\n== 6. A12 摘要区分程序执行失败 / 结果不达标（P3） ==")
    r = ValidationReport(model_id="m", model_name="m", version="v", checked_at="t",
                         exec_status="failed", exit_code=1)
    r.add(Check(category="metric", name="均值", status="passed", expected="0.01", actual="0.01"))
    r.finalize()
    summary = validator._summary(r, type("R", (), {"family_labels": "描述统计"})(), "")
    check("6 程序失败 → 结论是不通过", r.validation_status == "failed")
    check("6 程序失败 → 摘要直说『程序执行未成功』", summary.startswith("程序执行未成功"), summary)
    check("6 程序失败 → 摘要强调不是算错", "不是『计算结果被算错』" in summary, summary)

    r2 = ValidationReport(model_id="m", model_name="m", version="v", checked_at="t",
                          exec_status="success", exit_code=0)
    r2.add(Check(category="metric", name="均值", status="failed", expected="0.01", actual="0.02", fatal=True))
    r2.finalize()
    summary2 = validator._summary(r2, type("R", (), {"family_labels": "描述统计"})(), "")
    check("6 结果不达标 → 摘要说独立校验未通过", r2.validation_status == "failed" and summary2.startswith("独立校验未通过"), summary2)
    check("6 两种情形措辞不同", summary != summary2)


def main() -> int:
    print("=" * 74)
    print("验收修复回归：P2-3 脱敏 / P2-2 启动预检 / P3 语义")
    print(f"临时目录：{TMP}")
    print("=" * 74)
    test_text_redaction()
    test_registered_secret()
    test_sanitize_text_order()
    test_param_helpers()
    test_executor_precheck()
    test_validation_summary_language()
    print("-" * 74)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        for name in FAILED:
            print("  失败：" + name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
