r"""A14 运行记录（record_service）的服务层测试：真实 SQLite + 真实文件系统。

不联网、不调模型、不执行代码；只验证“记录写入 / 读取 / 校验 / 迁移回填”这些
持久化逻辑本身。数据库用临时目录里的独立 app.db，绝不碰正式 data/app.db。

覆盖：
  1. 哈希 / 路径脱敏 / 超长文本截断
  2. 实验基本信息（标题派生、环境快照、提示词模板仓库幂等）
  3. 规则快照（按版本冻结，规则改版不改旧记录）
  4. 执行记录（generated → executed 就地补齐、已执行记录不被空值覆盖、多模型不串位）
  5. A10 决策（同一执行序号更新同一行，不同序号各自成行）
  6. A11 修复（修复链保留前后代码哈希、失败不覆盖已存代码）
  7. A12 校验（每次追加版本，不覆盖旧报告）
  8. 最终输出（同内容更新、内容变化追加版本、实验级汇总行）
  9. build_record 结构完整性 + 导出不含密钥 + 不暴露绝对路径
 10. 文件完整性校验 ok / mismatch / missing
 11. 多模型 list_summary（mixed 不假装统一）
 12. 旧数据回填幂等
 13. 中断标记
 14. 并发写入不串位
 15. _safe 兜底（记录失败不抛给调用方）

运行：
    .\.venv\Scripts\python.exe tests\test_record_service.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 必须在导入 app.* 之前设置，保证 engine / 目录都指向临时位置
TMP = Path(tempfile.mkdtemp(prefix="fma_a14_svc_"))
os.environ["DATABASE_URL"] = "sqlite:///" + (TMP / "app.db").as_posix()
os.environ["UPLOAD_DIR"] = str(TMP / "uploads")
os.environ["DATA_DIR"] = str(TMP / "data")
os.environ["LLM_FAKE"] = "false"
os.environ["EXECUTOR_MODE"] = "local"
os.environ["LOG_LEVEL"] = "error"

from sqlalchemy import func, select  # noqa: E402

from app import models  # noqa: E402
from app import database  # noqa: E402
from app.config import settings  # noqa: E402
from app.database import init_db, session_scope  # noqa: E402
from app.seed import seed_all  # noqa: E402
from app.services import record_service  # noqa: E402
from app.utils.time import now_iso  # noqa: E402

PASSED: list[str] = []
FAILED: list[str] = []

_TEST_ENGINE = None
_TEST_SESSION = None


@contextmanager
def _test_session_scope():
    db = _TEST_SESSION()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

SECRET = "sk-a14-secret-should-never-be-stored"


def check(name: str, cond, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"  [OK] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name}" + (f" -> {detail}" if detail else ""))


# --------------------------------------------------------------------------
# 建数据
# --------------------------------------------------------------------------
CSV_BYTES = b"date,stock_ret,mkt_ret,rf\n2019-01-01,0.01,0.008,0.002\n2019-02-01,0.02,0.015,0.002\n"


def make_file(user_id: int, name: str = "capm_monthly.csv") -> tuple[str, Path]:
    upload_root = TMP / "uploads"
    upload_root.mkdir(parents=True, exist_ok=True)
    stored = "20261221-" + hashlib.sha256(name.encode()).hexdigest()[:10] + ".csv"
    path = upload_root / stored
    path.write_bytes(CSV_BYTES)
    digest = hashlib.sha256(CSV_BYTES).hexdigest()
    file_id = "f" + hashlib.md5(name.encode()).hexdigest()[:12]
    with session_scope() as db:
        db.add(
            models.UploadedFile(
                file_id=file_id,
                owner_user_id=user_id,
                owner_role="user",
                kind="data",
                original_name=name,
                stored_name=stored,
                relative_path=stored,
                ext="csv",
                size=len(CSV_BYTES),
                sha256=digest,
                rows=2,
                cols=4,
                columns_json=["date", "stock_ret", "mkt_ret", "rf"],
                preview_json={},
                created_at=now_iso(),
            )
        )
    return file_id, path


def make_experiment(user_id: int, *, exp_id: str, question: str, models_list: list[str],
                    file_id: str = "", status: str = "running") -> str:
    with session_scope() as db:
        db.add(
            models.Experiment(
                experiment_id=exp_id,
                owner_user_id=user_id,
                status=status,
                question_text=question,
                question_file_id=None,
                models_json=models_list,
                options_json={"max_retries": 3},
                created_at=now_iso(),
                started_at=now_iso() if status != "queued" else None,
                title="",
                record_state="live",
            )
        )
        if file_id:
            db.add(
                models.ExperimentFile(
                    experiment_id=exp_id, file_id=file_id, role="data",
                    name="capm_monthly.csv", format="csv", size=len(CSV_BYTES),
                    rows=2, cols=4,
                )
            )
    return exp_id


def attempt(code: str, index: int, *, status="success", stdout="", stderr="", exit_code=0, by="model", **kw):
    row = {
        "index": index, "code": code, "status": status, "exit_code": exit_code,
        "stdout": stdout, "stderr": stderr, "exec_mode": "local",
        "generated_by": by, "exec_duration_ms": 900, "generate_duration_ms": 1500,
    }
    row.update(kw)
    return row


def build_fixture() -> dict:
    init_db()
    with session_scope() as db:
        seed_all(db)
        user = models.User(public_id="u_a14", name="测试用户 A", role="user", created_at=now_iso())
        user_b = models.User(public_id="u_a14_b", name="测试用户 B", role="user", created_at=now_iso())
        db.add(user)
        db.add(user_b)
        db.commit()
        uid, uid_b = user.id, user_b.id

    file_id, file_path = make_file(uid)
    exp_id = make_experiment(uid, exp_id="expA14SVC001", question="用 capm_monthly.csv 估计 CAPM 的 beta 并给出 t 检验。\n第二行说明：月度数据。",
                             models_list=["deepseek", "qwen"], file_id=file_id)
    exp_b = make_experiment(uid_b, exp_id="expA14SVC002", question="另一个用户的实验题目。",
                            models_list=["deepseek"])
    return {"uid": uid, "uid_b": uid_b, "file_id": file_id, "file_path": file_path,
            "exp": exp_id, "exp_b": exp_b}


@pytest.fixture(scope="module", autouse=True)
def _isolated_runtime():
    """在完整 pytest 套件中也强制使用本模块自己的临时库和上传目录。

    只在模块导入时设置环境变量不够：其他测试若先导入 app，database.engine
    已经绑定正式库，本模块会读到旧模板和旧文件，出现“模板 6 条”“文件 missing”
    这类假失败。这里显式替换 database.engine、record_service.session_scope
    和 settings 的存储路径，测试结束后完整还原。
    """
    global _TEST_ENGINE, _TEST_SESSION, session_scope
    old_engine = database.engine
    old_scope = record_service.session_scope
    old_upload_dir = settings.upload_dir
    old_data_dir = settings.data_dir
    old_module_scope = session_scope

    _TEST_ENGINE = create_engine(
        "sqlite:///" + (TMP / "app.db").as_posix(),
        connect_args={"check_same_thread": False, "timeout": 15},
        pool_pre_ping=True,
        future=True,
    )
    _TEST_SESSION = sessionmaker(bind=_TEST_ENGINE, autocommit=False, autoflush=False,
                                 expire_on_commit=False)
    database.Base.metadata.create_all(bind=_TEST_ENGINE)

    database.engine = _TEST_ENGINE
    record_service.session_scope = _test_session_scope
    session_scope = _test_session_scope
    settings.upload_dir = str(TMP / "uploads")
    settings.data_dir = str(TMP / "data")
    (TMP / "uploads").mkdir(parents=True, exist_ok=True)
    (TMP / "data").mkdir(parents=True, exist_ok=True)

    yield

    database.engine = old_engine
    record_service.session_scope = old_scope
    session_scope = old_module_scope
    settings.upload_dir = old_upload_dir
    settings.data_dir = old_data_dir
    _TEST_ENGINE.dispose()


@pytest.fixture(scope="module")
def fx(_isolated_runtime) -> dict:
    """把脚本式 fixture 注册为 pytest 夹具。

    该文件原先只在 `main()` 中调用 `build_fixture()`，pytest 收集到
    `test_experiment_start(fx)` 等函数时找不到 `fx`，因此产生 15 个
    fixture 错误。这里不改变建数据逻辑，只把同一份 fixture 暴露给 pytest。
    """
    return build_fixture()


@pytest.fixture(autouse=True)
def _assert_no_new_check_failure():
    """把 check() 的失败转成真实的测试失败。

    原文件用全局 PASSED/FAILED 记录断言，pytest 即使 check 失败也会把用例
    判为通过。这里在每个用例结束后检查新增失败项，不删除、不跳过任何断言。
    """
    before = len(FAILED)
    yield
    new_failures = FAILED[before:]
    assert not new_failures, '检查项失败：' + '；'.join(new_failures)


# --------------------------------------------------------------------------
# 1. 哈希 / 脱敏 / 截断
# --------------------------------------------------------------------------
def test_primitives() -> None:
    print("\n== 1. 哈希 / 脱敏 / 截断 ==")
    check("1 sha256_text 与 hashlib 一致", record_service.sha256_text("abc") == hashlib.sha256(b"abc").hexdigest())
    check("1 sha256_bytes 与 hashlib 一致", record_service.sha256_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest())
    digest, err = record_service.file_sha256(TMP / "no_such_file.csv")
    check("1 文件不存在时返回空哈希 + 原因", digest == "" and err != "", err)
    url = "https://user:pw@api.deepseek.com/v1/chat/completions?api_key=" + SECRET + "#frag"
    check("1 服务地址脱敏去掉 userinfo/query/fragment",
          record_service.sanitize_url(url) == "https://api.deepseek.com/v1/chat/completions",
          record_service.sanitize_url(url))
    check("1 非法地址脱敏返回空串", record_service.sanitize_url("not a url") == "")
    short, cut = record_service.sanitize_text("hello")
    check("1 短文本不截断", short == "hello" and cut is False)
    long_text = "x" * (record_service.MAX_LOG_CHARS + 5000)
    clipped, cut2 = record_service.sanitize_text(long_text)
    check("1 超长文本被中段省略并标记", cut2 is True and len(clipped) < len(long_text) and "中间省略" in clipped)


# --------------------------------------------------------------------------
# 2. 实验基本信息 + 提示词模板
# --------------------------------------------------------------------------
def test_experiment_start(fx: dict) -> None:
    print("\n== 2. 实验基本信息 / 环境快照 / 提示词模板 ==")
    exp_id = fx["exp"]
    record_service.record_experiment_start(exp_id)
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        env = db.scalar(select(models.RecordEnv).where(models.RecordEnv.experiment_id == exp_id))
        tpl_count = db.scalar(select(func.count()).select_from(models.PromptTemplate))
        check("2 标题从原始题目第一行派生", exp.title.startswith("用 capm_monthly.csv"), exp.title)
        check("2 环境快照已写（Python 版本）", bool(env and env.python_version), str(env and env.python_version))
        check("2 环境快照记录 pandas 版本", bool(env and (env.packages_json or {}).get("pandas")),
              str(env and env.packages_json))
        check("2 环境参数不含 data_dir 绝对路径",
              env is not None and "/" not in str((env.settings_json or {}).get("data_dir", "")),
              str(env and (env.settings_json or {}).get("data_dir")))
        check("2 三套提示词模板已入仓库", tpl_count == 3, str(tpl_count))
        check("2 环境快照不包含密钥", SECRET not in json.dumps(env.settings_json if env else {}, ensure_ascii=False))
    record_service.record_experiment_start(exp_id)
    with session_scope() as db:
        tpl_count2 = db.scalar(select(func.count()).select_from(models.PromptTemplate))
        env_count = db.scalar(select(func.count()).select_from(models.RecordEnv))
    check("2 重复调用不重复写模板（幂等）", tpl_count2 == 3, str(tpl_count2))
    check("2 重复调用不重复写环境快照", env_count == 1, str(env_count))


# --------------------------------------------------------------------------
# 3. 规则快照
# --------------------------------------------------------------------------
def test_rules(fx: dict) -> None:
    print("\n== 3. 规则版本快照 ==")
    exp_id = fx["exp"]
    record_service.record_rules(exp_id, [{"key": "answer", "name": "答题规则", "version": "v1",
                                          "text": "第一版规则：必须报告 beta 与 t 值。", "updated_at": now_iso()}])
    record_service.record_rules(exp_id, [{"key": "answer", "name": "答题规则", "version": "v1",
                                          "text": "第一版规则：必须报告 beta 与 t 值。", "updated_at": now_iso()}])
    with session_scope() as db:
        rows = list(db.scalars(select(models.RuleSnapshot).where(models.RuleSnapshot.experiment_id == exp_id)))
    check("3 同样规则重复写入只有一条", len(rows) == 1, str(len(rows)))
    first_sha = rows[0].text_sha256 if rows else ""
    check("3 规则内容哈希与内容一致",
          first_sha == record_service.sha256_text("第一版规则：必须报告 beta 与 t 值。"), first_sha)

    record_service.record_rules(exp_id, [{"key": "answer", "name": "答题规则", "version": "v2",
                                          "text": "第二版规则：还要报告 R²。", "updated_at": now_iso()}])
    with session_scope() as db:
        rows2 = list(db.scalars(select(models.RuleSnapshot).where(models.RuleSnapshot.experiment_id == exp_id)
                                .order_by(models.RuleSnapshot.version)))
    check("3 规则改版后旧快照仍然保留", len(rows2) == 2, str(len(rows2)))
    check("3 旧快照内容没有被新版本覆盖",
          len(rows2) == 2 and "第一版规则" in rows2[0].text and rows2[0].version == "v1",
          rows2[0].text if rows2 else "")
    check("3 新版本有自己的哈希",
          len(rows2) == 2 and rows2[0].text_sha256 != rows2[1].text_sha256)


# --------------------------------------------------------------------------
# 4. 执行记录
# --------------------------------------------------------------------------
CODE_A = "import pandas as pd\nprint(pd.read_csv('capm_monthly.csv').head())\n"
CODE_B = "import pandas as pd\nimport numpy as np\nprint(np.arange(3))\n"


def test_attempts(fx: dict) -> None:
    print("\n== 4. 执行记录（首次 + 重试，独立不覆盖） ==")
    exp_id = fx["exp"]
    record_service.sync_attempt(exp_id, "deepseek", attempt(CODE_A, 1, status="generated", exit_code=None,
                                                           exec_duration_ms=None, by="model"), model_name="DeepSeek V3")
    with session_scope() as db:
        row = db.scalar(select(models.RecordAttempt).where(models.RecordAttempt.experiment_id == exp_id,
                                                          models.RecordAttempt.model_id == "deepseek",
                                                          models.RecordAttempt.attempt_no == 1))
        check("4 生成后先落一条 generated 记录", row is not None and row.status == "generated", row and row.status)
        check("4 代码哈希已保存", row is not None and row.code_sha256 == record_service.sha256_text(CODE_A))
        check("4 代码行数已统计", row is not None and row.code_lines == 2, str(row and row.code_lines))

    record_service.sync_attempt(exp_id, "deepseek",
                                attempt(CODE_A, 1, stdout="   date  stock_ret\n0  2019\n", stderr="",
                                        exit_code=0, by="model"), model_name="DeepSeek V3")
    with session_scope() as db:
        row = db.scalar(select(models.RecordAttempt).where(models.RecordAttempt.experiment_id == exp_id,
                                                          models.RecordAttempt.model_id == "deepseek",
                                                          models.RecordAttempt.attempt_no == 1))
        n = db.scalar(select(func.count()).select_from(models.RecordAttempt)
                      .where(models.RecordAttempt.experiment_id == exp_id,
                             models.RecordAttempt.model_id == "deepseek"))
        check("4 执行结果就地补齐为 success", row.status == "success" and row.exit_code == 0,
              f"{row.status}/{row.exit_code}")
        check("4 stdout 已保存", "stock_ret" in (row.stdout or ""), row.stdout)
        check("4 同一执行序号只有一行（不新增重复行）", n == 1, str(n))

    record_service.sync_attempt(exp_id, "deepseek", attempt(CODE_A, 1, status="generated", exit_code=None,
                                                           stdout="", by="model"), model_name="DeepSeek V3")
    with session_scope() as db:
        row = db.scalar(select(models.RecordAttempt).where(models.RecordAttempt.experiment_id == exp_id,
                                                          models.RecordAttempt.model_id == "deepseek",
                                                          models.RecordAttempt.attempt_no == 1))
        check("4 再次同步 generated 不会抹掉已执行状态", row.status == "success", row.status)
        check("4 再次同步空 stdout 不会清空已有日志", "stock_ret" in (row.stdout or ""), row.stdout[:40])

    record_service.sync_attempt(exp_id, "deepseek",
                                attempt(CODE_B, 2, status="failed", exit_code=1,
                                        stderr="NameError: name 'np' is not defined\n", by="fix"),
                                model_name="DeepSeek V3")
    with session_scope() as db:
        rows = list(db.scalars(select(models.RecordAttempt)
                               .where(models.RecordAttempt.experiment_id == exp_id,
                                      models.RecordAttempt.model_id == "deepseek")
                               .order_by(models.RecordAttempt.attempt_no)))
        check("4 重试新增第 2 条执行记录", len(rows) == 2, str(len(rows)))
        check("4 首次代码没有被修复代码覆盖", rows[0].code == CODE_A)
        check("4 失败执行也保存 stderr 与 exit_code",
              rows[1].status == "failed" and rows[1].exit_code == 1 and "NameError" in (rows[1].stderr or ""))
        check("4 修复来源标记为 fix", rows[1].generated_by == "fix", rows[1].generated_by)

    record_service.sync_attempt(exp_id, "qwen", attempt(CODE_B, 1, stdout="qwen ok\n"), model_name="通义千问")
    with session_scope() as db:
        qw = list(db.scalars(select(models.RecordAttempt)
                             .where(models.RecordAttempt.experiment_id == exp_id,
                                    models.RecordAttempt.model_id == "qwen")))
        ds = list(db.scalars(select(models.RecordAttempt)
                             .where(models.RecordAttempt.experiment_id == exp_id,
                                    models.RecordAttempt.model_id == "deepseek")))
    check("4 多模型执行记录各自独立", len(qw) == 1 and len(ds) == 2, f"{len(qw)}/{len(ds)}")
    check("4 qwen 记录里没有 deepseek 的日志", "stock_ret" not in (qw[0].stdout or ""), qw[0].stdout)
    check("4 两个模型尝试序号互不影响", qw[0].attempt_no == 1 and ds[1].attempt_no == 2)

    big = "A" * (record_service.MAX_LOG_CHARS + 1000)
    record_service.sync_attempt(exp_id, "qwen", attempt(CODE_B, 2, stdout=big, by="fix"), model_name="通义千问")
    with session_scope() as db:
        row = db.scalar(select(models.RecordAttempt).where(models.RecordAttempt.experiment_id == exp_id,
                                                          models.RecordAttempt.model_id == "qwen",
                                                          models.RecordAttempt.attempt_no == 2))
    check("4 超长 stdout 被截断并标记", bool(row and row.output_truncated), str(row and row.output_truncated))
    check("4 截断后仍保留首尾内容", bool(row and row.stdout.startswith("A") and "中间省略" in row.stdout))


# --------------------------------------------------------------------------
# 5. 决策
# --------------------------------------------------------------------------
def test_decisions(fx: dict) -> None:
    print("\n== 5. A10 决策记录 ==")
    exp_id = fx["exp"]
    record_service.record_decision(exp_id, "deepseek", 1, {
        "decision": "needs_revision", "ok": True, "reason": "第 1 次执行报错，未得到结果",
        "evidence": ["exit_code=1", "stdout 为空"], "missing_requirements": ["尚未得到 beta"],
        "confidence": "high", "call_status": "ok", "parse_status": "ok", "latency_ms": 820,
        "prompt_version": "decision-v2", "model_name": "DeepSeek V3", "api_model": "stub-deepseek",
        "decided_at": now_iso(),
    })
    record_service.record_decision(exp_id, "deepseek", 1, {
        "decision": "needs_revision", "ok": True, "reason": "第 1 次执行报错，未得到结果",
        "evidence": ["exit_code=1"], "missing_requirements": ["尚未得到 beta"],
        "call_status": "ok", "parse_status": "ok", "prompt_version": "decision-v2",
        "decided_at": now_iso(),
    })
    with session_scope() as db:
        rows = list(db.scalars(select(models.RecordDecision)
                               .where(models.RecordDecision.experiment_id == exp_id,
                                      models.RecordDecision.model_id == "deepseek")))
    check("5 同一执行序号重复判断只有一行", len(rows) == 1, str(len(rows)))
    check("5 决策与证据已保存", rows[0].decision == "needs_revision" and rows[0].evidence_json,
          rows[0].decision)

    record_service.record_decision(exp_id, "deepseek", 2, {
        "decision": "completed", "ok": True, "reason": "第 2 次执行成功并输出 beta",
        "evidence": ["exit_code=0"], "missing_requirements": [], "call_status": "ok",
        "parse_status": "ok", "prompt_version": "decision-v2", "decided_at": now_iso(),
    })
    with session_scope() as db:
        rows = list(db.scalars(select(models.RecordDecision)
                               .where(models.RecordDecision.experiment_id == exp_id,
                                      models.RecordDecision.model_id == "deepseek")
                               .order_by(models.RecordDecision.attempt_no)))
    check("5 不同执行序号各自成行", len(rows) == 2 and [r.attempt_no for r in rows] == [1, 2],
          str([r.attempt_no for r in rows]))
    check("5 决策绑定正确的执行序号",
          rows[1].decision == "completed" and "exit_code=0" in json.dumps(rows[1].evidence_json))


# --------------------------------------------------------------------------
# 6. 修复
# --------------------------------------------------------------------------
def test_repairs(fx: dict) -> None:
    print("\n== 6. A11 自动纠错记录 ==")
    exp_id = fx["exp"]
    record_service.record_repair(
        exp_id, "deepseek", repair_no=1, base_attempt_no=1, before_code=CODE_A,
        fix={"status": "repaired", "ok": True, "code": CODE_B, "explanation": "补上 numpy 导入",
             "changed_points": ["增加 import numpy as np"], "unresolved_issues": [],
             "model_name": "DeepSeek V3", "prompt_version": "fix-v1", "latency_ms": 1200,
             "usage": {"prompt_tokens": 800, "completion_tokens": 200}, "created_at": now_iso()},
        result_attempt_no=2,
    )
    with session_scope() as db:
        row = db.scalar(select(models.RecordRepair).where(models.RecordRepair.experiment_id == exp_id,
                                                         models.RecordRepair.repair_no == 1))
    check("6 修复记录保存前后代码哈希",
          row.before_code_sha256 == record_service.sha256_text(CODE_A)
          and row.after_code_sha256 == record_service.sha256_text(CODE_B))
    check("6 修复记录绑定 基础执行→产出执行",
          row.base_attempt_no == 1 and row.result_attempt_no == 2, f"{row.base_attempt_no}->{row.result_attempt_no}")
    check("6 修复说明与改动点已保存", "numpy" in row.explanation and row.changed_json, row.explanation)

    record_service.record_repair(
        exp_id, "deepseek", repair_no=1, base_attempt_no=1, before_code=CODE_A,
        fix={"status": "failed", "ok": False, "code": "", "explanation": "", "changed_points": [],
             "error_message": "修复调用超时"}, result_attempt_no=None,
    )
    with session_scope() as db:
        row2 = db.scalar(select(models.RecordRepair).where(models.RecordRepair.experiment_id == exp_id,
                                                          models.RecordRepair.repair_no == 1))
        n = db.scalar(select(func.count()).select_from(models.RecordRepair)
                      .where(models.RecordRepair.experiment_id == exp_id))
    check("6 修复失败重写不会新增重复行", n == 1, str(n))
    check("6 失败重写不会清空已保存的修复代码", row2.after_code == CODE_B, (row2.after_code or "")[:30])
    check("6 失败状态被记录", row2.status == "failed", row2.status)


# --------------------------------------------------------------------------
# 7. 校验版本
# --------------------------------------------------------------------------
def validation_payload(status: str, passed: int, failed: int) -> dict:
    return {
        "validation_status": status, "summary": f"校验结果 {status}",
        "checks": [
            {"category": "calculation", "name": "beta 数值一致", "status": "passed",
             "expected": "beta ≈ 1.18", "actual": "beta = 1.18", "evidence": "stdout", "message": ""},
            {"category": "requirement", "name": "是否给出 t 统计量", "status": "failed" if failed else "passed",
             "expected": "报告 t 值", "actual": "未报告" if failed else "t = 3.2",
             "evidence": "RESULT_JSON", "message": "缺少 t 统计量" if failed else ""},
        ],
        "passed_count": passed, "failed_count": failed, "partial_count": 0, "unverifiable_count": 0,
        "issues": ["缺少 t 统计量"] if failed else [], "warnings": [],
        "version": "validation-v1", "checked_at": now_iso(), "exec_status": "success", "exit_code": 0,
    }


def test_validations(fx: dict) -> None:
    print("\n== 7. A12 独立校验（版本追加） ==")
    exp_id = fx["exp"]
    record_service.record_validation(exp_id, "deepseek", validation_payload("failed", 1, 1),
                                     attempt_no=2, code_sha256=record_service.sha256_text(CODE_B),
                                     data_hashes=[{"name": "capm_monthly.csv", "sha256": "abc123"}],
                                     duration_ms=450)
    record_service.record_validation(exp_id, "deepseek", validation_payload("passed", 2, 0),
                                     attempt_no=2, code_sha256=record_service.sha256_text(CODE_B),
                                     data_hashes=[{"name": "capm_monthly.csv", "sha256": "abc123"}],
                                     duration_ms=380)
    with session_scope() as db:
        rows = list(db.scalars(select(models.ValidationRecord)
                               .where(models.ValidationRecord.experiment_id == exp_id,
                                      models.ValidationRecord.model_id == "deepseek")
                               .order_by(models.ValidationRecord.version_no)))
    check("7 两次校验保存为两个版本", len(rows) == 2 and [r.version_no for r in rows] == [1, 2],
          str([r.version_no for r in rows]))
    check("7 旧版本报告没有被覆盖", rows[0].validation_status == "failed", rows[0].validation_status)
    check("7 结构化 checks 完整保存", len(rows[0].checks_json or []) == 2)
    check("7 计数分别保存", (rows[0].passed_count, rows[0].failed_count) == (1, 1))
    check("7 issues 保存", rows[0].issues_json == ["缺少 t 统计量"], str(rows[0].issues_json))
    check("7 校验规则版本与哈希保存", rows[0].rule_version == "validation-v1" and len(rows[0].rule_sha256) == 64)
    check("7 校验对应代码哈希保存", rows[0].code_sha256 == record_service.sha256_text(CODE_B))
    check("7 数据文件哈希快照保存", bool(rows[0].data_hashes_json))


# --------------------------------------------------------------------------
# 8. 最终输出
# --------------------------------------------------------------------------
RESULT_STDOUT = 'beta = 1.18\nRESULT_JSON: {"conclusion": "beta=1.18（t=3.2）", "metrics": {"beta": 1.18, "t_beta": 3.2}, "sample_size": 2}\n'


def make_runs(fx: dict) -> None:
    exp_id = fx["exp"]
    with session_scope() as db:
        db.add(models.ModelRun(
            experiment_id=exp_id, model_id="deepseek", model_name="DeepSeek V3", version="v3",
            provider="deepseek", status="succeeded",
            attempts_json=[
                attempt(CODE_A, 1, status="failed", exit_code=1, stderr="NameError: name 'np' is not defined\n"),
                attempt(CODE_B, 2, status="success", exit_code=0, stdout=RESULT_STDOUT, by="fix",
                        fix_explanation="补上 numpy 导入"),
            ],
            answer="beta=1.18（t=3.2）", metrics_json=[{"key": "beta", "label": "Beta", "value": 1.18}],
            duration_ms=4200, started_at=now_iso(), finished_at=now_iso(),
        ))
        db.add(models.ModelRun(
            experiment_id=exp_id, model_id="qwen", model_name="通义千问", version="",
            provider="qwen", status="failed", attempts_json=[],
            answer="", metrics_json=[], error="模型调用失败：401", duration_ms=800,
            started_at=now_iso(), finished_at=now_iso(),
        ))
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        exp.status = "partial"
        exp.finished_at = now_iso()
        exp.duration_ms = 5200
        exp.validation_json = {"models": {"deepseek": {"validation_status": "passed"}}}


def test_outputs(fx: dict) -> None:
    print("\n== 8. 最终输出 / 收尾 ==")
    exp_id = fx["exp"]
    make_runs(fx)
    record_service.finalize_experiment(exp_id)
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        outs = list(db.scalars(select(models.ExperimentOutput)
                               .where(models.ExperimentOutput.experiment_id == exp_id)
                               .order_by(models.ExperimentOutput.model_id,
                                         models.ExperimentOutput.version_no)))
    check("8 记录状态置为 final", exp.record_state == "final", exp.record_state)
    check("8 实验结论已写入 outcome_json", isinstance(exp.outcome_json, dict) and exp.outcome_json.get("code"),
          str(exp.outcome_json)[:80])
    by_model = {}
    for o in outs:
        by_model.setdefault(o.model_id, []).append(o)
    check("8 每个模型各有一条输出（+ 实验级汇总）",
          set(by_model) == {"deepseek", "qwen", ""}, str(set(by_model)))
    ds = by_model["deepseek"][0]
    check("8 模型输出含最终结论", ds.answer.startswith("beta=1.18"), ds.answer)
    check("8 模型输出含结构化指标", bool(ds.metrics_json), str(ds.metrics_json)[:60])
    check("8 模型输出含最终有效代码", ds.final_code == CODE_B and ds.final_code_sha256 == record_service.sha256_text(CODE_B))
    check("8 模型输出对应最后一次执行", ds.final_attempt_no == 2, str(ds.final_attempt_no))
    check("8 模型输出保留最终 stdout", "RESULT_JSON" in (ds.final_stdout or ""))
    check("8 失败模型也保留输出与错误", by_model["qwen"][0].error.startswith("模型调用失败"),
          by_model["qwen"][0].error)
    check("8 实验级汇总行有结论", by_model[""][0].answer.startswith("beta=1.18"))

    n1 = len(outs)
    record_service.finalize_experiment(exp_id)
    with session_scope() as db:
        n2 = db.scalar(select(func.count()).select_from(models.ExperimentOutput)
                       .where(models.ExperimentOutput.experiment_id == exp_id))
    check("8 重复收尾（内容相同）不追加版本", n2 == n1, f"{n1}/{n2}")

    # 内容变化 → 追加新版本
    with session_scope() as db:
        run = db.scalar(select(models.ModelRun).where(models.ModelRun.experiment_id == exp_id,
                                                      models.ModelRun.model_id == "deepseek"))
        run.answer = "beta=1.20（t=3.5）"
        run.attempts_json = [
            attempt(CODE_A, 1, status="failed", exit_code=1, stderr="NameError\n"),
            attempt(CODE_B + "# v2\n", 2, status="success", exit_code=0,
                    stdout='RESULT_JSON: {"conclusion": "beta=1.20", "metrics": {"beta": 1.2}}\n', by="fix"),
        ]
    record_service.finalize_experiment(exp_id)
    with session_scope() as db:
        versions = [o.version_no for o in db.scalars(
            select(models.ExperimentOutput).where(models.ExperimentOutput.experiment_id == exp_id,
                                                  models.ExperimentOutput.model_id == "deepseek")
            .order_by(models.ExperimentOutput.version_no))]
    check("8 输出内容变化后追加新版本", versions == [1, 2], str(versions))


# --------------------------------------------------------------------------
# 9. build_record / 导出
# --------------------------------------------------------------------------
def test_build_record(fx: dict) -> None:
    print("\n== 9. build_record 结构 / 导出安全 ==")
    exp_id = fx["exp"]
    with session_scope() as db:
        db.add(models.ModelCall(
            experiment_id=exp_id, model_id="deepseek", purpose="decide", attempt_no=1, status="ok",
            provider="deepseek", api_model="deepseek-chat", prompt_version="decision-v2",
            prompt_text="判断器系统提示词", code="", raw_text="{}",
            usage_json={"prompt_tokens": 100, "completion_tokens": 20},
            latency_ms=680, http_status=200, finish_reason="stop",
            error_code="", error_message="", created_at=now_iso(),
            prompt_hash=record_service.sha256_text("判断器系统提示词"), prompt_chars=8,
            temperature=0.0, max_tokens=1024, request_id="",
            base_url="https://api.deepseek.com/v1",
        ))
        db.commit()
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        rec = record_service.build_record(db, exp)
        other = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == fx["exp_b"]))
        rec_other = record_service.build_record(db, other)

    need = {"experiment", "files", "env", "prompts", "prompt_templates", "rules", "models",
            "attempts", "decisions", "repairs", "validations", "outputs", "model_calls", "timeline", "counts"}
    check("9 build_record 返回全部区块", need <= set(rec), str(need - set(rec)))
    check("9 保留用户原始题目", rec["experiment"]["question_text"] == "用 capm_monthly.csv 估计 CAPM 的 beta 并给出 t 检验。\n第二行说明：月度数据。")
    check("9 实验基本信息字段齐全",
          all(k in rec["experiment"] for k in ("experiment_id", "user_id", "title", "status", "record_state",
                                               "created_at", "started_at", "completed_at", "duration_ms",
                                               "error_message", "question_file")))
    f = rec["files"][0]
    check("9 文件记录含哈希/存储名/大小/用途",
          f["file_hash"] == hashlib.sha256(CSV_BYTES).hexdigest() and f["stored_filename"] and f["file_size"] > 0
          and f["role"] == "data", json.dumps(f, ensure_ascii=False)[:120])
    check("9 文件只给相对存储引用（不含绝对路径）",
          "/" not in f["storage_ref"] and ":" not in f["storage_ref"], f["storage_ref"])
    check("9 提示词按类型聚合且带版本与哈希",
          any(p["prompt_type"] == "decide" and p["prompt_version"] == "decision-v2" and len(p["prompt_hash"]) == 64
              for p in rec["prompts"]), str(rec["prompts"]))
    check("9 提示词模板含完整文本快照",
          any(t["prompt_type"] == "generate_code" and t["text"] for t in rec["prompt_templates"]))
    check("9 规则快照含文本与哈希", any("第一版规则" in (r["text"] or "") for r in rec["rules"]))
    check("9 执行记录按模型 + 序号排序",
          [a["attempt_no"] for a in rec["attempts"] if a["model_id"] == "deepseek"] == [1, 2],
          str([(a["model_id"], a["attempt_no"]) for a in rec["attempts"]]))
    check("9 校验记录含 checks 与计数", rec["validations"] and rec["validations"][0]["checks"])
    check("9 输出记录含最终代码与日志", any(o["final_code"] for o in rec["outputs"]))
    check("9 时间线可按时间排序", isinstance(rec["timeline"], list) and len(rec["timeline"]) >= 4)
    check("9 counts 与实际条数一致",
          rec["counts"]["attempts"] == len(rec["attempts"]) and rec["counts"]["files"] == len(rec["files"]))
    check("9 不同实验的记录互不混入",
          rec_other["experiment"]["experiment_id"] == fx["exp_b"] and not rec_other["attempts"]
          and not rec_other["outputs"])

    payload = record_service.export_payload(rec)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    check("9 导出带 schema 与导出时间",
          payload["export"]["schema"] == record_service.EXPORT_SCHEMA and payload["export"]["exported_at"])
    check("9 导出声明不含密钥", payload["security"]["secrets_included"] is False)
    check("9 导出内容不含密钥字符串", SECRET not in text and "sk-" not in text.replace("sk-", "", 0) or SECRET not in text)
    check("9 导出内容不含 Windows 绝对路径", "C:\\" not in text and str(TMP) not in text)
    check("9 导出是可解析 JSON（含 attempts/validations/outputs）",
          isinstance(json.loads(text), dict) and payload["attempts"] and payload["validations"])


# --------------------------------------------------------------------------
# 9b. P2-4 调用参数 + P2-3 读取路径脱敏
# --------------------------------------------------------------------------
def test_call_params_and_redact(fx: dict) -> None:
    print("\n== 9b. 模型调用参数落库（P2-4）与历史记录脱敏（P2-3） ==")
    exp_id = fx["exp"]
    leaky = (
        "HTTP 401 provider error: account ak-1a2b3c4d5e6f invalid, org-9f8e7d6c5b4a suspended, "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.leaktoken"
    )
    with session_scope() as db:
        db.add(models.ModelCall(
            experiment_id=exp_id, model_id="qwen", purpose="generate_code", attempt_no=2, status="error",
            provider="qwen", api_model="qwen-max", prompt_version="gen-v3",
            prompt_text="生成代码提示词", code="print(1)", raw_text="",
            usage_json={}, latency_ms=1200, http_status=401, finish_reason="",
            error_code="auth", error_message=leaky, created_at=now_iso(),
            temperature=1.0, max_tokens=8192,
            # P2-4 新增三列
            top_p=0.9, max_retries=2,
            params_json={"temperature": 1.0, "max_tokens": 8192, "top_p": 0.9, "max_retries": 2,
                         "strict_params": False, "api_model": "qwen-max", "attempts_used": 1},
            request_id="", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        ))
        # 旧记录：没有参数列（模拟修复前的历史数据）
        db.add(models.ModelCall(
            experiment_id=exp_id, model_id="kimi", purpose="decide", attempt_no=1, status="ok",
            provider="kimi", api_model="kimi-k3", prompt_version="decision-v2",
            prompt_text="决策提示词", code="", raw_text="{}", usage_json={},
            latency_ms=300, http_status=200, finish_reason="stop",
            error_code="", error_message="", created_at=now_iso(),
            temperature=1.0, max_tokens=2048, request_id="", base_url="https://api.moonshot.cn/v1",
        ))
        db.commit()
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        rec = record_service.build_record(db, exp)

    new_call = next(c for c in rec["model_calls"] if c["model_id"] == "qwen")
    check("9b 调用参数：temperature/max_tokens 落库并读回",
          new_call["temperature"] == 1.0 and new_call["max_tokens"] == 8192, str(new_call)[:200])
    check("9b 调用参数：top_p / max_retries 落库并读回",
          new_call["top_p"] == 0.9 and new_call["max_retries"] == 2, str(new_call)[:200])
    check("9b 调用参数：params 快照含 strict_params 与实际尝试次数",
          new_call["params"].get("strict_params") is False and new_call["params"].get("attempts_used") == 1,
          str(new_call["params"]))

    old_call = next(c for c in rec["model_calls"] if c["model_id"] == "kimi")
    check("9b 旧记录缺参数列也能读（不抛异常，字段为空）",
          old_call["top_p"] is None and old_call["max_retries"] is None and old_call["params"] == {},
          str(old_call)[:200])

    err = new_call["error_message"]
    check("9b /record 里供应商账号标识已脱敏", "ak-1a2b3c4d5e6f" not in err and "org-9f8e7d6c5b4a" not in err, err)
    check("9b /record 里 Bearer Token 已脱敏", "eyJhbGciOiJIUzI1NiJ9" not in err and "Bearer ******" in err, err)
    check("9b 脱敏后仍保留错误性质（HTTP 401 / provider error）",
          "HTTP 401" in err and "provider error" in err, err)

    payload = record_service.export_payload(rec)
    text = json.dumps(payload, ensure_ascii=False)
    check("9b 导出 JSON 同样脱敏", "ak-1a2b3c4d5e6f" not in text and "org-9f8e7d6c5b4a" not in text, text[:200])
    check("9b 导出 JSON 保留调用参数供追溯",
          '"temperature": 1.0' in text and '"top_p": 0.9' in text and '"max_retries": 2' in text)

    # 原始装配函数不做二次脱敏，确认脱敏确实发生在 build_record 读取路径（而不是库里被改写）
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        raw = record_service._build_record_raw(db, exp)
    raw_err = next(c for c in raw["model_calls"] if c["model_id"] == "qwen")["error_message"]
    check("9b 库内原文未改动（脱敏发生在读取路径，未篡改历史数据）",
          "ak-1a2b3c4d5e6f" in raw_err, raw_err[:120])


# --------------------------------------------------------------------------
# 10. 文件完整性
# --------------------------------------------------------------------------
def test_file_verify(fx: dict) -> None:
    print("\n== 10. 文件哈希校验 ==")
    exp_id, path = fx["exp"], fx["file_path"]
    record_service.refresh_file_meta(exp_id)
    with session_scope() as db:
        rel = db.scalar(select(models.ExperimentFile).where(models.ExperimentFile.experiment_id == exp_id))
    check("10 实验关联文件补齐哈希与存储名",
          rel.sha256 == hashlib.sha256(CSV_BYTES).hexdigest() and rel.stored_name, f"{rel.sha256[:12]}/{rel.stored_name}")

    items = record_service.verify_experiment_files(exp_id)
    check("10 未改动时校验为 ok", items and items[0]["status"] == "ok", str(items)[:120])
    with session_scope() as db:
        rel = db.scalar(select(models.ExperimentFile).where(models.ExperimentFile.experiment_id == exp_id))
    check("10 校验后回写 verified_sha256 与时间",
          rel.verified_sha256 == hashlib.sha256(CSV_BYTES).hexdigest() and rel.verified_at)

    path.write_bytes(CSV_BYTES + b"2019-03-01,0.03,0.02,0.002\n")
    items2 = record_service.verify_experiment_files(exp_id)
    check("10 文件被改写后校验为 mismatch", items2 and items2[0]["status"] == "mismatch", str(items2)[:120])
    check("10 mismatch 时给出实际哈希与期望哈希不同",
          items2[0]["actual"] != items2[0]["expected"] and items2[0]["actual"])

    path.write_bytes(CSV_BYTES)
    check("10 恢复内容后重新校验回到 ok",
          record_service.verify_experiment_files(exp_id)[0]["status"] == "ok")

    path.unlink()
    items3 = record_service.verify_experiment_files(exp_id)
    check("10 文件丢失后校验为 missing", items3 and items3[0]["status"] == "missing", str(items3)[:120])
    path.write_bytes(CSV_BYTES)


# --------------------------------------------------------------------------
# 11. list_summary
# --------------------------------------------------------------------------
def test_list_summary(fx: dict) -> None:
    print("\n== 11. 列表摘要（多模型不一致标 mixed） ==")
    exp_id = fx["exp"]
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        before = record_service.list_summary(db, [exp])[exp_id]
    check("11 单模型 passed → 列表显示 passed", before["validation_status"] == "passed", before["validation_status"])
    check("11 重试次数取最大执行序号-1", before["retries"] == 1, str(before["retries"]))
    check("11 模型列表来自执行记录", set(before["models"]) == {"deepseek", "qwen"}, str(before["models"]))

    record_service.record_validation(exp_id, "qwen", validation_payload("failed", 1, 1), attempt_no=1,
                                     code_sha256=record_service.sha256_text(CODE_B))
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        after = record_service.list_summary(db, [exp])[exp_id]
    check("11 两模型状态不一致标 mixed（不假装统一通过）", after["validation_status"] == "mixed",
          after["validation_status"])

    exp_b = fx["exp_b"]
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_b))
        empty = record_service.list_summary(db, [exp])[exp_b]
    check("11 没有任何记录的实验 validation_status 为空（不编造）", empty["validation_status"] == "",
          repr(empty["validation_status"]))


# --------------------------------------------------------------------------
# 12. 回填幂等
# --------------------------------------------------------------------------
def test_backfill_idempotent(fx: dict) -> None:
    print("\n== 12. 旧数据回填幂等 ==")
    first = record_service.backfill_legacy_records() or {}
    second = record_service.backfill_legacy_records() or {}
    check("12 第一次回填有统计结果", isinstance(first, dict) and "experiments" in first, str(first))
    check("12 第二次回填不再重复写 attempts", second.get("attempts", 0) == 0, str(second.get("attempts")))
    check("12 第二次回填不再重复写 outputs", second.get("outputs", 0) == 0, str(second.get("outputs")))

    # 造一条“A14 之前”的调用记录：没有提示词哈希
    with session_scope() as db:
        db.add(models.ModelCall(
            experiment_id=fx["exp_b"], model_id="deepseek", purpose="generate_code", attempt_no=1,
            status="ok", provider="deepseek", api_model="deepseek-chat", prompt_version="codegen-v1",
            prompt_text="历史调用：请生成代码", code="print(1)", raw_text="", usage_json={},
            latency_ms=1200, http_status=200, finish_reason="stop", error_code="", error_message="",
            created_at=now_iso(), prompt_hash="", prompt_chars=0,
        ))
    h1 = record_service.backfill_call_hash() or {}
    h2 = record_service.backfill_call_hash() or {}
    check("12 调用哈希回填补齐后再次执行为 0",
          int(h1.get("calls", 0) or 0) >= 1 and int(h2.get("calls", 0) or 0) == 0, f"{h1}/{h2}")
    with session_scope() as db:
        call = db.scalar(select(models.ModelCall).where(models.ModelCall.experiment_id == fx["exp_b"]))
    check("12 补出来的哈希与内容一致",
          call.prompt_hash == record_service.sha256_text("历史调用：请生成代码")
          and call.prompt_chars == len("历史调用：请生成代码"),
          f"{call.prompt_hash[:12]}/{call.prompt_chars}")


# --------------------------------------------------------------------------
# 12b. P2-4 迁移：老库里补 top_p / max_retries / params_json 三列
# --------------------------------------------------------------------------
def test_migration_call_params(fx: dict) -> None:
    print("\n== 12b. 迁移：model_calls 补调用参数列（P2-4） ==")
    from sqlalchemy import text as sa_text

    from app import migrations
    from app.database import engine

    exp_id = fx["exp_b"]
    with engine.begin() as conn:
        # 模拟修复前的旧库：删掉三列，并清掉迁移记录
        for col in ("top_p", "max_retries", "params_json"):
            conn.execute(sa_text(f'ALTER TABLE model_calls DROP COLUMN "{col}"'))
        conn.execute(sa_text("DELETE FROM schema_migrations WHERE version = 'a14_004_call_params'"))

    missing = migrations.pending_columns(engine).get("model_calls", [])
    check("12b 删除后确实被识别为待补列",
          {"top_p", "max_retries", "params_json"} <= set(missing), str(missing))

    applied = migrations.run_migrations(engine, backfill=False)
    check("12b 迁移被执行", "a14_004_call_params" in applied, str(applied))
    check("12b 三列已补回", not migrations.pending_columns(engine).get("model_calls"), str(migrations.pending_columns(engine)))

    with session_scope() as db:
        rows = list(db.scalars(select(models.ModelCall).where(models.ModelCall.experiment_id == exp_id)).all())
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_id))
        rec = record_service.build_record(db, exp)
    check("12b 老数据未被删除", len(rows) >= 1, str(len(rows)))
    check("12b 老数据的新列读出来是空值（不编造参数）",
          all(getattr(r, "top_p", None) is None and getattr(r, "max_retries", None) is None
              and (getattr(r, "params_json", None) or {}) == {} for r in rows))
    check("12b 迁移后 build_record 仍可读（接口不因缺参数报错）",
          isinstance(rec.get("model_calls"), list))

    # 再跑一次应为空（幂等）
    check("12b 迁移幂等，重复执行不再改结构", migrations.run_migrations(engine, backfill=False) == [])


# --------------------------------------------------------------------------
# 13. 中断标记
# --------------------------------------------------------------------------
def test_interrupted(fx: dict) -> None:
    print("\n== 13. 中断标记 ==")
    exp_b = fx["exp_b"]
    record_service.mark_interrupted(exp_b, "测试：服务中断")
    with session_scope() as db:
        exp = db.scalar(select(models.Experiment).where(models.Experiment.experiment_id == exp_b))
        out = db.scalar(select(models.ExperimentOutput).where(models.ExperimentOutput.experiment_id == exp_b))
    check("13 中断实验记录状态为 interrupted", exp.record_state == "interrupted", exp.record_state)
    check("13 中断实验也写入输出行（保留已有部分结果）", out is not None)
    check("13 中断结论不是成功",
          (exp.outcome_json or {}).get("code") not in {"completed"}, str(exp.outcome_json)[:80])


# --------------------------------------------------------------------------
# 14. 并发写入
# --------------------------------------------------------------------------
def test_concurrent(fx: dict) -> None:
    print("\n== 14. 并发写入不串位 ==")
    exp_id = "expA14CONC001"
    make_experiment(fx["uid"], exp_id=exp_id, question="并发写入测试。", models_list=["deepseek", "qwen"])

    def write(model_id: str, no: int) -> None:
        code = f"# {model_id} attempt {no}\nprint({no})\n"
        record_service.sync_attempt(exp_id, model_id, attempt(code, no, stdout=f"out-{model_id}-{no}\n"))

    jobs = [(m, i) for m in ("deepseek", "qwen") for i in range(1, 6)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda j: write(*j), jobs))
    with session_scope() as db:
        rows = list(db.scalars(select(models.RecordAttempt).where(models.RecordAttempt.experiment_id == exp_id)))
    check("14 并发写 2 模型 × 5 次 = 10 行", len(rows) == 10, str(len(rows)))
    bad = [r for r in rows if f"{r.model_id} attempt {r.attempt_no}" not in (r.code or "")]
    check("14 每行代码都属于自己模型与序号（无串位）", not bad,
          str([(r.model_id, r.attempt_no, (r.code or "")[:24]) for r in bad]))
    bad_out = [r for r in rows if (r.stdout or "").strip() != f"out-{r.model_id}-{r.attempt_no}"]
    check("14 stdout 没有串到别的模型", not bad_out, str([(r.model_id, r.attempt_no, r.stdout) for r in bad_out]))
    ids = {r.attempt_id for r in rows}
    check("14 attempt_id 唯一", len(ids) == 10, str(len(ids)))


# --------------------------------------------------------------------------
# 15. _safe 兜底
# --------------------------------------------------------------------------
def test_safe_wrapper() -> None:
    print("\n== 15. 记录失败不拖垮任务 ==")

    def boom():
        raise RuntimeError("模拟数据库写入失败")

    try:
        result = record_service._safe("boom_test", boom)
        ok = result is None
    except Exception as exc:  # noqa: BLE001
        ok = False
        print("   异常泄漏：" + str(exc))
    check("15 _safe 吞掉异常并返回 None", ok)
    check("15 记录接口对不存在的实验不抛错",
          record_service.sync_attempt("exp_not_exist", "deepseek", attempt("print(1)", 1)) is None)


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 74)
    print("A14 运行记录 · 服务层测试（真实 SQLite + 真实文件）")
    print(f"临时库：{TMP / 'app.db'}")
    print("=" * 74)
    fx = build_fixture()
    test_primitives()
    test_experiment_start(fx)
    test_rules(fx)
    test_attempts(fx)
    test_decisions(fx)
    test_repairs(fx)
    test_validations(fx)
    test_outputs(fx)
    test_build_record(fx)
    test_call_params_and_redact(fx)
    test_file_verify(fx)
    test_list_summary(fx)
    test_backfill_idempotent(fx)
    test_migration_call_params(fx)
    test_interrupted(fx)
    test_concurrent(fx)
    test_safe_wrapper()

    print("-" * 74)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        for name in FAILED:
            print("  失败：" + name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
