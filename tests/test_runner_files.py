r"""A9/P1 回归测试：同名数据文件 → 模型看到的文件名 = 执行器真实落盘的文件名。

这是验收报告里 P1-4 的直接验证：
- 两个同名 data.csv 上传后，执行器实际落盘为 data.csv / data__2.csv；
- 代码生成提示词（数据画像）里出现的就是 data.csv / data__2.csv；
- 决策提示词的数据文件清单也是这两个名字；
- 真实执行时，模型代码按清单里的名字能读到各自的真实内容。

运行：
    .\.venv\Scripts\python.exe tests\test_runner_files.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.database import Base  # noqa: E402
from app.models import Experiment, ModelRun, UploadedFile, User  # noqa: E402
from app.services import file_service, runner as runner_mod  # noqa: E402
from app.services.llm import prompts  # noqa: E402

PASSED: list[str] = []
FAILED: list[str] = []

# 本机没有 Docker：显式选择开发调试用的 local 模式（生产默认 docker，且必须显式放行）
settings.executor_mode = "local"
settings.executor_allow_insecure_local = True


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))


def build(tmp: Path):
    engine = create_engine(
        "sqlite:///" + (tmp / "case.db").as_posix(),
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, expire_on_commit=False)()
    db.add(User(id=1, public_id="u1", name="测试用户", role="user", created_at="2026-12-20T00:00:00+08:00"))
    db.commit()
    return db


def add_file(db, tmp: Path, file_id: str, name: str, content: str) -> UploadedFile:
    rel = Path("u1") / f"{file_id}.csv"
    target = tmp / "uploads" / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    row = UploadedFile(
        file_id=file_id,
        owner_user_id=1,
        owner_role="user",
        kind="data",
        original_name=name,
        stored_name=f"{file_id}.csv",
        relative_path=rel.as_posix(),
        ext="csv",
        size=len(content.encode("utf-8")),
        sha256="0" * 64,
        rows=1,
        cols=1,
        created_at="2026-12-20T00:00:00+08:00",
    )
    db.add(row)
    db.commit()
    return row


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="fma_runner_files_"))
    # 让 file_service 的 upload_root 指向临时目录，绝不碰真实上传目录
    original_root = file_service.upload_root
    file_service.upload_root = lambda: (tmp / "uploads").resolve()  # type: ignore[assignment]
    try:
        db = build(tmp)
        row1 = add_file(db, tmp, "f1", "data.csv", "x\n1\n")
        row2 = add_file(db, tmp, "f2", "data.csv", "y\n2\n")

        exp = Experiment(
            experiment_id="EXP-FILES",
            owner_user_id=1,
            status="running",
            question_text="读取两个同名文件，分别打印列名。",
            models_json=["deepseek"],
            options_json={"max_retries": 3},
            created_at="2026-12-20T10:00:00+08:00",
        )
        db.add(exp)
        db.commit()

        rows = [row1, row2]
        profiles = [
            {"name": r.original_name, "format": "csv", "rows": 1, "cols": 1, "columns": [{"name": "x"}]}
            for r in rows
        ]
        planned, decision_files = runner_mod.runner._plan_data_files(rows, profiles)

        check("计划：两个同名文件变成 data.csv / data__2.csv",
              planned == ["data.csv", "data__2.csv"], str(planned))
        check("画像：代码生成看到的文件名与计划一致",
              [p["name"] for p in profiles] == planned, str([p["name"] for p in profiles]))
        check("画像：保留原始文件名供展示",
              profiles[1].get("original_name") == "data.csv", str(profiles[1].get("original_name")))

        gen_prompt = "\n".join(
            m.content for m in prompts.build_messages(
                question_text=exp.question_text, files=profiles, rules=[]
            )
        )
        check("代码生成提示词：出现 data__2.csv", "data__2.csv" in gen_prompt)
        check("代码生成提示词：不再出现“原始名 + 自动改名”之外的歧义",
              "data.csv" in gen_prompt and "同一个名字出现两次" not in gen_prompt)

        dec_prompt = "\n".join(
            m.content
            for m in prompts.build_decision_messages(
                question_text=exp.question_text,
                code="print('x')",
                exec_status="success",
                exit_code=0,
                duration_ms=100,
                data_files=decision_files,
            )
        )
        check("决策提示词：数据文件清单含 data__2.csv", "data__2.csv" in dec_prompt)
        check("决策提示词：清单与执行器计划完全一致",
              all(name in dec_prompt for name in planned))

        # 真实执行：代码按清单里的名字读，必须读到各自的内容
        code = (
            "import pandas as pd\n"
            "for name in ['data.csv', 'data__2.csv']:\n"
            "    df = pd.read_csv(name)\n"
            "    print(name, '=>', df.columns.tolist())\n"
        )
        run = ModelRun(
            experiment_id=exp.experiment_id,
            model_id="deepseek",
            model_name="DeepSeek",
            version="v1",
            provider="deepseek",
            status="running",
            steps_json=[],
            attempts_json=[{
                "index": 1, "code": code, "stdout": "", "stderr": "", "error": "",
                "error_type": "", "exit_code": None, "status": "generated",
                "duration_ms": 1200, "created_at": "2026-12-20T10:00:10+08:00",
            }],
            error="",
            duration_ms=0,
            started_at="2026-12-20T10:00:00+08:00",
        )
        db.add(run)
        db.commit()

        summary, infra = runner_mod.runner._execute_generated(db, exp, [run], rows, planned)
        attempt = run.attempts_json[0]
        check("执行器实际落盘文件 = 计划", attempt.get("exec_files") == planned, str(attempt.get("exec_files")))
        check("代码按清单名字读到了两个文件",
              "data.csv => ['x']" in attempt.get("stdout", "") and "data__2.csv => ['y']" in attempt.get("stdout", ""),
              attempt.get("stdout", "").replace("\n", " ")[:160])
        check("执行成功且无环境错误", run.status == "succeeded" and infra == "", f"{run.status}/{infra[:60]}")
        check("执行日志里记录了 stdout_bytes / stderr_bytes",
              isinstance(attempt.get("stdout_bytes"), int) and isinstance(attempt.get("stderr_bytes"), int),
              f"{attempt.get('stdout_bytes')}/{attempt.get('stderr_bytes')}")
        check("耗时拆分：生成 + 执行 + 总耗时",
              attempt.get("generate_duration_ms") == 1200
              and isinstance(attempt.get("exec_duration_ms"), int)
              and attempt.get("total_duration_ms") == 1200 + attempt.get("exec_duration_ms"),
              str({k: attempt.get(k) for k in ("generate_duration_ms", "exec_duration_ms", "total_duration_ms")}))
        print("     执行小结：" + summary.get("deepseek", "")[:120])
    finally:
        file_service.upload_root = original_root  # type: ignore[assignment]

    print(f"\n通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        print("失败项：" + "；".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
