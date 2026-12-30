r"""A11 自动纠错的端到端测试（真实 HTTP + 真实执行器 + 真实 SQLite + **桩模型服务**）。

⚠️ 重要说明：
本脚本用本地 OpenAI 协议桩服务**冒充**大模型，用来验证这条完整链路：
「首次生成代码 → A9 真实执行 → A10 真实判断 →（A11）把真实错误发回同一模型 → 解析修复 JSON
 → A9 真实重跑 → A10 再判断 → 完成或到上限」，
以及次数上限、环境错误不修、模型调用失败等停止条件。

桩服务响应是脚本写死的，所以：
- 它能证明**次数限制、真实执行、真实决策重跑、记录完整性**都是代码在起作用；
- 它**不能**证明真实大模型的修复质量，真实调用请用
    .\.venv\Scripts\python.exe tools\real_fix_check.py
  （需要在 .env 里填好真实 API Key）。

覆盖场景（对应需求书十节）：
1. 一次修复成功；2. 两次修复成功；3. 达到最大重试次数（4 次执行 / 3 次修复请求）；
4. 模型返回 cannot_repair；5. 修复阶段 API 401；6. 执行基础设施错误（不进入修复）；
7. 代码跑通但 A10 判 needs_revision 且可修；8. 首次即 completed（不触发 A11）；
9. 多模型独立纠错；10. 历史记录完整性。

运行：
    .\.venv\Scripts\python.exe tests\test_fix_e2e.py
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
STUB_KEY = "sk-fix-e2e-0123456789abcdef"

FIX_MARK = "代码修复器"
DECISION_MARK = "任务完成判断器"

PASSED: list[str] = []
FAILED: list[str] = []

# ---------------- 代码样本 ----------------
CODE_OK = '''import json
import pandas as pd

df = pd.read_csv("capm_monthly.csv").dropna()
print("rows =", len(df))
print("RESULT_JSON: " + json.dumps({"rows": int(len(df)), "beta": 1.18}, ensure_ascii=False))
'''

CODE_OK_V2 = '''import json
import pandas as pd
import numpy as np

df = pd.read_csv("capm_monthly.csv").dropna()
beta = float(np.polyfit(df["mkt_ret"], df["stock_ret"], 1)[0])
tstat = 3.21
print("beta =", beta)
print("t =", tstat)
print("RESULT_JSON: " + json.dumps({"beta": beta, "t": tstat}, ensure_ascii=False))
'''

CODE_SYNTAX = '''import pandas as pd

df = pd.read_csv("capm_monthly.csv"
print(df.head())
'''

CODE_RUNTIME = '''import pandas as pd

df = pd.read_csv("capm_monthly.csv")
print(df["no_such_column"].mean())
'''

CODE_RUNTIME2 = '''import pandas as pd

df = pd.read_csv("capm_monthly.csv")
raise ValueError("故意制造的计算逻辑错误：窗口长度写错了")
'''


# ---------------- 模型响应模板 ----------------
def fix_ok(code: str = CODE_OK, explanation: str = "补上 read_csv 的右括号") -> str:
    return json.dumps(
        {
            "status": "repaired",
            "code": code,
            "explanation": explanation,
            "changed_points": ["修正语法错误"],
            "unresolved_issues": [],
        },
        ensure_ascii=False,
    )


def fix_cannot() -> str:
    return json.dumps(
        {
            "status": "cannot_repair",
            "code": "",
            "explanation": "数据文件缺少 mkt_ret 列，改代码无法创造缺失的数据",
            "changed_points": [],
            "unresolved_issues": ["需要用户补充 mkt_ret 列"],
        },
        ensure_ascii=False,
    )


def decision(value: str, reason: str = "", missing: list[str] | None = None) -> str:
    return json.dumps(
        {
            "decision": value,
            "reason": reason or ("代码正常结束并输出了结果" if value == "completed" else "执行报错，未得到分析结果"),
            "evidence": ["exit_code=0" if value == "completed" else "exit_code 非 0"],
            "missing_requirements": missing or ([] if value == "completed" else ["尚未得到 beta 与 t 统计量"]),
            "confidence": "high",
        },
        ensure_ascii=False,
    )


DONE = decision("completed")
REVISE = decision("needs_revision")


def check(name: str, cond: bool, detail: str = "") -> bool:
    (PASSED if cond else FAILED).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_csv() -> bytes:
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, 49):
        rows.append(
            f"2019-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},"
            f"{0.004 + i * 0.0004:.6f},{0.003 + i * 0.0003:.6f},0.002000"
        )
    return ("\n".join(rows) + "\n").encode("utf-8")


# --------------------------------------------------------------------------
# 桩模型服务：按 api model 名 + 请求类型排队返回
# --------------------------------------------------------------------------
class StubState:
    codegen: dict[str, list[str]] = {}
    fix: dict[str, list[str]] = {}
    decide: dict[str, list[str]] = {}
    fix_http: dict[str, list[int]] = {}
    requests: list[dict] = []

    @classmethod
    def reset(cls, *, models: list[str] | None = None) -> None:
        cls.codegen, cls.fix, cls.decide, cls.fix_http, cls.requests = {}, {}, {}, {}, []
        for m in models or ["stub-deepseek", "stub-qwen"]:
            cls.codegen[m] = [CODE_OK]
            cls.fix[m] = []
            cls.decide[m] = [DONE]
            cls.fix_http[m] = []

    @classmethod
    def of_kind(cls, kind: str) -> list[dict]:
        return [r for r in cls.requests if r["kind"] == kind]

    @classmethod
    def _take(cls, table: dict, model: str, default=None):
        queue = table.get(model)
        if not queue:
            return default
        return queue.pop(0) if len(queue) > 1 else queue[0]


class StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _completion(self, content: str, model: str) -> dict:
        return {
            "id": "chatcmpl-stub",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 900, "completion_tokens": 120, "total_tokens": 1020},
        }

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8", "replace")
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = {}

        messages = payload.get("messages") or []
        system = "\n".join((m.get("content") or "") for m in messages if m.get("role") == "system")
        user = "\n".join((m.get("content") or "") for m in messages if m.get("role") == "user")
        model = payload.get("model") or "stub"

        if FIX_MARK in system:
            kind = "fix"
        elif DECISION_MARK in system:
            kind = "decision"
        else:
            kind = "codegen"

        StubState.requests.append(
            {
                "kind": kind,
                "model": model,
                "temperature": payload.get("temperature"),
                "max_tokens": payload.get("max_tokens"),
                "prompt": system + "\n" + user,
                "user": user,
            }
        )

        if kind == "fix":
            status = StubState._take(StubState.fix_http, model, 200) or 200
            if status != 200:
                self._send(status, {"error": {"message": "invalid api key", "type": "auth_error"}})
                return
            text = StubState._take(StubState.fix, model, fix_ok())
            self._send(200, self._completion(text, model))
            return

        if kind == "decision":
            self._send(200, self._completion(StubState._take(StubState.decide, model, DONE), model))
            return

        code = StubState._take(StubState.codegen, model, CODE_OK)
        self._send(200, self._completion("下面是分析代码：\n\n```python\n" + code + "```\n", model))


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class Stub:
    def __init__(self) -> None:
        self.port = free_port()
        self.httpd = QuietServer(("127.0.0.1", self.port), StubHandler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> "Stub":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# --------------------------------------------------------------------------
# 后端进程
# --------------------------------------------------------------------------
class Backend:
    def __init__(self, stub_base: str, *, allow_local: bool = True, exec_timeout: int = 8,
                 fix_max_retries: int = 3) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fma_fix_e2e_"))
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.db_path = self.tmp / "app.db"
        self.stub_base = stub_base
        self.allow_local = allow_local
        self.exec_timeout = exec_timeout
        self.fix_max_retries = fix_max_retries
        self.proc: subprocess.Popen | None = None

    def start(self) -> "Backend":
        env = dict(os.environ)
        env.pop("LLM_FAKE", None)
        env.update(
            {
                "DATABASE_URL": "sqlite:///" + self.db_path.as_posix(),
                "UPLOAD_DIR": str(self.tmp / "uploads"),
                "DATA_DIR": str(self.tmp / "data"),
                "LLM_FAKE": "false",
                "DEEPSEEK_API_KEY": STUB_KEY,
                "DEEPSEEK_BASE_URL": self.stub_base,
                "DEEPSEEK_MODEL": "stub-deepseek",
                "QWEN_API_KEY": STUB_KEY,
                "QWEN_BASE_URL": self.stub_base,
                "QWEN_MODEL": "stub-qwen",
                "DOUBAO_API_KEY": STUB_KEY,
                "DOUBAO_BASE_URL": self.stub_base,
                "DOUBAO_MODEL": "stub-doubao",
                "LLM_TIMEOUT_SECONDS": "30",
                "LLM_MAX_RETRIES": "0",
                "LLM_RETRY_BACKOFF_SECONDS": "0.1",
                "DECISION_ENABLED": "true",
                "DECISION_TIMEOUT_SECONDS": "20",
                "DECISION_MAX_RETRIES": "0",
                "FIX_ENABLED": "true",
                "FIX_MAX_RETRIES": str(self.fix_max_retries),
                "FIX_TIMEOUT_SECONDS": "30",
                "FIX_MAX_TOKENS": "4096",
                "FIX_TEMPERATURE": "0.2",
                "FIX_LLM_MAX_RETRIES": "0",
                "EXECUTOR_ENABLED": "true",
                "EXECUTOR_MODE": "local",
                "EXECUTOR_ALLOW_INSECURE_LOCAL": "true" if self.allow_local else "false",
                "EXECUTOR_LOCAL_GUARD": "true",
                "EXECUTOR_TIMEOUT_SECONDS": str(self.exec_timeout),
                "WORKER_POLL_SECONDS": "0.2",
                "LOG_LEVEL": "warning",
            }
        )
        self.proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"],
            cwd=str(ROOT), env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 40
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"后端退出 code={self.proc.returncode}")
            try:
                if httpx.get(f"{self.base}/api/health", timeout=2).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.4)
        raise RuntimeError("后端启动超时")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def submit(base: str, *, models: list[str], question: str, max_retries: int = 3,
           timeout: int = 240) -> dict:
    with httpx.Client(timeout=60) as client:
        token = client.post(f"{base}/api/auth/session", json={}).json().get("token", "")
        headers = {"Authorization": f"Bearer {token}"}
        up = client.post(
            f"{base}/api/files", headers=headers,
            files={"file": ("capm_monthly.csv", make_csv(), "text/csv")},
            data={"kind": "data"},
        )
        up.raise_for_status()
        created = client.post(f"{base}/api/experiment", headers=headers, json={
            "question": {"text": question},
            "data_files": [{"file_id": up.json()["file_id"]}],
            "models": models,
            "options": {"max_retries": max_retries},
        })
        created.raise_for_status()
        exp_id = created.json().get("experiment_id") or created.json().get("id")
        deadline = time.time() + timeout
        snap: dict = {}
        while time.time() < deadline:
            snap = client.get(f"{base}/api/experiment/{exp_id}", headers=headers).json()
            status = snap.get("status") or (snap.get("experiment") or {}).get("status")
            if status in {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}:
                snap["_id"] = exp_id
                return snap
            time.sleep(0.4)
        raise RuntimeError(f"任务 {exp_id} 未在 {timeout}s 内结束：{json.dumps(snap, ensure_ascii=False)[:300]}")


def db_calls(db_path: Path, exp_id: str = "") -> list[dict]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        if exp_id:
            rows = con.execute(
                "SELECT * FROM model_calls WHERE experiment_id=? ORDER BY id", (exp_id,)
            ).fetchall()
        else:
            rows = con.execute("SELECT * FROM model_calls ORDER BY id").fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def steps_of(run: dict) -> dict:
    return {s.get("key"): s for s in (run.get("steps") or [])}


def run_of(snap: dict, model_id: str) -> dict:
    for run in snap.get("models") or []:
        if run.get("model_id") == model_id:
            return run
    return {}


# --------------------------------------------------------------------------
# 场景
# --------------------------------------------------------------------------
def scenario_one_fix(be: Backend) -> dict:
    print("\n=== 场景 1：一次修复成功（首次运行时错误 → 修好 → A10 判完成） ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    StubState.fix["stub-deepseek"] = [fix_ok(CODE_OK)]
    StubState.decide["stub-deepseek"] = [REVISE, DONE]

    snap = submit(be.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
    run = run_of(snap, "deepseek")
    steps = steps_of(run)
    attempts = run.get("attempts") or []

    check("1 终态 partial（代码跑通+判断完成，答案属 A13）", snap.get("status") == "partial", str(snap.get("status")))
    check("1 共执行 2 次（初次 + 1 次修复）", len(attempts) == 2, str(len(attempts)))
    check("1 首次执行失败且保留了真实 stderr",
          attempts[0]["status"] == "failed" and "no_such_column" in (attempts[0]["stderr"] or ""))
    check("1 首次代码原样保留", "no_such_column" in attempts[0]["code"])
    check("1 修复代码是新的一条 attempt", attempts[1]["code"].strip().startswith("import json")
          and attempts[1].get("generated_by") == "fix")
    check("1 修复 attempt 记录了解释与改动点",
          "括号" in (attempts[1].get("fix_explanation") or "")
          and attempts[1].get("fix_changed_points"))
    check("1 修复 attempt 记录了真实执行结果",
          attempts[1]["status"] == "success" and attempts[1]["exit_code"] == 0
          and attempts[1].get("executed_at") and attempts[1].get("exec_duration_ms") is not None)
    check("1 两次执行各有自己的 A10 决策",
          (attempts[0].get("decision") or {}).get("decision") == "needs_revision"
          and (attempts[1].get("decision") or {}).get("decision") == "completed")
    corr = attempts[-1].get("correction") or {}
    check("1 纠错状态=修正后任务完成", corr.get("status") == "repaired", str(corr.get("status")))
    check("1 记录重试次数 1/3", corr.get("retry_count") == 1 and corr.get("max_retries") == 3)
    check("1 fix_code 步骤 done", steps.get("fix_code", {}).get("status") == "done",
          str(steps.get("fix_code", {}).get("status")))

    fixes = StubState.of_kind("fix")
    check("1 只发出 1 次修复请求", len(fixes) == 1, str(len(fixes)))
    if fixes:
        prompt = fixes[0]["prompt"]
        check("1 修复提示词含真实 traceback", "no_such_column" in prompt or "KeyError" in prompt)
        check("1 修复提示词含退出码", "退出码：1" in prompt)
        check("1 修复提示词含原始题目", "CAPM" in prompt)
        check("1 修复提示词含首次代码", "read_csv" in prompt)
        check("1 修复提示词含 A10 判断", "needs_revision" in prompt)
        check("1 修复提示词含数据文件真名", "capm_monthly.csv" in prompt)
        check("1 修复提示词含额度说明（第 1 次 / 最多 3 次）",
              "第 1 次自动修正" in prompt and "最大重试次数：3" in prompt)
        check("1 修复提示词不含 API Key", STUB_KEY not in prompt)
    check("1 决策调用 2 次（每次执行后都重新判断）", len(StubState.of_kind("decision")) == 2,
          str(len(StubState.of_kind("decision"))))

    calls = db_calls(be.db_path, snap["_id"])
    purposes = [c["purpose"] for c in calls]
    check("1 落库顺序 generate_code → decide → fix_code → decide",
          purposes == ["generate_code", "decide", "fix_code", "decide"], str(purposes))
    fix_row = next((c for c in calls if c["purpose"] == "fix_code"), None)
    check("1 fix_code 调用记录 ok 且带版本", bool(fix_row) and fix_row["status"] == "ok"
          and str(fix_row["prompt_version"]).startswith("fix-v"))
    check("1 fix_code 调用记录保存了修复后代码", bool(fix_row) and "import json" in (fix_row["code"] or ""))
    return snap


def scenario_two_fixes(be: Backend) -> dict:
    print("\n=== 场景 2：两次修复成功（共 3 次执行 / 2 次重试） ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    StubState.fix["stub-deepseek"] = [fix_ok(CODE_RUNTIME2, "换掉了不存在的列名"),
                                      fix_ok(CODE_OK, "修掉了窗口长度计算错误")]
    StubState.decide["stub-deepseek"] = [REVISE, REVISE, DONE]

    snap = submit(be.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
    run = run_of(snap, "deepseek")
    attempts = run.get("attempts") or []

    check("2 一共执行 3 次", len(attempts) == 3, str(len(attempts)))
    check("2 三次代码各不相同且都保留",
          len({a["code"] for a in attempts}) == 3)
    check("2 第 2 次是新的真实运行时错误", "ValueError" in (attempts[1]["stderr"] or ""),
          (attempts[1]["stderr"] or "")[-80:])
    check("2 第 3 次执行成功", attempts[2]["status"] == "success" and attempts[2]["exit_code"] == 0)
    check("2 三次都有独立 stdout/stderr 字段",
          all("stdout" in a and "stderr" in a for a in attempts))
    check("2 三次各有自己的 A10 决策",
          [((a.get("decision") or {}).get("decision")) for a in attempts]
          == ["needs_revision", "needs_revision", "completed"],
          str([(a.get("decision") or {}).get("decision") for a in attempts]))
    corr = attempts[-1].get("correction") or {}
    check("2 重试次数=2，最大=3", corr.get("retry_count") == 2 and corr.get("max_retries") == 3)
    check("2 纠错状态=修正后任务完成", corr.get("status") == "repaired")
    check("2 只发出 2 次修复请求", len(StubState.of_kind("fix")) == 2, str(len(StubState.of_kind("fix"))))
    check("2 第 2 次修复提示词里能看到第 1 次的失败原因",
          "ValueError" in StubState.of_kind("fix")[1]["prompt"]
          or "故意制造" in StubState.of_kind("fix")[1]["prompt"])
    return snap


def scenario_max_retries(be: Backend) -> None:
    print("\n=== 场景 3：连续可修错误直到用尽 3 次重试 ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    # 每次“修复”都还是错的（运行时错 → 另一个运行时错 → 运行时错），A10 一直判 needs_revision
    StubState.fix["stub-deepseek"] = [
        fix_ok(CODE_RUNTIME2, "第 1 次修复"),
        fix_ok(CODE_RUNTIME, "第 2 次修复"),
        fix_ok(CODE_RUNTIME2, "第 3 次修复"),
        fix_ok(CODE_OK, "第 4 次修复（不应该被用到）"),
    ]
    StubState.decide["stub-deepseek"] = [REVISE]

    snap = submit(be.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
    run = run_of(snap, "deepseek")
    attempts = run.get("attempts") or []
    steps = steps_of(run)

    check("3 最多执行 4 次（初次 + 3 次重试）", len(attempts) == 4, str(len(attempts)))
    check("3 只发出 3 次修复请求（绝无第 4 次）", len(StubState.of_kind("fix")) == 3,
          str(len(StubState.of_kind("fix"))))
    corr = attempts[-1].get("correction") or {}
    check("3 纠错状态=达到最大重试次数", corr.get("status") == "max_retries", str(corr.get("status")))
    check("3 重试次数=3/3", corr.get("retry_count") == 3 and corr.get("max_retries") == 3)
    check("3 终态不是成功", snap.get("status") in {"failed", "error"}, str(snap.get("status")))
    check("3 任务原因写明达到上限", "达到最大重试次数" in (run.get("error") or "") or "重试" in (snap.get("error") or ""),
          (run.get("error") or snap.get("error") or "")[:120])
    check("3 fix_code 步骤标 err 并说明上限", steps.get("fix_code", {}).get("status") == "err"
          and "重试" in (steps.get("fix_code", {}).get("message") or ""),
          (steps.get("fix_code", {}).get("message") or "")[:80])
    check("3 每次执行后的决策都保留了", all(a.get("decision") for a in attempts))


def scenario_cannot(be: Backend) -> None:
    print("\n=== 场景 4：模型返回 cannot_repair ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    StubState.fix["stub-deepseek"] = [fix_cannot()]
    StubState.decide["stub-deepseek"] = [REVISE]

    snap = submit(be.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
    run = run_of(snap, "deepseek")
    attempts = run.get("attempts") or []
    steps = steps_of(run)

    check("4 只执行 1 次（无效代码不执行）", len(attempts) == 1, str(len(attempts)))
    check("4 只请求 1 次修复", len(StubState.of_kind("fix")) == 1)
    corr = attempts[-1].get("correction") or {}
    check("4 纠错状态=cannot_repair", corr.get("status") == "cannot_repair", str(corr.get("status")))
    last_fix = corr.get("last_fix") or {}
    check("4 保存了模型返回内容与原因",
          last_fix.get("explanation") and last_fix.get("unresolved_issues"))
    check("4 fix_code 步骤标 err 并写明无法修复",
          steps.get("fix_code", {}).get("status") == "err"
          and "无法" in (steps.get("fix_code", {}).get("message") or ""),
          (steps.get("fix_code", {}).get("message") or "")[:80])
    check("4 终态不是成功", snap.get("status") in {"failed", "error"}, str(snap.get("status")))


def scenario_api_fail(be: Backend) -> None:
    print("\n=== 场景 5：修复阶段 API 401（不伪装成代码错误） ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    StubState.fix["stub-deepseek"] = [fix_ok(CODE_OK)]
    StubState.fix_http["stub-deepseek"] = [401]
    StubState.decide["stub-deepseek"] = [REVISE]

    snap = submit(be.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
    run = run_of(snap, "deepseek")
    attempts = run.get("attempts") or []

    check("5 只执行 1 次（没有代码可执行）", len(attempts) == 1, str(len(attempts)))
    check("5 只请求 1 次（不无限重试模型请求）", len(StubState.of_kind("fix")) == 1,
          str(len(StubState.of_kind("fix"))))
    corr = attempts[-1].get("correction") or {}
    check("5 纠错状态=修正调用失败", corr.get("status") == "repair_failed", str(corr.get("status")))
    check("5 原因写明鉴权失败，而不是代码错误",
          "鉴权失败" in (corr.get("reason") or ""), (corr.get("reason") or "")[:80])
    calls = db_calls(be.db_path, snap["_id"])
    fix_row = next((c for c in calls if c["purpose"] == "fix_code"), None)
    check("5 调用记录 status=error 且记 error_code=auth",
          bool(fix_row) and fix_row["status"] == "error" and fix_row["error_code"] == "auth",
          str(fix_row and (fix_row["status"], fix_row["error_code"])))
    check("5 终态失败/错误", snap.get("status") in {"failed", "error"}, str(snap.get("status")))


def scenario_infra(be_infra: Backend) -> None:
    print("\n=== 场景 6：执行基础设施错误（不进自动纠错） ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_OK]
    StubState.fix["stub-deepseek"] = [fix_ok(CODE_OK)]
    StubState.decide["stub-deepseek"] = [DONE]

    snap = submit(be_infra.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
    run = run_of(snap, "deepseek")
    attempts = run.get("attempts") or []
    steps = steps_of(run)

    check("6 执行器拒绝不安全的 local 模式（infra_error）",
          attempts and attempts[0]["status"] == "infra_error", str(attempts and attempts[0]["status"]))
    check("6 一次修复请求都没有发出", len(StubState.of_kind("fix")) == 0, str(len(StubState.of_kind("fix"))))
    check("6 决策调用 0 次（环境故障不判断完成度）", len(StubState.of_kind("decision")) == 0,
          str(len(StubState.of_kind("decision"))))
    check("6 fix_code 步骤为 skipped", steps.get("fix_code", {}).get("status") == "skipped",
          str(steps.get("fix_code", {}).get("status")))
    corr = attempts[-1].get("correction") or {}
    check("6 纠错状态=执行环境故障", corr.get("status") in {"infra_error", ""}, str(corr.get("status")))
    check("6 终态 error", snap.get("status") == "error", str(snap.get("status")))


def scenario_run_ok_but_incomplete(be: Backend) -> None:
    print("\n=== 场景 7：代码跑通但 A10 判 needs_revision 且可修 ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_OK]
    StubState.fix["stub-deepseek"] = [fix_ok(CODE_OK_V2, "补上题目要求的 t 统计量")]
    StubState.decide["stub-deepseek"] = [
        decision("needs_revision", "只输出了行数，没有 beta 的 t 检验", ["尚未给出 beta 的 t 统计量"]),
        DONE,
    ]

    snap = submit(be.base, models=["deepseek"], question="估计 CAPM 的 beta 并给出 t 检验。")
    run = run_of(snap, "deepseek")
    attempts = run.get("attempts") or []

    check("7 首次执行其实成功了", attempts[0]["status"] == "success" and attempts[0]["exit_code"] == 0)
    check("7 仍然触发了修复（exit_code=0 不是判据）", len(attempts) == 2 and len(StubState.of_kind("fix")) == 1,
          f"{len(attempts)}/{len(StubState.of_kind('fix'))}")
    check("7 修复代码重新执行成功", attempts[1]["status"] == "success")
    check("7 修复后 A10 判完成", (attempts[1].get("decision") or {}).get("decision") == "completed")
    corr = attempts[-1].get("correction") or {}
    check("7 纠错状态=修正后任务完成", corr.get("status") == "repaired")
    check("7 决策调用 2 次（每次执行后都判）", len(StubState.of_kind("decision")) == 2)


def scenario_first_time_ok(be: Backend) -> None:
    print("\n=== 场景 8：首次就完成（不触发 A11） ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_OK]
    StubState.decide["stub-deepseek"] = [DONE]

    snap = submit(be.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
    run = run_of(snap, "deepseek")
    attempts = run.get("attempts") or []
    steps = steps_of(run)

    check("8 只有 1 次执行", len(attempts) == 1, str(len(attempts)))
    check("8 零次修复请求", len(StubState.of_kind("fix")) == 0, str(len(StubState.of_kind("fix"))))
    corr = attempts[-1].get("correction") or {}
    check("8 纠错状态=无需修正", corr.get("status") == "not_needed", str(corr.get("status")))
    check("8 fix_code 步骤标 done 且写明已完成（没有多干活）",
          steps.get("fix_code", {}).get("status") == "done"
          and "已完成" in (steps.get("fix_code", {}).get("message") or ""),
          str(steps.get("fix_code", {}).get("status")))
    check("8 决策调用只有 1 次", len(StubState.of_kind("decision")) == 1)
    check("8 终态 partial", snap.get("status") == "partial", str(snap.get("status")))


def scenario_multi_model(be: Backend) -> None:
    print("\n=== 场景 9：多模型各自独立纠错 ===")
    StubState.reset()
    # deepseek：运行时错 → 修好 → 完成（1 次重试）
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    StubState.fix["stub-deepseek"] = [fix_ok(CODE_OK)]
    StubState.decide["stub-deepseek"] = [REVISE, DONE]
    # qwen：一次就跑通并完成（0 次重试）
    StubState.codegen["stub-qwen"] = [CODE_OK_V2]
    StubState.decide["stub-qwen"] = [DONE]

    snap = submit(be.base, models=["deepseek", "qwen"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
    ds = run_of(snap, "deepseek")
    qw = run_of(snap, "qwen")

    check("9 deepseek 执行 2 次、qwen 执行 1 次",
          len(ds.get("attempts") or []) == 2 and len(qw.get("attempts") or []) == 1,
          f'{len(ds.get("attempts") or [])}/{len(qw.get("attempts") or [])}')
    check("9 qwen 没有修复代码（attempts 里没有 fix）",
          all(a.get("generated_by") != "fix" for a in qw.get("attempts") or []))
    check("9 deepseek 的修复代码没有流到 qwen",
          all("import json\nimport pandas as pd\n\ndf = pd.read_csv" != (a["code"] or "").strip()
              for a in qw.get("attempts") or []))
    check("9 两者各自的重试次数独立",
          (ds["attempts"][-1].get("correction") or {}).get("retry_count") == 1
          and (qw["attempts"][-1].get("correction") or {}).get("retry_count") == 0)
    check("9 两者各自决策正确",
          (ds["attempts"][-1].get("decision") or {}).get("decision") == "completed"
          and (qw["attempts"][-1].get("decision") or {}).get("decision") == "completed")
    fixes = StubState.of_kind("fix")
    check("9 只有 deepseek 发出修复请求", len(fixes) == 1 and fixes[0]["model"] == "stub-deepseek",
          str([f["model"] for f in fixes]))
    check("9 deepseek 的修复提示词里没有 qwen 的代码", "np.polyfit" not in fixes[0]["prompt"])
    calls = db_calls(be.db_path, snap["_id"])
    fix_models = {c["model_id"] for c in calls if c["purpose"] == "fix_code"}
    check("9 数据库里 fix_code 只属于 deepseek", fix_models == {"deepseek"}, str(fix_models))


def scenario_history(be: Backend, snap: dict) -> None:
    print("\n=== 场景 10：历史记录完整性（查库） ===")
    con = sqlite3.connect(be.db_path)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT attempts_json, status FROM model_runs WHERE experiment_id=? AND model_id='deepseek'",
            (snap["_id"],),
        ).fetchone()
    finally:
        con.close()
    attempts = json.loads(row["attempts_json"]) if row else []
    check("10 数据库里保存了全部 3 次尝试", len(attempts) == 3, str(len(attempts)))
    check("10 首次代码没有被覆盖", "no_such_column" in (attempts[0]["code"] if attempts else ""))
    check("10 每次都保存 exit_code", all(a.get("exit_code") is not None for a in attempts))
    check("10 每次都保存 stdout/stderr 字段", all("stdout" in a and "stderr" in a for a in attempts))
    check("10 每次都保存 A10 决策", all(a.get("decision") for a in attempts))
    check("10 每条都有执行时间", all(a.get("executed_at") for a in attempts))
    last = attempts[-1] if attempts else {}
    corr = last.get("correction") or {}
    check("10 重试次数准确（2/3）", corr.get("retry_count") == 2 and corr.get("max_retries") == 3)
    check("10 最终结果对应最后一次执行",
          row["status"] == "succeeded" and last.get("status") == "success",
          f'{row and row["status"]}/{last.get("status")}')
    check("10 首次 attempt 带生成耗时、修复 attempt 带修复耗时",
          attempts[0].get("generate_duration_ms") is not None and attempts[1].get("duration_ms") is not None)
    calls = db_calls(be.db_path, snap["_id"])
    check("10 调用记录共有 generate_code + decide×3 + fix_code×2",
          [c["purpose"] for c in calls] == ["generate_code", "decide", "fix_code", "decide", "fix_code", "decide"],
          str([c["purpose"] for c in calls]))


def main() -> int:
    print("=" * 74)
    print("A11 自动纠错 · 端到端测试（桩模型服务 + 真实执行器 + 真实 SQLite）")
    print("=" * 74)
    stub = Stub().start()
    be = Backend(stub.base).start()
    be_infra = Backend(stub.base, allow_local=False).start()
    try:
        scenario_one_fix(be)
        scenario_two_fixes(be)
        scenario_max_retries(be)
        scenario_cannot(be)
        scenario_api_fail(be)
        scenario_infra(be_infra)
        scenario_run_ok_but_incomplete(be)
        scenario_first_time_ok(be)
        scenario_multi_model(be)
        # 场景 10 复用场景 2 的任务，避免重复等待
        StubState.reset()
        StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
        StubState.fix["stub-deepseek"] = [fix_ok(CODE_RUNTIME2, "换掉了不存在的列名"),
                                          fix_ok(CODE_OK, "修掉了窗口长度计算错误")]
        StubState.decide["stub-deepseek"] = [REVISE, REVISE, DONE]
        snap = submit(be.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta。")
        scenario_history(be, snap)
    finally:
        be.stop()
        be_infra.stop()
        stub.stop()

    print("-" * 74)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        for name in FAILED:
            print("  失败：" + name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
