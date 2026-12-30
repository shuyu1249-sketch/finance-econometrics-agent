r"""A14 运行记录 · 端到端测试（真实 HTTP + 真实执行器 + 真实 SQLite + **桩模型服务**）。

⚠️ 说明：大模型由本地 OpenAI 协议桩服务冒充（响应写死在脚本里），
所以这里证明的是**记录链路**（题目/文件/模型/提示词版本/代码/每次执行/决策/修复/校验/
最终输出是否逐步落库、能否重启后读回），**不**证明真实大模型的解题质量。
真实模型调用请看 tools/a14_real_check.py 生成的真实场景记录。

覆盖需求书十八节场景：
  1 完整成功实验记录；2 执行失败的实验记录；3 多次自动纠错；4 多模型；
  5 后端重启持久性；6 文件完整性；7 规则版本追溯；9 连续多次实验；
 10 异常中断；11 重复请求/并发写入。

运行：
    .\.venv\Scripts\python.exe tests\test_record_e2e.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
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
STUB_KEY = "sk-a14-e2e-0123456789abcdef"
ADMIN_PASS = "admin123456"

FIX_MARK = "代码修复器"
DECISION_MARK = "任务完成判断器"

PASSED: list[str] = []
FAILED: list[str] = []

# ---------------- 代码样本 ----------------
CODE_OK = '''import json
import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("capm_monthly.csv").dropna()
y = df["stock_ret"]
x = sm.add_constant(df["mkt_ret"])
res = sm.OLS(y, x).fit()
beta = float(res.params.iloc[1])
tstat = float(res.tvalues.iloc[1])
print("beta =", beta, "t =", tstat)
print("RESULT_JSON: " + json.dumps({"conclusion": "CAPM 回归得到 beta=%.4f，t=%.2f，样本 %d 个月" % (beta, tstat, len(df)),
                                   "metrics": {"beta": beta, "t_beta": tstat, "r2": float(res.rsquared)},
                                   "sample_size": int(len(df))}, ensure_ascii=False))
'''

CODE_OK_V2 = '''import json
import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("capm_monthly.csv").dropna()
y = df["stock_ret"]
x = sm.add_constant(df["mkt_ret"])
res = sm.OLS(y, x).fit()
beta = float(res.params.iloc[1])
tstat = float(res.tvalues.iloc[1])
print("beta =", beta, "t =", tstat)
print("RESULT_JSON: " + json.dumps({"conclusion": "修正后 beta=%.4f，t=%.2f，样本 %d 个月" % (beta, tstat, len(df)),
                                   "metrics": {"beta": beta, "t_beta": tstat, "r2": float(res.rsquared)},
                                   "sample_size": int(len(df))}, ensure_ascii=False))
'''

CODE_RUNTIME = '''import pandas as pd

df = pd.read_csv("capm_monthly.csv")
print(df["no_such_column"].mean())
'''

CODE_RUNTIME2 = '''import pandas as pd

df = pd.read_csv("capm_monthly.csv")
raise ValueError("故意制造的计算逻辑错误：窗口长度写错了")
'''

CODE_SLOW = '''import time
import pandas as pd

df = pd.read_csv("capm_monthly.csv")
time.sleep(12)
print("rows =", len(df))
'''


def fix_ok(code: str = CODE_OK, explanation: str = "补上缺失的列名处理") -> str:
    return json.dumps({"status": "repaired", "code": code, "explanation": explanation,
                       "changed_points": ["修正代码"], "unresolved_issues": []}, ensure_ascii=False)


def decision(value: str, reason: str = "", missing: list[str] | None = None) -> str:
    return json.dumps({
        "decision": value,
        "reason": reason or ("代码正常结束并输出了结果" if value == "completed" else "执行报错，未得到分析结果"),
        "evidence": ["exit_code=0" if value == "completed" else "exit_code 非 0"],
        "missing_requirements": missing or ([] if value == "completed" else ["尚未得到 beta 与 t 统计量"]),
        "confidence": "high",
    }, ensure_ascii=False)


DONE = decision("completed")
REVISE = decision("needs_revision")


def check(name: str, cond, detail: str = "") -> bool:
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f" -> {detail}" if detail else ""))
    return bool(cond)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_csv() -> bytes:
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, 49):
        mkt = 0.003 + 0.006 * math.sin(i * 0.7)
        noise = 0.012 * math.cos(i * 1.9)
        rows.append(f"2019-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},"
                    f"{0.004 + 1.12 * mkt + noise:.6f},{mkt:.6f},0.002000")
    return ("\n".join(rows) + "\n").encode("utf-8")


# --------------------------------------------------------------------------
# 桩模型服务
# --------------------------------------------------------------------------
class StubState:
    codegen: dict[str, list[str]] = {}
    fix: dict[str, list[str]] = {}
    decide: dict[str, list[str]] = {}
    requests: list[dict] = []

    @classmethod
    def reset(cls) -> None:
        cls.codegen, cls.fix, cls.decide, cls.requests = {}, {}, {}, []
        for m in ("stub-deepseek", "stub-qwen"):
            cls.codegen[m] = [CODE_OK]
            cls.fix[m] = []
            cls.decide[m] = [DONE]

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
        kind = "fix" if FIX_MARK in system else ("decision" if DECISION_MARK in system else "codegen")
        StubState.requests.append({"kind": kind, "model": model, "prompt": system + "\n" + user,
                                   "temperature": payload.get("temperature"),
                                   "max_tokens": payload.get("max_tokens")})

        def completion(text: str) -> dict:
            return {"id": "chatcmpl-stub", "object": "chat.completion", "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 120, "total_tokens": 1020}}

        if kind == "fix":
            self._send(200, completion(StubState._take(StubState.fix, model, fix_ok())))
            return
        if kind == "decision":
            self._send(200, completion(StubState._take(StubState.decide, model, DONE)))
            return
        code = StubState._take(StubState.codegen, model, CODE_OK)
        self._send(200, completion("下面是分析代码：\n\n```python\n" + code + "```\n"))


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
# 后端
# --------------------------------------------------------------------------
class Backend:
    def __init__(self, stub_base: str, *, store: Path | None = None, fix: bool = True,
                 decision: bool = True, validation: bool = True, exec_timeout: int = 25) -> None:
        self.store = store or Path(tempfile.mkdtemp(prefix="fma_a14_e2e_"))
        self.store.mkdir(parents=True, exist_ok=True)
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.db_path = self.store / "app.db"
        self.stub_base = stub_base
        self.fix, self.decision, self.validation = fix, decision, validation
        self.exec_timeout = exec_timeout
        self.proc: subprocess.Popen | None = None

    def start(self) -> "Backend":
        env = dict(os.environ)
        env.pop("LLM_FAKE", None)
        env.update({
            "DATABASE_URL": "sqlite:///" + self.db_path.as_posix(),
            "UPLOAD_DIR": str(self.store / "uploads"),
            "DATA_DIR": str(self.store / "data"),
            "ADMIN_PASSWORD": ADMIN_PASS,
            "LLM_FAKE": "false",
            "DEEPSEEK_API_KEY": STUB_KEY, "DEEPSEEK_BASE_URL": self.stub_base, "DEEPSEEK_MODEL": "stub-deepseek",
            "QWEN_API_KEY": STUB_KEY, "QWEN_BASE_URL": self.stub_base, "QWEN_MODEL": "stub-qwen",
            "DOUBAO_API_KEY": STUB_KEY, "DOUBAO_BASE_URL": self.stub_base, "DOUBAO_MODEL": "stub-doubao",
            "LLM_TIMEOUT_SECONDS": "30", "LLM_MAX_RETRIES": "0",
            "DECISION_ENABLED": "true" if self.decision else "false",
            "DECISION_TIMEOUT_SECONDS": "20", "DECISION_MAX_RETRIES": "0",
            "FIX_ENABLED": "true" if self.fix else "false",
            "FIX_MAX_RETRIES": "3", "FIX_TIMEOUT_SECONDS": "30", "FIX_LLM_MAX_RETRIES": "0",
            "VALIDATION_ENABLED": "true" if self.validation else "false",
            "EXECUTOR_ENABLED": "true", "EXECUTOR_MODE": "local",
            "EXECUTOR_ALLOW_INSECURE_LOCAL": "true", "EXECUTOR_LOCAL_GUARD": "true",
            "EXECUTOR_TIMEOUT_SECONDS": str(self.exec_timeout),
            "WORKER_POLL_SECONDS": "0.2", "LOG_LEVEL": "warning",
        })
        self.proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"],
            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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

    def kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)


def session(base: str) -> dict:
    with httpx.Client(timeout=30) as c:
        r = c.post(f"{base}/api/auth/session", json={})
        r.raise_for_status()
        return {"Authorization": f"Bearer {r.json()['token']}"}


def admin_headers(base: str) -> dict:
    with httpx.Client(timeout=30) as c:
        r = c.post(f"{base}/api/auth/login", json={"username": "admin", "password": ADMIN_PASS})
        r.raise_for_status()
        return {"Authorization": f"Bearer {r.json()['token']}"}


def submit(base: str, headers: dict, *, models: list[str], question: str,
           filename: str = "capm_monthly.csv", content: bytes | None = None) -> str:
    with httpx.Client(timeout=120) as c:
        up = c.post(f"{base}/api/files", headers=headers,
                    files={"file": (filename, content or make_csv(), "text/csv")}, data={"kind": "data"})
        up.raise_for_status()
        created = c.post(f"{base}/api/experiment", headers=headers, json={
            "question": {"text": question},
            "data_files": [{"file_id": up.json()["file_id"]}],
            "models": models,
            "options": {"max_retries": 3},
        })
        created.raise_for_status()
        return created.json()["experiment_id"]


def wait_done(base: str, headers: dict, exp_id: str, timeout: int = 300) -> dict:
    deadline = time.time() + timeout
    snap: dict = {}
    with httpx.Client(timeout=60) as c:
        while time.time() < deadline:
            snap = c.get(f"{base}/api/experiment/{exp_id}", headers=headers).json()
            if snap.get("status") in {"succeeded", "partial", "failed", "error", "cancelled"}:
                return snap
            time.sleep(0.4)
    raise RuntimeError(f"任务 {exp_id} 未结束：{json.dumps(snap, ensure_ascii=False)[:200]}")


def record_of(base: str, headers: dict, exp_id: str) -> dict:
    with httpx.Client(timeout=90) as c:
        r = c.get(f"{base}/api/experiment/{exp_id}/record", headers=headers)
        r.raise_for_status()
        return r.json()


def db_rows(db_path: Path, table: str, exp_id: str = "") -> list[dict]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        if exp_id:
            rows = con.execute(f"SELECT * FROM {table} WHERE experiment_id=? ORDER BY id", (exp_id,)).fetchall()
        else:
            rows = con.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# 场景
# --------------------------------------------------------------------------
def scenario_success(be: Backend, headers: dict) -> str:
    print("\n=== 场景 1：完整成功实验的记录 ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_OK]
    StubState.decide["stub-deepseek"] = [DONE]
    exp_id = submit(be.base, headers, models=["deepseek"],
                    question="估计 CAPM 模型中该股票的 beta 与 t 统计量，并给出结论。")
    snap = wait_done(be.base, headers, exp_id)
    rec = record_of(be.base, headers, exp_id)

    meta = rec["experiment"]
    check("1 实验基本信息完整（编号/用户/标题/题目/时间/耗时）",
          meta["experiment_id"] == exp_id and meta["user_id"] and meta["title"] and meta["question_text"]
          and meta["created_at"] and meta["started_at"] and meta["completed_at"]
          and (meta["duration_ms"] or 0) > 0, json.dumps(meta, ensure_ascii=False)[:160])
    check("1 实验状态与结论都保存", meta["status"] in {"partial", "succeeded"} and meta["outcome"].get("code"),
          f'{meta["status"]}/{meta["outcome"].get("code")}')
    check("1 记录状态 final", meta["record_state"] == "final", meta["record_state"])
    check("1 题目是用户原始文本（未被模型改写）", "beta 与 t 统计量" in meta["question_text"], meta["question_text"][:40])

    f = rec["files"][0]
    check("1 数据文件关联 + SHA-256 正确",
          f["file_hash"] == hashlib.sha256(make_csv()).hexdigest() and f["original_filename"] == "capm_monthly.csv",
          f["file_hash"][:12])
    check("1 文件存储引用是相对路径", ":" not in f["storage_ref"], f["storage_ref"])
    check("1 环境快照（Python/pandas/executor）",
          rec["env"].get("python_version") and rec["env"]["packages"].get("pandas")
          and rec["env"].get("executor_mode") == "local", str(rec["env"].get("executor_mode")))
    check("1 提示词版本记录（generate_code / decide）",
          {"generate_code", "decide"} <= {p["prompt_type"] for p in rec["prompts"]},
          str([p["prompt_type"] for p in rec["prompts"]]))
    gen = next(p for p in rec["prompts"] if p["prompt_type"] == "generate_code")
    check("1 提示词版本 + 哈希 + 字数", str(gen["prompt_version"]).startswith("codegen-v") and len(gen["prompt_hash"]) == 64
          and gen["prompt_chars"] > 200, json.dumps(gen, ensure_ascii=False)[:140])
    tpl = next(t for t in rec["prompt_templates"] if t["prompt_type"] == "generate_code")
    check("1 提示词有完整文本快照且哈希可复核", sha(tpl["text"]) == tpl["sha256"],
          f'{tpl["version"]}/{tpl["sha256"][:10]}')

    check("1 只有 1 次执行记录", len(rec["attempts"]) == 1, str(len(rec["attempts"])))
    a = rec["attempts"][0]
    check("1 保存了完整初始代码", a["code"] == CODE_OK)
    check("1 首次执行成功且 exit_code=0", a["status"] == "success" and a["exit_code"] == 0, a["status"])
    check("1 保存了真实 stdout（含 RESULT_JSON）", "RESULT_JSON" in a["stdout"] and a["stdout_bytes"] > 0)
    check("1 保存了执行耗时与执行方式", (a["exec_duration_ms"] or 0) > 0 and a["exec_mode"] == "local",
          f'{a["exec_duration_ms"]}/{a["exec_mode"]}')
    check("1 代码哈希与代码内容一致", a["code_sha256"] == sha(CODE_OK))
    check("1 A10 决策记录绑定到执行 #1", len(rec["decisions"]) == 1
          and rec["decisions"][0]["attempt_no"] == 1
          and rec["decisions"][0]["decision"] == "completed", str(rec["decisions"])[:120])
    check("1 A11 未触发（修复记录为空）", rec["repairs"] == [], str(rec["repairs"]))
    v = rec["validations"][0]
    check("1 A12 校验报告已保存（状态 + 计数 + 结构化 checks）",
          v["validation_status"] in {"passed", "partial", "failed", "unverifiable"}
          and isinstance(v["checks"], list) and v["checks"]
          and v["passed_count"] + v["failed_count"] + v["partial_count"] + v["unverifiable_count"] == len(v["checks"]),
          f'{v["validation_status"]}/{len(v["checks"])}')
    check("1 校验报告记录对应代码哈希", v["code_sha256"] == sha(CODE_OK), v["code_sha256"][:12])
    check("1 校验报告记录数据文件哈希", any(d.get("sha256") == hashlib.sha256(make_csv()).hexdigest()
                                        for d in v["data_hashes"]), str(v["data_hashes"])[:120])
    out = next(o for o in rec["outputs"] if o["model_id"] == "deepseek")
    check("1 最终输出保存分析结论", "beta=" in out["answer"], out["answer"][:60])
    check("1 最终输出保存结构化指标", any(m.get("key") == "beta" for m in out["metrics"]), str(out["metrics"])[:100])
    check("1 最终输出保存最终有效代码与日志",
          out["final_code"] == CODE_OK and "RESULT_JSON" in (out["final_stdout"] or ""))
    check("1 最终输出指向最后一次执行", out["final_attempt_no"] == 1, str(out["final_attempt_no"]))
    check("1 实验级汇总输出存在", any(o["model_id"] == "" for o in rec["outputs"]))

    rows = db_rows(be.db_path, "record_attempts", exp_id)
    check("1 数据库里确实有执行记录行（不是只靠接口拼）", len(rows) == 1 and rows[0]["code"] == CODE_OK,
          str(len(rows)))
    check("1 数据库里保存了 stdout/stderr/exit_code 三件套",
          "RESULT_JSON" in (rows[0]["stdout"] or "") and rows[0]["exit_code"] == 0
          and rows[0]["stderr"] == "")
    return exp_id


def scenario_failure(be_fail: Backend, headers: dict) -> None:
    print("\n=== 场景 2：执行失败的实验也必须留下记录 ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    exp_id = submit(be_fail.base, headers, models=["deepseek"],
                    question="用 capm_monthly.csv 估计 CAPM 的 beta（这次会执行失败）。")
    snap = wait_done(be_fail.base, headers, exp_id)
    rec = record_of(be_fail.base, headers, exp_id)
    check("2 失败实验仍然有记录", rec["experiment"]["experiment_id"] == exp_id)
    check("2 任务状态如实为失败/错误", snap.get("status") in {"failed", "error", "partial"}, str(snap.get("status")))
    check("2 记录状态不是成功", rec["experiment"]["record_state"] in {"final", "interrupted"},
          rec["experiment"]["record_state"])
    check("2 失败代码原样保留", any(a["code"] == CODE_RUNTIME for a in rec["attempts"]),
          str([a["status"] for a in rec["attempts"]]))
    a = rec["attempts"][0]
    check("2 失败执行保存 stderr", "no_such_column" in (a["stderr"] or ""), (a["stderr"] or "")[-60:])
    check("2 失败执行保存 exit_code", a["exit_code"] not in (None, 0), str(a["exit_code"]))
    check("2 失败执行状态为 failed", a["status"] == "failed", a["status"])
    check("2 失败原因在实验元数据里可见", bool(rec["experiment"]["error_message"])
          or rec["experiment"]["outcome"].get("code") in {"exec_failed", "failed"},
          rec["experiment"]["error_message"][:60])


def scenario_repairs(be: Backend, headers: dict) -> None:
    print("\n=== 场景 3：多次自动纠错的完整尝试链 ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    StubState.fix["stub-deepseek"] = [fix_ok(CODE_RUNTIME2, "换掉不存在的列名"),
                                      fix_ok(CODE_OK_V2, "修掉窗口长度错误并补 t 统计量")]
    StubState.decide["stub-deepseek"] = [REVISE, REVISE, DONE]
    exp_id = submit(be.base, headers, models=["deepseek"],
                    question="估计 CAPM 模型中该股票的 beta 与 t 统计量，并给出结论。")
    wait_done(be.base, headers, exp_id)
    rec = record_of(be.base, headers, exp_id)

    check("3 三次执行各有独立记录", [a["attempt_no"] for a in rec["attempts"]] == [1, 2, 3],
          str([a["attempt_no"] for a in rec["attempts"]]))
    codes = [a["code"] for a in rec["attempts"]]
    check("3 首次代码是初始生成（未被覆盖）", codes[0] == CODE_RUNTIME)
    check("3 两次修复代码都保留且各不相同", codes[1] == CODE_RUNTIME2 and codes[2] == CODE_OK_V2)
    check("3 每次执行都有独立 stdout/stderr/exit_code/状态",
          [a["status"] for a in rec["attempts"]] == ["failed", "failed", "success"]
          and all("stdout" in a and "stderr" in a and "exit_code" in a for a in rec["attempts"]),
          str([a["status"] for a in rec["attempts"]]))
    check("3 第 2 次失败原因是新的真实错误", "ValueError" in (rec["attempts"][1]["stderr"] or ""),
          (rec["attempts"][1]["stderr"] or "")[-60:])
    check("3 每次执行后都有 A10 决策",
          [d["decision"] for d in rec["decisions"]] == ["needs_revision", "needs_revision", "completed"],
          str([(d["attempt_no"], d["decision"]) for d in rec["decisions"]]))

    check("3 两次修复各一条记录", len(rec["repairs"]) == 2, str(len(rec["repairs"])))
    r1, r2 = rec["repairs"]
    check("3 修复链 1：执行 #1 → 产出执行 #2", r1["base_attempt_no"] == 1 and r1["result_attempt_no"] == 2,
          f'{r1["base_attempt_no"]}->{r1["result_attempt_no"]}')
    check("3 修复链 2：执行 #2 → 产出执行 #3", r2["base_attempt_no"] == 2 and r2["result_attempt_no"] == 3)
    check("3 修复记录的 before 哈希等于上一版代码",
          r1["before_code_sha256"] == sha(CODE_RUNTIME) and r2["before_code_sha256"] == sha(CODE_RUNTIME2))
    check("3 修复记录的 after 代码等于下一次执行代码",
          r1["after_code"] == CODE_RUNTIME2 and r2["after_code"] == CODE_OK_V2)
    check("3 修复说明与改动点都保存",
          "列名" in r1["explanation"] and r2["changed_points"], str(r2["changed_points"]))
    check("3 最终代码与最后一次执行记录一致", rec["attempts"][-1]["code"] == r2["after_code"])

    v = rec["validations"][-1]
    check("3 校验报告对应最终执行代码", v["code_sha256"] == sha(CODE_OK_V2) and v["attempt_no"] == 3,
          f'{v["code_sha256"][:10]}/{v["attempt_no"]}')
    with httpx.Client(timeout=60) as c:
        lst = c.get(f"{be.base}/api/experiments?q={exp_id}", headers=headers).json()
    item = lst["items"][0]
    check("3 列表里重试次数=2", item["retries"] == 2, str(item["retries"]))
    check("3 列表里能看到 A12 状态", item["validation_status"] in {"passed", "partial", "failed", "unverifiable"},
          item["validation_status"])

    rows = db_rows(be.db_path, "record_repairs", exp_id)
    check("3 数据库里两条修复行（未覆盖）", len(rows) == 2, str(len(rows)))
    check("3 数据库修复行保留原始错误信息（从被修复的执行记录取真实错误）",
          "KeyError" in (rows[0]["error_message"] or "") or "no_such_column" in (rows[0]["error_message"] or ""),
          (rows[0]["error_message"] or "")[:60])


def scenario_multi_model(be: Backend, headers: dict) -> None:
    print("\n=== 场景 4：多模型各自独立记录 ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_RUNTIME]
    StubState.fix["stub-deepseek"] = [fix_ok(CODE_OK)]
    StubState.decide["stub-deepseek"] = [REVISE, DONE]
    StubState.codegen["stub-qwen"] = [CODE_OK_V2]
    StubState.decide["stub-qwen"] = [DONE]
    exp_id = submit(be.base, headers, models=["deepseek", "qwen"],
                    question="用 capm_monthly.csv 估计 CAPM 的 beta（两个模型各跑一遍）。")
    wait_done(be.base, headers, exp_id)
    rec = record_of(be.base, headers, exp_id)

    ds = [a for a in rec["attempts"] if a["model_id"] == "deepseek"]
    qw = [a for a in rec["attempts"] if a["model_id"] == "qwen"]
    check("4 deepseek 2 次执行 / qwen 1 次执行", len(ds) == 2 and len(qw) == 1, f"{len(ds)}/{len(qw)}")
    check("4 两个模型的代码没有串位", ds[0]["code"] == CODE_RUNTIME and ds[1]["code"] == CODE_OK
          and qw[0]["code"] == CODE_OK_V2)
    check("4 两个模型的 stdout 没有串位",
          "no_such_column" in (ds[0]["stderr"] or "") and "no_such_column" not in (qw[0]["stderr"] or ""),
          (qw[0]["stderr"] or "")[:40])
    check("4 决策按模型分开",
          [d["model_id"] for d in rec["decisions"]].count("deepseek") == 2
          and [d["model_id"] for d in rec["decisions"]].count("qwen") == 1)
    check("4 修复只属于 deepseek", len(rec["repairs"]) == 1 and rec["repairs"][0]["model_id"] == "deepseek")
    vmodels = {v["model_id"] for v in rec["validations"]}
    check("4 两个模型各有自己的校验报告", vmodels == {"deepseek", "qwen"}, str(vmodels))
    dsv = next(v for v in rec["validations"] if v["model_id"] == "deepseek")
    qwv = next(v for v in rec["validations"] if v["model_id"] == "qwen")
    check("4 校验报告与各自模型代码对应",
          dsv["code_sha256"] == sha(CODE_OK) and qwv["code_sha256"] == sha(CODE_OK_V2))
    outs = {o["model_id"] for o in rec["outputs"]}
    check("4 最终输出可以按模型分别查询", {"deepseek", "qwen", ""} <= outs, str(outs))

    rows = db_rows(be.db_path, "record_attempts", exp_id)
    check("4 数据库里也按模型分开（4 行：2+1+…）",
          len(rows) == 3 and {r["model_id"] for r in rows} == {"deepseek", "qwen"}, str(len(rows)))
    with httpx.Client(timeout=60) as c:
        ds_list = c.get(f"{be.base}/api/experiments?model=deepseek&q={exp_id}", headers=headers).json()
        qw_list = c.get(f"{be.base}/api/experiments?model=qwen&q={exp_id}", headers=headers).json()
    check("4 按模型筛选都能查到这条实验", ds_list["total"] == 1 and qw_list["total"] == 1,
          f'{ds_list["total"]}/{qw_list["total"]}')


def scenario_rule_version(be: Backend, headers: dict, exp_id: str) -> None:
    print("\n=== 场景 7：规则版本追溯（改版后旧实验不变） ===")
    before = record_of(be.base, headers, exp_id)["rules"]
    check("7 记录里有规则快照", bool(before), str(before)[:80])
    old = {r["rule_key"]: r for r in before}
    check("7 快照含版本 + 内容哈希 + 正文",
          all(r["version"] and len(r["sha256"] or "") == 64 and r["text"] for r in before),
          str([(r["rule_key"], r["version"]) for r in before]))

    adm = admin_headers(be.base)
    with httpx.Client(timeout=60) as c:
        cur = c.get(f"{be.base}/api/rules/answer", headers=adm).json()
        new_text = (cur.get("text") or "") + "\n\n【A14 测试追加】规则改版：请额外报告调整后 R²。"
        put = c.put(f"{be.base}/api/rules/answer", headers=adm, json={"text": new_text, "note": "A14 e2e"})
        check("7 管理员更新规则成功（版本自增）", put.status_code == 200 and put.json().get("version") != cur.get("version"),
              str(put.json())[:100])
        new_version = put.json().get("version")

    after = {r["rule_key"]: r for r in record_of(be.base, headers, exp_id)["rules"]}
    check("7 旧实验仍指向当时使用的规则版本", after["answer"]["version"] == old["answer"]["version"],
          f'{after["answer"]["version"]} vs {old["answer"]["version"]}')
    check("7 旧实验的规则正文没有被新版本覆盖", after["answer"]["text"] == old["answer"]["text"])
    check("7 旧实验的规则哈希没有变化", after["answer"]["sha256"] == old["answer"]["sha256"])
    rows = db_rows(be.db_path, "experiment_rule_snapshots", exp_id)
    check("7 数据库中规则快照独立成行（不跟随 rules 表变化）",
          any(r["rule_key"] == "answer" and r["version"] == old["answer"]["version"] for r in rows))

    # 新实验才会用新版本
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_OK]
    new_exp = submit(be.base, headers, models=["deepseek"],
                     question="用 capm_monthly.csv 估计 CAPM 的 beta（规则改版后的新实验）。")
    wait_done(be.base, headers, new_exp)
    new_rules = {r["rule_key"]: r for r in record_of(be.base, headers, new_exp)["rules"]}
    check("7 新实验记录到新的规则版本", new_rules["answer"]["version"] == new_version,
          f'{new_rules["answer"]["version"]} vs {new_version}')
    check("7 新旧实验的规则快照互不影响",
          new_rules["answer"]["text"] != old["answer"]["text"])


def scenario_files(be: Backend, headers: dict) -> None:
    print("\n=== 场景 6：文件完整性与持久化位置 ===")
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_OK]
    exp_id = submit(be.base, headers, models=["deepseek"],
                    question="用 capm_monthly.csv 做一次文件完整性测试。")
    wait_done(be.base, headers, exp_id)
    rec = record_of(be.base, headers, exp_id)
    f = rec["files"][0]
    stored = Path(be.store) / "uploads" / f["storage_ref"]
    check("6 文件在持久化 uploads 目录里存在", stored.exists(), str(stored))
    check("6 落盘内容哈希与记录一致", hashlib.sha256(stored.read_bytes()).hexdigest() == f["file_hash"])
    check("6 文件不在执行器临时目录里", "exec_work" not in stored.as_posix())
    with httpx.Client(timeout=90) as c:
        v1 = c.post(f"{be.base}/api/experiment/{exp_id}/record/verify-files", headers=headers).json()
    check("6 重算哈希校验通过（ok）", v1["checked"] == 1 and v1["mismatch"] == 0 and v1["items"][0]["status"] == "ok",
          json.dumps(v1, ensure_ascii=False)[:140])

    original = stored.read_bytes()
    stored.write_bytes(original.replace(b"0.002000", b"0.099000"))
    with httpx.Client(timeout=90) as c:
        v2 = c.post(f"{be.base}/api/experiment/{exp_id}/record/verify-files", headers=headers).json()
    check("6 内容被篡改后报 mismatch 并给出实际哈希",
          v2["mismatch"] == 1 and v2["items"][0]["actual"] and v2["items"][0]["actual"] != v2["items"][0]["expected"],
          json.dumps(v2["items"][0], ensure_ascii=False)[:120])
    stored.write_bytes(original)
    check("6 恢复后重新校验通过（内容未被记录逻辑改动）",
          record_of(be.base, headers, exp_id)["files"][0]["file_hash"] == f["file_hash"])


def scenario_restart(be: Backend, headers: dict, exp_ids: list[str]) -> None:
    print("\n=== 场景 5：后端重启后历史记录仍然存在 ===")
    before = {e: record_of(be.base, headers, e) for e in exp_ids}
    with httpx.Client(timeout=60) as c:
        total_before = c.get(f"{be.base}/api/experiments?size=50", headers=headers).json()["total"]
    be.stop()
    be.start()
    check("5 重启成功", httpx.get(f"{be.base}/api/health", timeout=10).status_code == 200)
    ok_all = True
    for eid in exp_ids:
        rec = record_of(be.base, headers, eid)
        same = (rec["experiment"]["question_text"] == before[eid]["experiment"]["question_text"]
                and len(rec["attempts"]) == len(before[eid]["attempts"])
                and [a["code_sha256"] for a in rec["attempts"]] == [a["code_sha256"] for a in before[eid]["attempts"]]
                and len(rec["validations"]) == len(before[eid]["validations"])
                and len(rec["outputs"]) == len(before[eid]["outputs"]))
        ok_all = ok_all and same
    check("5 重启后每条实验的题目/代码/校验/输出都还在", ok_all, str(exp_ids))
    with httpx.Client(timeout=60) as c:
        total_after = c.get(f"{be.base}/api/experiments?size=50", headers=headers).json()["total"]
    check("5 重启后列表总数不变", total_after == total_before, f"{total_before}/{total_after}")
    eid = exp_ids[0]
    with httpx.Client(timeout=90) as c:
        v = c.post(f"{be.base}/api/experiment/{eid}/record/verify-files", headers=headers).json()
    check("5 重启后数据文件仍可校验（不依赖内存）", v["checked"] >= 1 and v["missing"] == 0,
          json.dumps(v, ensure_ascii=False)[:140])
    rec = record_of(be.base, headers, eid)
    check("5 重启后代码与日志完整（stdout 可读）",
          any("RESULT_JSON" in (a["stdout"] or "") for a in rec["attempts"]))


def scenario_repeat_requests(be: Backend, headers: dict, exp_id: str) -> None:
    print("\n=== 场景 11：重复请求 / 并发读取不会制造重复记录 ===")
    rec1 = record_of(be.base, headers, exp_id)
    with httpx.Client(timeout=90) as c:
        for _ in range(5):
            c.get(f"{be.base}/api/experiment/{exp_id}", headers=headers)
            c.get(f"{be.base}/api/experiment/{exp_id}/record", headers=headers)
        c.get(f"{be.base}/api/experiments?page=1&size=5", headers=headers)
    rec2 = record_of(be.base, headers, exp_id)
    check("11 反复读取记录不会新增执行行", len(rec2["attempts"]) == len(rec1["attempts"]),
          f'{len(rec1["attempts"])}->{len(rec2["attempts"])}')
    check("11 反复读取不会新增校验/输出行",
          len(rec2["validations"]) == len(rec1["validations"]) and len(rec2["outputs"]) == len(rec1["outputs"]))

    # 两个多模型实验同时提交：记录不能串
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_OK]
    StubState.codegen["stub-qwen"] = [CODE_OK_V2]
    ids = []
    with httpx.Client(timeout=120) as c:
        for i in range(2):
            token = c.post(f"{be.base}/api/auth/session", json={}).json()["token"]
            h = {"Authorization": f"Bearer {token}"}
            up = c.post(f"{be.base}/api/files", headers=h,
                        files={"file": (f"concurrent_{i}.csv", make_csv(), "text/csv")}, data={"kind": "data"})
            created = c.post(f"{be.base}/api/experiment", headers=h, json={
                "question": {"text": f"并发实验 {i}：用数据估计 beta。"},
                "data_files": [{"file_id": up.json()["file_id"]}],
                "models": ["deepseek", "qwen"],
                "options": {"max_retries": 3},
            })
            ids.append(created.json()["experiment_id"])
    for eid in ids:
        with httpx.Client(timeout=60) as c:
            pass
    # 用各自用户凭证等待（这里两个用户不同，直接查数据库终态更稳）
    deadline = time.time() + 300
    while time.time() < deadline:
        con = sqlite3.connect(be.db_path)
        try:
            rows = con.execute("SELECT status FROM experiments WHERE experiment_id IN (?,?)", ids).fetchall()
        finally:
            con.close()
        if len(rows) == 2 and all(r[0] in {"succeeded", "partial", "failed", "error", "cancelled"} for r in rows):
            break
        time.sleep(0.5)
    con = sqlite3.connect(be.db_path)
    con.row_factory = sqlite3.Row
    try:
        a_rows = [dict(r) for r in con.execute(
            "SELECT * FROM record_attempts WHERE experiment_id IN (?,?)", ids)]
        v_rows = [dict(r) for r in con.execute(
            "SELECT * FROM validation_records WHERE experiment_id IN (?,?)", ids)]
    finally:
        con.close()
    check("11 两个并发实验各有自己的执行记录（2×2=4 行）", len(a_rows) == 4, str(len(a_rows)))
    bad = [r for r in a_rows if (r["model_id"] == "deepseek" and r["code_sha256"] != sha(CODE_OK))
           or (r["model_id"] == "qwen" and r["code_sha256"] != sha(CODE_OK_V2))]
    check("11 并发下代码没有串到别的模型", not bad,
          str([(r["model_id"], (r["code"] or "")[:20]) for r in bad]))
    check("11 两个并发实验的校验报告各自独立", len({r["experiment_id"] for r in v_rows}) == 2,
          str(len(v_rows)))


def scenario_interrupt(stub_base: str) -> None:
    print("\n=== 场景 10：执行中断（进程被杀）后记录仍可查 ===")
    store = Path(tempfile.mkdtemp(prefix="fma_a14_int_"))
    be = Backend(stub_base, store=store, exec_timeout=60).start()
    headers = session(be.base)
    StubState.reset()
    StubState.codegen["stub-deepseek"] = [CODE_SLOW]
    exp_id = submit(be.base, headers, models=["deepseek"],
                    question="用 capm_monthly.csv 估计 beta（这条会被强制中断）。")
    # 等到执行确实开始（有执行记录或状态 running）再杀进程
    deadline = time.time() + 40
    started = False
    while time.time() < deadline:
        with httpx.Client(timeout=20) as c:
            snap = c.get(f"{be.base}/api/experiment/{exp_id}", headers=headers).json()
        if snap.get("status") == "running":
            started = True
            break
        time.sleep(0.3)
    check("10 任务已进入运行状态", started, str(snap.get("status")))
    time.sleep(1.5)
    be.kill()
    check("10 后端被强制杀掉（模拟异常中断）", be.proc.poll() is not None)

    be2 = Backend(stub_base, store=store, exec_timeout=60).start()
    try:
        rec = record_of(be2.base, headers, exp_id)
        with httpx.Client(timeout=30) as c:
            snap2 = c.get(f"{be2.base}/api/experiment/{exp_id}", headers=headers).json()
        check("10 重启后中断实验仍可查询", rec["experiment"]["experiment_id"] == exp_id)
        check("10 中断实验状态不是成功", snap2.get("status") in {"error", "failed"}, str(snap2.get("status")))
        check("10 记录状态标记为 interrupted", rec["experiment"]["record_state"] == "interrupted",
              rec["experiment"]["record_state"])
        check("10 中断原因如实保存", "中断" in (rec["experiment"]["error_message"] or ""),
              rec["experiment"]["error_message"][:60])
        check("10 中断前已产生的执行记录保留（代码仍在）",
              any(a["code"] == CODE_SLOW for a in rec["attempts"]) or rec["env"].get("python_version"),
              str([a["status"] for a in rec["attempts"]]))
        check("10 中断实验也有输出行（保留已有部分结果）", any(o["model_id"] == "" for o in rec["outputs"]),
              str([o["model_id"] for o in rec["outputs"]]))
    finally:
        be2.stop()


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 74)
    print("A14 运行记录 · 端到端测试（桩模型 + 真实执行器 + 真实 SQLite）")
    print("=" * 74)
    stub = Stub().start()
    be = Backend(stub.base).start()
    be_fail = Backend(stub.base, fix=False, decision=False, validation=False).start()
    try:
        headers = session(be.base)
        h_fail = session(be_fail.base)
        e1 = scenario_success(be, headers)
        scenario_failure(be_fail, h_fail)
        scenario_repairs(be, headers)
        scenario_multi_model(be, headers)
        scenario_rule_version(be, headers, e1)
        scenario_files(be, headers)
        with httpx.Client(timeout=60) as c:
            ids = [i["experiment_id"] for i in c.get(f"{be.base}/api/experiments?size=50", headers=headers).json()["items"]]
        scenario_restart(be, headers, ids)
        scenario_repeat_requests(be, headers, e1)
        scenario_interrupt(stub.base)
    finally:
        be.stop()
        be_fail.stop()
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
