r"""A10 决策循环的端到端测试（真实 HTTP + 真实执行器 + 真实 SQLite + **桩模型服务**）。

⚠️ 重要说明：
本脚本用一个本地 OpenAI 协议桩服务**冒充**大模型，用来验证
「模型出代码 → A9 真实执行 → 执行日志拼进决策提示词 → 真实 HTTP 决策调用 → 解析 → 落库 → 步骤状态」
这条链路和各类异常分支。桩服务的响应是固定的，所以：
- 它能证明**执行日志真的被发给了模型、模型的判断真的被解析和保存**；
- 它**不能**证明真实大模型的判断质量，真实调用请用
    .\.venv\Scripts\python.exe tools\real_decision_check.py
  （需要在 .env 里填好真实 API Key）。

覆盖场景：
1. 执行成功 → 模型返回 completed；
2. 执行成功但输出不全 → 模型返回 needs_revision（A10 只记录，不重跑）；
3. 执行失败（代码真的报错）→ 真实 traceback 被传给模型 → needs_revision；
4. 执行超时 → 超时信息被传给模型；
5. 模型返回非法 JSON → 决策失败，绝不默认 completed；
6. 决策调用本身 401 → 记录调用失败，不影响已有执行结果；
7. 两个模型同时跑 → 决策结果各自独立、不混淆。

运行：
    .\.venv\Scripts\python.exe tests\test_decision_e2e.py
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
STUB_KEY = "sk-decision-e2e-0123456789abcdef"
DECISION_MARK = "任务完成判断器"

PASSED: list[str] = []
FAILED: list[str] = []

CODE_OK = '''import json
import pandas as pd

df = pd.read_csv("capm_monthly.csv").dropna()
result = {"rows": int(len(df)), "beta": 1.18, "r2": 0.85}
print("rows =", len(df))
print("RESULT_JSON: " + json.dumps(result, ensure_ascii=False))
'''

CODE_BROKEN = '''import pandas as pd

df = pd.read_csv("capm_monthly.csv")
rf = df["risk_free_rate"]  # 故意写错字段名，制造真实运行时错误
print(rf.mean())
'''

CODE_HANG = '''import time

print("start")
time.sleep(600)
print("never")
'''

DECISION_COMPLETED = json.dumps(
    {
        "decision": "completed",
        "reason": "代码正常结束并输出了 CAPM 结果",
        "evidence": ["退出码 0", "stdout 里有 RESULT_JSON"],
        "missing_requirements": [],
        "confidence": "high",
    },
    ensure_ascii=False,
)
DECISION_REVISE = json.dumps(
    {
        "decision": "needs_revision",
        "reason": "执行输出没有覆盖题目要求的检验",
        "evidence": ["退出码 0", "只打印了行数"],
        "missing_requirements": ["尚未给出 beta 的 t 检验结果"],
        "confidence": "medium",
    },
    ensure_ascii=False,
)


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
# 桩模型服务
# --------------------------------------------------------------------------
class StubState:
    """每个场景开跑前改这里的值，桩服务的响应随之变化。"""

    code: str = CODE_OK
    decision_text: str = DECISION_COMPLETED
    decision_http_status: int = 200
    requests: list[dict] = []

    @classmethod
    def reset(cls) -> None:
        cls.code = CODE_OK
        cls.decision_text = DECISION_COMPLETED
        cls.decision_http_status = 200
        cls.requests = []

    @classmethod
    def of_kind(cls, kind: str) -> list[dict]:
        return [r for r in cls.requests if r["kind"] == kind]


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
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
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
        is_decision = any(
            m.get("role") == "system" and DECISION_MARK in (m.get("content") or "") for m in messages
        )
        StubState.requests.append(
            {
                "kind": "decision" if is_decision else "codegen",
                "authorization": self.headers.get("Authorization", ""),
                "model": payload.get("model"),
                "temperature": payload.get("temperature"),
                "max_tokens": payload.get("max_tokens"),
                "prompt": "\n".join((m.get("content") or "") for m in messages),
            }
        )

        if is_decision:
            if StubState.decision_http_status != 200:
                self._send(
                    StubState.decision_http_status,
                    {"error": {"message": "invalid api key", "type": "auth_error"}},
                )
                return
            self._send(200, self._completion(StubState.decision_text, payload.get("model") or "stub"))
            return

        self._send(200, self._completion("下面是分析代码：\n\n```python\n" + StubState.code + "```\n",
                                         payload.get("model") or "stub"))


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
    def __init__(self, stub_base: str, *, exec_timeout: int = 6) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fma_dec_e2e_"))
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.db_path = self.tmp / "app.db"
        self.stub_base = stub_base
        self.exec_timeout = exec_timeout
        self.proc: subprocess.Popen | None = None

    def start(self) -> "Backend":
        env = dict(os.environ)
        env.pop("LLM_FAKE", None)
        env.update(
            {
                "DATABASE_URL": "sqlite:///" + self.db_path.as_posix(),
                "UPLOAD_DIR": str(self.tmp / "uploads"),
                "DATA_DIR": str(self.tmp / "data"),
                # 真实适配器 + 指向桩服务；LLM_FAKE 必须关掉
                "LLM_FAKE": "false",
                "DEEPSEEK_API_KEY": STUB_KEY,
                "DEEPSEEK_BASE_URL": self.stub_base,
                "DEEPSEEK_MODEL": "stub-codegen",
                "QWEN_API_KEY": STUB_KEY,
                "QWEN_BASE_URL": self.stub_base,
                "QWEN_MODEL": "stub-codegen",
                "DOUBAO_API_KEY": STUB_KEY,
                "DOUBAO_BASE_URL": self.stub_base,
                "DOUBAO_MODEL": "stub-codegen",
                "LLM_TIMEOUT_SECONDS": "30",
                "LLM_MAX_RETRIES": "0",
                "LLM_RETRY_BACKOFF_SECONDS": "0.1",
                "DECISION_TIMEOUT_SECONDS": "20",
                "DECISION_MAX_TOKENS": "1200",
                "EXECUTOR_ENABLED": "true",
                "EXECUTOR_MODE": "local",
                # 本测试只验证 A10 决策链路：显式关闭 A11 自动纠错，
                # 否则 needs_revision 会触发修复与重跑（见 tests/test_fix_e2e.py）。
                "FIX_ENABLED": "false",
                # 本机无 Docker：显式接受 local 开发模式的风险（生产默认 docker 且禁止降级）
                "EXECUTOR_ALLOW_INSECURE_LOCAL": "true",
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


def submit(base: str, *, models: list[str], question: str, timeout: int = 150) -> dict:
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
            "options": {"max_retries": 3},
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
            rows = con.execute("SELECT * FROM model_calls WHERE experiment_id=? ORDER BY id", (exp_id,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM model_calls ORDER BY id").fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def steps_of(run: dict) -> dict:
    return {s.get("key"): s for s in (run.get("steps") or [])}


# --------------------------------------------------------------------------
# 场景
# --------------------------------------------------------------------------
def scenario_completed(be: Backend) -> None:
    print("\n=== 场景 1：执行成功 → 模型判断 completed ===")
    StubState.reset()
    snap = submit(be.base, models=["deepseek"], question="用 capm_monthly.csv 估计 CAPM 的 beta 并给出 R2。")
    run = (snap.get("models") or [{}])[0]
    steps = steps_of(run)
    check("1 任务终态 partial（决策已做，答案输出属 A13）", snap.get("status") == "partial", str(snap.get("status")))
    check("1 execute_code = done", steps.get("execute_code", {}).get("status") == "done")
    check("1 inspect（决策）步骤 = done", steps.get("inspect", {}).get("status") == "done",
          str(steps.get("inspect", {}).get("status")))
    check("1 inspect 消息写明已完成", "已完成" in (steps.get("inspect", {}).get("message") or ""),
          (steps.get("inspect", {}).get("message") or "")[:80])

    attempts = run.get("attempts") or []
    dec = (attempts[0].get("decision") if attempts else {}) or {}
    check("1 决策写入 attempts[0].decision", dec.get("decision") == "completed", str(dec)[:100])
    check("1 决策带 reason/evidence/confidence", bool(dec.get("reason")) and dec.get("evidence")
          and dec.get("confidence") == "high")
    check("1 决策带调用状态 ok", dec.get("call_status") == "ok" and dec.get("parse_status") == "ok")
    check("1 决策关联到本次执行记录", (dec.get("exec") or {}).get("exit_code") == 0)

    decisions = StubState.of_kind("decision")
    codegens = StubState.of_kind("codegen")
    check("1 只发生一次代码生成", len(codegens) == 1, str(len(codegens)))
    check("1 只发生一次决策调用", len(decisions) == 1, str(len(decisions)))
    if decisions:
        prompt = decisions[0]["prompt"]
        check("1 决策提示词含原始题目", "CAPM" in prompt)
        check("1 决策提示词含本次代码", "read_csv" in prompt)
        check("1 决策提示词含真实 stdout", "RESULT_JSON" in prompt and "rows =" in prompt)
        check("1 决策提示词含退出码与耗时", "退出码：0" in prompt and " ms" in prompt)
        check("1 决策请求参数正确（max_tokens=1200，temperature=0）",
              str(decisions[0]["max_tokens"]) == "1200" and str(decisions[0]["temperature"]) == "0.0",
              f'{decisions[0]["max_tokens"]}/{decisions[0]["temperature"]}')
        check("1 决策提示词不含 API Key", STUB_KEY not in prompt)

    calls = db_calls(be.db_path, snap["_id"])
    purposes = [c["purpose"] for c in calls]
    check("1 落库两条调用：generate_code + decide", purposes == ["generate_code", "decide"], str(purposes))
    dec_row = next((c for c in calls if c["purpose"] == "decide"), None)
    check("1 决策调用记录 status=ok", bool(dec_row) and dec_row["status"] == "ok")
    check("1 决策调用记录 prompt_version=decision-v2",
          bool(dec_row) and str(dec_row["prompt_version"]).startswith("decision-v"),
          str(dec_row and dec_row["prompt_version"]))
    check("1 answer/metrics 仍为空（没有编造结果）",
          run.get("answer") == "" and run.get("metrics") == [])
    check("1 执行成功后 run.error 为空", (run.get("error") or "") == "", (run.get("error") or "")[:80])


def scenario_needs_revision(be: Backend) -> None:
    print("\n=== 场景 2：执行成功但输出不全 → needs_revision（只记录，不重跑） ===")
    StubState.reset()
    StubState.decision_text = DECISION_REVISE
    snap = submit(be.base, models=["qwen"], question="估计 CAPM beta 并做 t 检验。")
    run = (snap.get("models") or [{}])[0]
    steps = steps_of(run)
    attempts = run.get("attempts") or []
    dec = (attempts[0].get("decision") if attempts else {}) or {}
    check("2 决策 = needs_revision", dec.get("decision") == "needs_revision", str(dec.get("decision")))
    check("2 缺失要求被保存", dec.get("missing_requirements") == ["尚未给出 beta 的 t 检验结果"],
          str(dec.get("missing_requirements")))
    check("2 inspect 步骤 = done 且写明需要修正",
          steps.get("inspect", {}).get("status") == "done" and "需要修正" in (steps.get("inspect", {}).get("message") or ""))
    check("2 只跑了一次执行（不自动重跑）", len(attempts) == 1, str(len(attempts)))
    check("2 没有第二次代码生成", len(StubState.of_kind("codegen")) == 1, str(len(StubState.of_kind("codegen"))))
    check("2 没有第二次执行（attempts 里没有新的执行记录）",
          run.get("retries") == 0 and attempts[0].get("status") == "success",
          str(run.get("retries")))
    check("2 fix_code 步骤为 skipped（本测试关闭了 A11，纠错链路见 test_fix_e2e.py）",
          steps.get("fix_code", {}).get("status") == "skipped")
    check("2 任务终态仍为 partial", snap.get("status") == "partial", str(snap.get("status")))


def scenario_exec_failure(be: Backend) -> None:
    print("\n=== 场景 3：代码真的报错 → 真实 traceback 传给模型 ===")
    StubState.reset()
    StubState.code = CODE_BROKEN
    StubState.decision_text = DECISION_REVISE
    snap = submit(be.base, models=["deepseek"], question="计算无风险利率的均值。")
    run = (snap.get("models") or [{}])[0]
    steps = steps_of(run)
    attempts = run.get("attempts") or []
    attempt = attempts[0] if attempts else {}
    check("3 execute_code = err", steps.get("execute_code", {}).get("status") == "err")
    check("3 退出码非 0 且 stderr 有真实异常",
          attempt.get("exit_code") not in (0, None) and "KeyError" in (attempt.get("stderr") or ""),
          f"exit={attempt.get('exit_code')}")
    decisions = StubState.of_kind("decision")
    check("3 执行失败仍然调用了决策模型", len(decisions) == 1, str(len(decisions)))
    if decisions:
        prompt = decisions[0]["prompt"]
        check("3 决策提示词含真实 traceback", "Traceback" in prompt and "KeyError" in prompt)
        check("3 决策提示词含执行状态 failed", "执行状态：failed" in prompt)
        check("3 决策提示词含非零退出码", "退出码：1" in prompt, prompt[prompt.find("退出码"):][:40])
    dec = (attempts[0].get("decision") if attempts else {}) or {}
    check("3 决策记录 needs_revision", dec.get("decision") == "needs_revision")
    check("3 执行失败时 run.error 保留真实错误",
          "KeyError" in (run.get("error") or "") or "risk_free_rate" in (run.get("error") or ""),
          (run.get("error") or "")[:100])


def scenario_timeout(be: Backend) -> None:
    print("\n=== 场景 4：执行超时 → 超时信息传给模型 ===")
    StubState.reset()
    StubState.code = CODE_HANG
    StubState.decision_text = DECISION_REVISE
    snap = submit(be.base, models=["qwen"], question="跑一个会卡住的分析。")
    run = (snap.get("models") or [{}])[0]
    attempts = run.get("attempts") or []
    attempt = attempts[0] if attempts else {}
    check("4 执行状态 = timeout", attempt.get("status") == "timeout", str(attempt.get("status")))
    decisions = StubState.of_kind("decision")
    check("4 超时后仍调用决策模型", len(decisions) == 1, str(len(decisions)))
    if decisions:
        prompt = decisions[0]["prompt"]
        check("4 决策提示词写明超时", "执行状态：timeout" in prompt and "是否超时：是" in prompt)
        check("4 决策提示词写明进程被强制终止", "进程被强制终止" in prompt)
    dec = (attempts[0].get("decision") if attempts else {}) or {}
    check("4 超时场景决策被保存", dec.get("decision") == "needs_revision", str(dec.get("decision")))
    # 没有任何模型执行成功 → 任务终态是 failed（执行层已单独标注 timeout，见 attempts[0].status）
    check("4 超时场景任务终态为 failed（没有成功执行）", snap.get("status") == "failed", str(snap.get("status")))


def scenario_bad_json(be: Backend) -> None:
    print("\n=== 场景 5：模型返回非法 JSON → 决策失败，绝不默认 completed ===")
    StubState.reset()
    StubState.decision_text = "我觉得这次跑得挺好的，应该算完成了吧。"
    snap = submit(be.base, models=["deepseek"], question="估计 CAPM beta。")
    run = (snap.get("models") or [{}])[0]
    steps = steps_of(run)
    attempts = run.get("attempts") or []
    dec = (attempts[0].get("decision") if attempts else {}) or {}
    check("5 inspect 步骤 = err", steps.get("inspect", {}).get("status") == "err",
          str(steps.get("inspect", {}).get("status")))
    check("5 决策不会被默认成 completed", dec.get("decision") == "", str(dec.get("decision")))
    check("5 决策 ok=False 且 parse_status=invalid",
          dec.get("ok") is False and dec.get("parse_status") == "invalid", str(dec.get("parse_status")))
    check("5 记录解析失败原因（not_json）", dec.get("error_code") == "not_json", str(dec.get("error_code")))
    check("5 run.error 写明判断失败", "完成度判断失败" in (run.get("error") or ""),
          (run.get("error") or "")[:100])
    check("5 执行结果没有被破坏", attempts and attempts[0].get("status") == "success")
    calls = db_calls(be.db_path, snap["_id"])
    check("5 失败也留痕：decide 记录 status=error",
          any(c["purpose"] == "decide" and c["status"] == "error" for c in calls))


def scenario_decision_http_error(be: Backend) -> None:
    print("\n=== 场景 6：决策调用 401 → 记录调用失败 ===")
    StubState.reset()
    StubState.decision_http_status = 401
    snap = submit(be.base, models=["doubao"], question="估计 CAPM beta。")
    run = (snap.get("models") or [{}])[0]
    steps = steps_of(run)
    attempts = run.get("attempts") or []
    dec = (attempts[0].get("decision") if attempts else {}) or {}
    check("6 inspect 步骤 = err", steps.get("inspect", {}).get("status") == "err")
    check("6 决策调用状态 = error", dec.get("call_status") == "error", str(dec.get("call_status")))
    check("6 错误码记录为鉴权失败", dec.get("error_code") == "auth", str(dec.get("error_code")))
    check("6 不会产生 completed", dec.get("decision") == "")
    check("6 执行结果仍保留（exit_code=0）", (attempts and attempts[0].get("exit_code") == 0))
    check("6 execute_code 步骤仍为 done", steps.get("execute_code", {}).get("status") == "done")
    check("6 任务终态 partial（执行成功但判断失败）", snap.get("status") == "partial", str(snap.get("status")))


def scenario_two_models(be: Backend) -> None:
    print("\n=== 场景 7：两个模型同时跑 → 决策互不混淆 ===")
    StubState.reset()
    snap = submit(be.base, models=["deepseek", "qwen"], question="各自估计 CAPM beta。")
    runs = snap.get("models") or []
    check("7 两个模型都有执行记录", len(runs) == 2, str(len(runs)))
    per_model = {}
    for run in runs:
        attempts = run.get("attempts") or []
        per_model[run.get("model_id")] = (attempts[0].get("decision") if attempts else {}) or {}
    check("7 两个模型都拿到了决策", all(d.get("decision") == "completed" for d in per_model.values()),
          str({k: v.get("decision") for k, v in per_model.items()}))
    check("7 决策按 model_id 分开保存", set(per_model) == {"deepseek", "qwen"}, str(set(per_model)))
    decisions = StubState.of_kind("decision")
    check("7 决策调用 2 次（每个模型各一次）", len(decisions) == 2, str(len(decisions)))
    calls = db_calls(be.db_path, snap["_id"])
    decide_calls = [c for c in calls if c["purpose"] == "decide"]
    check("7 落库 2 条决策记录，model_id 不同",
          len(decide_calls) == 2 and {c["model_id"] for c in decide_calls} == {"deepseek", "qwen"},
          str([c["model_id"] for c in decide_calls]))
    for run in runs:
        name = run.get("model_id")
        dec = per_model.get(name) or {}
        check(f"7 {name} 的决策里带自己的执行索引",
              (dec.get("exec") or {}).get("attempt_index") == 1, str(dec.get("exec")))


def main() -> int:
    stub = Stub().start()
    be = Backend(stub.base).start()
    try:
        scenario_completed(be)
        scenario_needs_revision(be)
        scenario_exec_failure(be)
        scenario_timeout(be)
        scenario_bad_json(be)
        scenario_decision_http_error(be)
        scenario_two_models(be)
    finally:
        be.stop()
        stub.stop()

    print(f"\n通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    print("说明：本测试的模型响应由本地桩服务提供，属于链路测试，不代表真实模型调用。")
    if FAILED:
        print("失败项：" + "；".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

