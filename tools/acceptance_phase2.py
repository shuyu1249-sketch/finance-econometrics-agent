r"""第二阶段独立验收脚本：验证"模型调用模块"是否真的在发请求、真的在解析响应。

⚠️ 关于"真实"的严格界定（很重要，别弄混）
------------------------------------------------
本脚本启动一个**本地 OpenAI 协议桩服务**（127.0.0.1 上的真实 TCP/HTTP 服务），
把 KIMI_BASE_URL 指向它，并且 **LLM_FAKE=false**、走真实适配器
（app/services/llm/openai_compat.py），后端作为独立进程真实发起 HTTP 请求。

因此它能证明的是：
  ✅ 后端确实构造并发送了 HTTP 请求（桩服务收到了请求头/请求体）
  ✅ 后端确实解析了 HTTP 响应并抽出了代码
  ❌ 它**不能**证明"在线大模型能返回代码"——对端是我们自己写的桩

在线厂商的真实连通性另由 tools/real_llm_probe.py 验证（真实域名、真实 401）。
在线厂商的"成功生成代码"必须由 tools/real_llm_check.py 在有 Key 时验证。

运行：
    .\.venv\Scripts\python.exe tools\acceptance_phase2.py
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
STUB_KEY = "sk-acceptance-0123456789abcdef"
# A10 起同一个桩服务还要接“决策”请求，靠 system 提示词区分
DECISION_MARK = "任务完成判断器"


def codegen_requests() -> list[dict]:
    """只取“代码生成”请求（排除 A10 的决策请求）。"""
    out = []
    for req in StubState.requests:
        msgs = (req.get("body") or {}).get("messages") or []
        if any(m.get("role") == "system" and DECISION_MARK in (m.get("content") or "") for m in msgs):
            continue
        out.append(req)
    return out


def codegen_calls(db_path: Path) -> list[dict]:
    """只取 purpose=generate_code 的调用记录（决策记录归 A10 的测试看）。"""
    return [c for c in db_calls(db_path) if c.get("purpose", "generate_code") == "generate_code"]

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    (PASSED if cond else FAILED).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_csv() -> bytes:
    """一份结构明确的样本：date / stock_ret / mkt_ret / rf。"""
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, 49):
        rows.append(
            f"2019-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},"
            f"{0.004 + i * 0.0004:.6f},{0.003 + i * 0.0003:.6f},0.002000"
        )
    return ("\n".join(rows) + "\n").encode("utf-8")


# --------------------------------------------------------------------------
# 本地 OpenAI 协议桩
# --------------------------------------------------------------------------
CODE_OK = '''import json
import pandas as pd

df = pd.read_csv("capm_monthly.csv")
# describe() 默认 index 是统计量、columns 是变量，转置后取想要的统计量
desc = df[["stock_ret", "mkt_ret", "rf"]].describe().T
print(desc[["mean", "std", "min", "50%", "max"]])
result = {"rows": int(len(df)), "columns": list(df.columns)}
print("RESULT_JSON: " + json.dumps(result, ensure_ascii=False))
'''


class StubState:
    mode = "ok"
    requests: list[dict] = []


class StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # 静音
        pass

    def _send(self, status: int, payload: dict, extra_headers: dict | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8", "replace")
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = {"_unparsed": raw[:200]}

        # 记录收到的请求，供验收断言
        StubState.requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization", ""),
                "content_type": self.headers.get("Content-Type", ""),
                "body": payload,
            }
        )

        mode = StubState.mode
        is_decision = any(
            m.get("role") == "system" and DECISION_MARK in (m.get("content") or "")
            for m in (payload.get("messages") or [])
        )
        if mode == "ok" and is_decision:
            # A10 决策调用：给一段合法决策 JSON（这个桩不认识执行日志，只负责协议形状）
            self._send(200, {
                "id": "chatcmpl-stub-decision",
                "object": "chat.completion",
                "model": payload.get("model"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps({
                        "decision": "completed",
                        "reason": "桩服务固定返回：描述性统计已输出",
                        "evidence": ["退出码 0"],
                        "missing_requirements": [],
                        "confidence": "high",
                    }, ensure_ascii=False)},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 800, "completion_tokens": 60, "total_tokens": 860},
            })
        elif mode == "ok":
            self._send(200, {
                "id": "chatcmpl-stub-1",
                "object": "chat.completion",
                "model": payload.get("model"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant",
                                "content": "下面是描述性统计的代码：\n\n```python\n" + CODE_OK + "```\n"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 1234, "completion_tokens": 210, "total_tokens": 1444},
            })
        elif mode == "401":
            self._send(401, {"error": {"message": "Invalid authentication credentials",
                                       "type": "invalid_request_error", "code": "invalid_api_key"}})
        elif mode == "403":
            self._send(403, {"error": {"message": "You are not allowed to access this model",
                                       "type": "permission_error"}})
        elif mode == "model404":
            self._send(404, {"error": {"message": "The model `moonshot-v1-typo` does not exist",
                                       "type": "invalid_request_error", "code": "model_not_found"}})
        elif mode == "429":
            self._send(429, {"error": {"message": "Rate limit reached", "type": "rate_limit_error"}},
                       {"Retry-After": "1"})
        elif mode == "500":
            self._send(500, {"error": {"message": "internal server error", "type": "server_error"}})
        elif mode == "slow":
            time.sleep(5)
            self._send(200, {"choices": [{"message": {"content": "迟到"}}]})
        elif mode == "empty":
            self._send(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": ""},
                                          "finish_reason": "stop"}]})
        elif mode == "nocode":
            self._send(200, {"choices": [{"index": 0, "message": {"role": "assistant",
                                                                  "content": "抱歉，我无法完成这个任务。"},
                                          "finish_reason": "stop"}],
                             "usage": {"total_tokens": 42}})
        elif mode == "badjson":
            body = b"<html>502 Bad Gateway</html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif mode == "nochoices":
            self._send(200, {"id": "x", "object": "chat.completion"})
        else:
            self._send(500, {"error": {"message": f"未知模式 {mode}"}})


class QuietServer(ThreadingHTTPServer):
    """客户端超时后主动断开时，不要打印一大段 traceback（那是预期行为，不是错误）。"""

    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys as _sys

        exc = _sys.exc_info()[1]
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
    def __init__(self, *, base_url: str, timeout: int = 2, retries: int = 2,
                 extra_env: dict[str, str] | None = None) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fma_acc_"))
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.db_path = self.tmp / "app.db"
        self.base_url = base_url
        self.timeout = timeout
        self.retries = retries
        self.extra_env = extra_env or {}
        self.proc: subprocess.Popen | None = None

    def start(self) -> "Backend":
        env = dict(os.environ)
        env.pop("LLM_FAKE", None)
        env.update(
            {
                "DATABASE_URL": "sqlite:///" + self.db_path.as_posix(),
                "UPLOAD_DIR": str(self.tmp / "uploads"),
                "DATA_DIR": str(self.tmp / "data"),
                # 真实适配器 + 指向桩服务，LLM_FAKE 必须关掉
                "LLM_FAKE": "false",
                "KIMI_API_KEY": STUB_KEY,
                "KIMI_BASE_URL": self.base_url,
                "KIMI_MODEL": "moonshot-v1-8k",
                "LLM_TIMEOUT_SECONDS": str(self.timeout),
                "LLM_MAX_RETRIES": str(self.retries),
                "LLM_RETRY_BACKOFF_SECONDS": "0.3",
                # 本机无 Docker：显式选择 local 开发模式（生产默认 docker 且禁止自动降级）
                "EXECUTOR_MODE": "local",
                "EXECUTOR_ALLOW_INSECURE_LOCAL": "true",
                "WORKER_POLL_SECONDS": "0.2",
                "LOG_LEVEL": "warning",
            }
        )
        env.update(self.extra_env)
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


def submit(base: str, *, models: list[str], question: str, timeout: int = 120) -> tuple[dict, Path]:
    """上传 CSV → 提交任务 → 等终态，返回（快照, 临时 db 路径由调用方给）。"""
    with httpx.Client(timeout=60) as client:
        token = client.post(f"{base}/api/auth/session", json={}).json().get("token", "")
        headers = {"Authorization": f"Bearer {token}"}
        up = client.post(f"{base}/api/files", headers=headers,
                         files={"file": ("capm_monthly.csv", make_csv(), "text/csv")},
                         data={"kind": "data"})
        up.raise_for_status()
        file_id = up.json()["file_id"]
        created = client.post(f"{base}/api/experiment", headers=headers, json={
            "question": {"text": question},
            "data_files": [{"file_id": file_id}],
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
                return snap, file_id  # type: ignore[return-value]
            time.sleep(0.4)
        raise RuntimeError(f"任务 {exp_id} 未在 {timeout}s 内结束：{json.dumps(snap, ensure_ascii=False)[:300]}")


def db_calls(db_path: Path) -> list[dict]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM model_calls ORDER BY id").fetchall()]
    finally:
        con.close()


def first_run(snap: dict) -> dict:
    runs = snap.get("models") or []
    return runs[0] if runs else {}


def _real_lines(code: str) -> int:
    return len([line for line in (code or "").splitlines() if line.strip()])


def _line_count_matches(message: str, code: str) -> bool:
    """步骤消息里的"N 行"必须等于代码的实际行数，防止行数是写死的。"""
    import re

    m = re.search(r"(\d+)\s*行", message or "")
    return bool(m) and int(m.group(1)) == _real_lines(code) and _real_lines(code) > 0


def steps_of(run: dict) -> dict:
    return {s.get("key"): s for s in (run.get("steps") or [])}


QUESTION = ("请读取上传的数据文件，计算各变量的描述性统计量，包括均值、标准差、最小值、"
            "中位数和最大值，并生成相应的 Python 代码。")


# --------------------------------------------------------------------------
# 场景 1：正常链路（功能验收主体）
# --------------------------------------------------------------------------
def scenario_ok() -> None:
    print("\n=== 场景 1：正常生成（真实适配器 → 真实 HTTP → 本地桩 → 解析抽取落库） ===")
    StubState.mode = "ok"
    StubState.requests.clear()
    stub = Stub().start()
    be = Backend(base_url=stub.base).start()
    try:
        snap, _ = submit(be.base, models=["kimi"], question=QUESTION)
        run = first_run(snap)
        steps = steps_of(run)
        attempts = run.get("attempts") or []
        code = (attempts[0].get("code") if attempts else "") or ""
        calls = codegen_calls(be.db_path)

        # —— 1. 服务确实收到了 HTTP 请求 ——
        codegen_reqs = codegen_requests()
        check("① 桩服务收到 1 次代码生成 HTTP POST", len(codegen_reqs) == 1, f"{len(codegen_reqs)} 次")
        req = codegen_reqs[0] if codegen_reqs else {}
        check("② 请求路径为 /v1/chat/completions", req.get("path") == "/v1/chat/completions", str(req.get("path")))
        check("③ 请求带 Bearer 鉴权头", req.get("authorization", "").startswith("Bearer sk-acceptance"),
              req.get("authorization", "")[:24])
        body = req.get("body") or {}
        check("④ 请求 body.model = 配置的模型名", body.get("model") == "moonshot-v1-8k", str(body.get("model")))
        check("⑤ 请求 body 带 messages/温度/max_tokens",
              bool(body.get("messages")) and body.get("temperature") is not None and body.get("max_tokens"),
              f"temperature={body.get('temperature')}, max_tokens={body.get('max_tokens')}")

        # —— 2. 任务内容与数据结构确实发给了模型 ——
        msgs = body.get("messages") or []
        sys_msg = msgs[0].get("content", "") if msgs else ""
        user_msg = msgs[1].get("content", "") if len(msgs) > 1 else ""
        check("⑥ 发出 2 条消息（system + user）", len(msgs) == 2, f"{len(msgs)} 条")
        check("⑦ system 明确要求生成代码且禁止编造结果",
              "Python" in sys_msg and "不得" in sys_msg and "RESULT_JSON" in sys_msg)
        check("⑧ user 消息含用户任务原文", "描述性统计量" in user_msg and "中位数" in user_msg)
        check("⑨ user 消息含真实字段名", all(k in user_msg for k in ("date", "stock_ret", "mkt_ret", "rf")))
        check("⑩ user 消息含字段类型", "stock_ret(浮点)" in user_msg, user_msg[:0])
        check("⑪ user 消息含样本量（48 行 × 4 列）", "48 行" in user_msg and "4 列" in user_msg)

        # —— 3. 响应解析与代码提取 ——
        check("⑫ 代码成功抽取进 attempts", "read_csv" in code and "RESULT_JSON" in code, code[:40].replace("\n", " "))
        check("⑬ 步骤消息里的行数与实际代码一致",
              _line_count_matches(steps.get("generate_code", {}).get("message") or "", code),
              f"消息：{(steps.get('generate_code', {}).get('message') or '')[:40]} / 实际 {_real_lines(code)} 行")
        check("⑭ 代码里没有 Markdown 围栏残留", "```" not in code)
        check("⑮ attempt 记录了真实执行结果（A9 执行器已接入）",
              bool(attempts) and attempts[0].get("status") == "success"
              and attempts[0].get("exit_code") == 0,
              str(attempts and (attempts[0].get("status"), attempts[0].get("exit_code"))))
        check("⑯ generate_code=done / execute_code=done",
              steps.get("generate_code", {}).get("status") == "done"
              and steps.get("execute_code", {}).get("status") == "done",
              str(steps.get("execute_code", {}).get("status")))
        check("⑰ 没有伪造答案与指标", run.get("answer") == "" and run.get("metrics") == [])
        check("⑱ retries=0（本阶段没有代码纠错重试）", run.get("retries") == 0, str(run.get("retries")))

        # —— 4. 统一返回结构落库 ——
        check("⑲ model_calls 落 1 条 generate_code 且 status=ok", len(calls) == 1 and calls[0].get("status") == "ok")
        row = calls[0] if calls else {}
        check("⑳ 记录含模型标识与 API 模型名",
              row.get("model_id") == "kimi" and row.get("api_model") == "moonshot-v1-8k",
              f"{row.get('model_id')} / {row.get('api_model')}")
        check("㉑ 记录含 provider 与 prompt_version",
              bool(row.get("provider")) and str(row.get("prompt_version") or "").startswith("codegen-v"),
              f"{row.get('provider')} / {row.get('prompt_version')}")
        check("㉒ 记录含 token 用量（总 1444）", "1444" in (row.get("usage_json") or ""), str(row.get("usage_json")))
        check("㉓ 记录含耗时与 http_status=200",
              (row.get("latency_ms") or 0) > 0 and row.get("http_status") == 200,
              f"{row.get('latency_ms')}ms / {row.get('http_status')}")
        check("㉔ 记录存了原始响应", "chatcmpl-stub-1" in (row.get("raw_text") or ""))
        check("㉕ 记录存了完整提示词", "描述性统计量" in (row.get("prompt_text") or ""))

        # —— 5. 密钥不外泄 ——
        blob = json.dumps(snap, ensure_ascii=False)
        models_public = json.dumps(httpx.get(f"{be.base}/api/models", timeout=10).json(), ensure_ascii=False)
        recorded = (row.get("prompt_text") or "") + (row.get("raw_text") or "") + (row.get("code") or "")
        check("㉖ 任务快照里没有 Key", STUB_KEY not in blob and "sk-acceptance" not in blob)
        check("㉗ 公开模型接口里没有 Key", STUB_KEY not in models_public and "api_key" not in models_public)
        check("㉘ 落库的提示词/原文/代码里没有 Key", STUB_KEY not in recorded)

        # —— 6. 模型状态回写 ——
        kimi = next((m for m in httpx.get(f"{be.base}/api/models", timeout=10).json().get("models", [])
                     if m.get("id") == "kimi"), {})
        check("㉙ 调用成功后模型状态 = online", kimi.get("status") == "online", str(kimi.get("status")))

        # 保存一份真实抓包，供人工核对
        out = ROOT / "data" / "acceptance_request_capture.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(
            {"request": {"path": req.get("path"), "headers": {"Authorization": "Bearer ****（已脱敏）",
                                                              "Content-Type": req.get("content_type")},
                         "body": body},
             "response_code": code},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"     ↳ 抓包已存：{out}")
    finally:
        be.stop()
        stub.stop()


# --------------------------------------------------------------------------
# 场景 2~9：异常
# --------------------------------------------------------------------------
def _run_case(mode: str, *, name: str) -> tuple[dict, dict, list[dict], int, dict[str, str]]:
    """跑一个异常场景，返回（快照, 首个模型记录, model_calls, 桩收到的请求数, 模型状态表）。"""
    StubState.mode = mode
    StubState.requests.clear()
    stub = Stub().start()
    backend = Backend(base_url=stub.base, timeout=2, retries=2).start()
    try:
        snap, _ = submit(backend.base, models=["kimi"], question=QUESTION)
        run = first_run(snap)
        calls = db_calls(backend.db_path)
        status = _model_status(backend.base)
        return snap, run, calls, len(StubState.requests), status
    finally:
        backend.stop()
        stub.stop()


def _model_status(base: str) -> dict[str, str]:
    """模型状态以公开接口 /api/models 为准（前端就是读这个字段置灰模型）。"""
    try:
        data = httpx.get(f"{base}/api/models", timeout=10).json()
    except Exception:
        return {}
    return {m.get("id"): m.get("status") or "" for m in (data.get("models") or [])}


def scenario_errors() -> None:
    print("\n=== 场景 2：API Key 错误（401） ===")
    snap, run, calls, hits, status = _run_case("401", name="401")
    steps = steps_of(run)
    check("401 → generate_code=err", steps.get("generate_code", {}).get("status") == "err")
    check("401 → 文案提示检查 API Key", "鉴权失败" in (run.get("error") or "") and "KIMI_API_KEY" in (run.get("error") or ""),
          (run.get("error") or "")[:90])
    check("401 → 保留服务端说明", "Invalid authentication" in (run.get("error") or ""))
    check("401 → 不写任何代码", (run.get("attempts") or []) == [])
    check("401 → 不重试（只发 1 次请求）", hits == 1, f"{hits} 次")
    check("401 → model_calls 记 error_code=auth",
          bool(calls) and calls[0].get("error_code") == "auth" and calls[0].get("status") == "error")
    check("401 → 失败原文落库（含 401 响应体）",
          bool(calls) and "Invalid authentication" in (calls[0].get("raw_text") or ""),
          (calls[0].get("raw_text") or "")[:60])
    check("401 → 模型转 offline", status.get("kimi") == "offline", str(status.get("kimi")))

    print("\n=== 场景 3：无权限（403） ===")
    snap, run, calls, hits, status = _run_case("403", name="403")
    check("403 → 也走 auth 分支并保留说明",
          "鉴权失败" in (run.get("error") or "") and "not allowed" in (run.get("error") or ""),
          (run.get("error") or "")[:90])
    check("403 → 不重试", hits == 1, f"{hits} 次")

    print("\n=== 场景 4：模型名称错误（404 model_not_found） ===")
    snap, run, calls, hits, status = _run_case("model404", name="model404")
    check("404 → error_code=bad_request", bool(calls) and calls[0].get("error_code") == "bad_request",
          str(calls[0].get("error_code") if calls else None))
    check("404 → 文案指向模型名配置项", "KIMI_MODEL" in (run.get("error") or ""), (run.get("error") or "")[:110])
    check("404 → 服务端说明（model does not exist）保留",
          "does not exist" in (run.get("error") or ""), (run.get("error") or "")[-60:])
    check("404 → 不重试（参数错误重试无意义）", hits == 1, f"{hits} 次")

    print("\n=== 场景 5：限流（429） ===")
    snap, run, calls, hits, status = _run_case("429", name="429")
    check("429 → error_code=rate_limit", bool(calls) and calls[0].get("error_code") == "rate_limit")
    check("429 → 按 max_retries=2 重试到 3 次", hits == 3, f"{hits} 次")
    check("429 → 文案说明已尝试次数", "被限流" in (run.get("error") or "") and "3 次" in (run.get("error") or ""),
          (run.get("error") or "")[:90])
    check("429 → 不把模型置为 offline（临时故障）", status.get("kimi") != "offline",
          str(status.get("kimi")))

    print("\n=== 场景 6：服务端 5xx ===")
    snap, run, calls, hits, status = _run_case("500", name="500")
    check("500 → error_code=server", bool(calls) and calls[0].get("error_code") == "server")
    check("500 → 重试到 3 次", hits == 3, f"{hits} 次")
    check("500 → 文案说明服务端错误", "服务端错误" in (run.get("error") or ""), (run.get("error") or "")[:80])

    print("\n=== 场景 7：超时（对端 sleep 5s，超时设 2s） ===")
    snap, run, calls, hits, status = _run_case("slow", name="slow")
    check("超时 → error_code=timeout", bool(calls) and calls[0].get("error_code") == "timeout",
          str(calls[0].get("error_code") if calls else None))
    check("超时 → 文案给出秒数", "超时" in (run.get("error") or "") and "秒" in (run.get("error") or ""),
          (run.get("error") or "")[:80])
    check("超时 → 有重试", hits >= 2, f"{hits} 次")

    print("\n=== 场景 8：模型返回空内容 ===")
    snap, run, calls, hits, status = _run_case("empty", name="empty")
    check("空内容 → error_code=no_content", bool(calls) and calls[0].get("error_code") == "no_content",
          str(calls[0].get("error_code") if calls else None))
    check("空内容 → 不写代码", (run.get("attempts") or []) == [])

    print("\n=== 场景 9：模型只回文字、没给代码 ===")
    snap, run, calls, hits, status = _run_case("nocode", name="nocode")
    check("无代码 → error_code=no_code", bool(calls) and calls[0].get("error_code") == "no_code")
    check("无代码 → 文案明确", "未返回可执行的 Python 代码" in (run.get("error") or ""))
    check("无代码 → 绝不把文字当代码", (run.get("attempts") or []) == [])
    check("无代码 → 原文留存可排查", "抱歉" in (calls[0].get("raw_text") or "") if calls else False)

    print("\n=== 场景 10：返回不是 JSON（格式异常） ===")
    snap, run, calls, hits, status = _run_case("badjson", name="badjson")
    check("非 JSON → error_code=bad_response", bool(calls) and calls[0].get("error_code") == "bad_response")
    check("非 JSON → 原文留存（HTML 502 被完整留下）",
          bool(calls) and "502 Bad Gateway" in (calls[0].get("raw_text") or ""),
          (calls[0].get("raw_text") or "")[:50])

    print("\n=== 场景 11：返回 JSON 但没有 choices ===")
    snap, run, calls, hits, status = _run_case("nochoices", name="nochoices")
    check("缺 choices → error_code=bad_response", bool(calls) and calls[0].get("error_code") == "bad_response")
    check("缺 choices → 原文留存", bool(calls) and "chat.completion" in (calls[0].get("raw_text") or ""))


def scenario_bad_url() -> None:
    print("\n=== 场景 12：API 地址错误 ===")

    # 12a：地址指向一个没有服务的本地端口 → 连接被拒绝
    be = Backend(base_url="http://127.0.0.1:1/v1", timeout=2, retries=1).start()
    try:
        snap, _ = submit(be.base, models=["kimi"], question=QUESTION, timeout=90)
        run = first_run(snap)
        calls = db_calls(be.db_path)
        check("地址不可达 → error_code=network", bool(calls) and calls[0].get("error_code") == "network",
              str(calls[0].get("error_code") if calls else None))
        check("地址不可达 → 文案提示网络/地址", "无法连接" in (run.get("error") or ""), (run.get("error") or "")[:80])
    finally:
        be.stop()

    # 12b：域名不存在（真实 DNS 解析失败）
    be = Backend(base_url="https://no-such-host-9f3a2c.example.com/v1", timeout=2, retries=0).start()
    try:
        snap, _ = submit(be.base, models=["kimi"], question=QUESTION, timeout=90)
        run = first_run(snap)
        calls = db_calls(be.db_path)
        check("域名不存在 → error_code=network", bool(calls) and calls[0].get("error_code") == "network",
              str(calls[0].get("error_code") if calls else None))
        check("域名不存在 → 不伪造成功", run.get("answer") == "" and (run.get("attempts") or []) == [])
    finally:
        be.stop()


# --------------------------------------------------------------------------
# 场景 13：未配置 Key（不发空请求）
# --------------------------------------------------------------------------
def scenario_unconfigured() -> None:
    print("\n=== 场景 13：未配置 API Key（应在发请求前就失败） ===")
    StubState.mode = "ok"
    StubState.requests.clear()
    stub = Stub().start()
    be = Backend(base_url=stub.base)
    # 覆盖成空 Key
    be.start = lambda: _start_without_key(be)  # type: ignore[method-assign]
    be.start()
    try:
        snap, _ = submit(be.base, models=["kimi"], question=QUESTION, timeout=90)
        run = first_run(snap)
        calls = db_calls(be.db_path)
        check("未配 Key → 文案给出环境变量名",
              "KIMI_API_KEY" in (run.get("error") or ""), (run.get("error") or "")[:90])
        check("未配 Key → 一个请求都没发出去", len(StubState.requests) == 0, f"{len(StubState.requests)} 次")
        # 设计取舍：model_calls 只记录“真的发起过的调用”，配置缺失不算调用
        check("未配 Key → 不写 model_calls（没有真的调用）", len(calls) == 0, f"{len(calls)} 条")
        check("未配 Key → 任务终止且状态可查", snap.get("status") == "failed", str(snap.get("status")))
    finally:
        be.stop()
        stub.stop()


def _start_without_key(be: Backend) -> Backend:
    """同 Backend.start，但 KIMI_API_KEY 置空。"""
    env = dict(os.environ)
    env.pop("LLM_FAKE", None)
    env.update({
        "DATABASE_URL": "sqlite:///" + be.db_path.as_posix(),
        "UPLOAD_DIR": str(be.tmp / "uploads"),
        "DATA_DIR": str(be.tmp / "data"),
        "LLM_FAKE": "false",
        "KIMI_API_KEY": "",
        "KIMI_BASE_URL": be.base_url,
        # 本机无 Docker：显式选择 local 开发模式（生产默认 docker 且禁止自动降级）
                "EXECUTOR_MODE": "local",
                "EXECUTOR_ALLOW_INSECURE_LOCAL": "true",
                "WORKER_POLL_SECONDS": "0.2",
        "LOG_LEVEL": "warning",
    })
    be.proc = subprocess.Popen(
        [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(be.port),
         "--log-level", "warning"],
        cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 40
    while time.time() < deadline:
        if be.proc.poll() is not None:
            raise RuntimeError(f"后端退出 code={be.proc.returncode}")
        try:
            if httpx.get(f"{be.base}/api/health", timeout=2).status_code == 200:
                return be
        except httpx.HTTPError:
            pass
        time.sleep(0.4)
    raise RuntimeError("后端启动超时")


def scenario_two_models() -> None:
    """用户同时勾选两个模型：必须各调各的，消息/代码/状态不能串。"""
    print("\n=== 场景 14：同时选择两个模型（Kimi + DeepSeek） ===")
    StubState.mode = "ok"
    StubState.requests.clear()
    stub = Stub().start()
    be = Backend(
        base_url=stub.base,
        extra_env={
            "DEEPSEEK_API_KEY": "sk-acceptance-deepseek-0000",
            "DEEPSEEK_BASE_URL": stub.base,
            "DEEPSEEK_MODEL": "deepseek-chat",
        },
    ).start()
    try:
        snap, _ = submit(be.base, models=["kimi", "deepseek"], question=QUESTION)
        runs = snap.get("models") or []
        check("双模型 → 生成 2 条模型执行记录", len(runs) == 2, f"{len(runs)} 条")
        codegen_reqs = codegen_requests()
        check("双模型 → 桩服务收到 2 次代码生成请求", len(codegen_reqs) == 2, f"{len(codegen_reqs)} 次")
        models_called = sorted((r.get("body") or {}).get("model", "") for r in codegen_reqs)
        check("双模型 → 分别用各自的 API 模型名",
              models_called == ["deepseek-chat", "moonshot-v1-8k"], str(models_called))

        by_id = {r.get("model_id"): r for r in runs}
        check("双模型 → 两个模型都各自拿到代码",
              all((by_id.get(m, {}).get("attempts") or []) for m in ("kimi", "deepseek")),
              str({k: len(v.get("attempts") or []) for k, v in by_id.items()}))
        check("双模型 → 步骤状态互不覆盖（各自 generate_code=done）",
              all(steps_of(r).get("generate_code", {}).get("status") == "done" for r in runs),
              str({r.get("model_id"): steps_of(r).get("generate_code", {}).get("status") for r in runs}))
        check("双模型 → 没有串到别人的报错",
              all("DeepSeek" not in (by_id["kimi"].get("error") or "")
                  and "Kimi" not in (by_id["deepseek"].get("error") or "") for _ in [0]),
              f"kimi:{(by_id.get('kimi',{}).get('error') or '')[:30]} | ds:{(by_id.get('deepseek',{}).get('error') or '')[:30]}")

        calls = codegen_calls(be.db_path)
        check("双模型 → generate_code 记录各 1 条共 2 条", len(calls) == 2, f"{len(calls)} 条")
        check("双模型 → 两条记录的 api_model 不同",
              sorted(c.get("api_model") or "" for c in calls) == ["deepseek-chat", "moonshot-v1-8k"],
              str(sorted(c.get("api_model") or "" for c in calls)))
        check("双模型 → 任务整体 partial（代码都被真实执行，A11~A13 未实现）",
              snap.get("status") == "partial", str(snap.get("status")))
        check("双模型 → 两个模型的 execute_code 都是 done",
              all(steps_of(r).get("execute_code", {}).get("status") == "done" for r in runs),
              str({r.get("model_id"): steps_of(r).get("execute_code", {}).get("status") for r in runs}))
        check("双模型 → 两个模型状态都变 online",
              all(_model_status(be.base).get(m) == "online" for m in ("kimi", "deepseek")),
              str(_model_status(be.base)))
    finally:
        be.stop()
        stub.stop()


def main() -> int:
    scenario_ok()
    scenario_two_models()
    scenario_errors()
    scenario_bad_url()
    scenario_unconfigured()
    print(f"\n通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        print("失败项：" + "；".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

