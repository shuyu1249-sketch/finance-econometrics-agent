r"""模型调用链路的端到端测试（真实 HTTP + 真实后台线程 + 真实 SQLite）。

⚠️ 重要说明：
本脚本用 LLM_FAKE=true 启动后端，四个模型被替换为**不联网的假适配器**，
目的是验证「任务 → 提示词 → 适配器 → 代码抽取 → 落库 → 状态机 → 前端快照」
这条链路和各类异常分支。它**不能替代真实模型调用**，真实调用请用
    .\.venv\Scripts\python.exe tools\real_llm_check.py
（需要先在 .env 里填好 API Key）。

本脚本自己拉起 uvicorn（临时端口 + 临时数据库 + 临时上传目录），
不会污染 backend/data/app.db，也不需要事先启动后端。

运行：
    .\.venv\Scripts\python.exe tests\test_llm_e2e.py
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
PASSED: list[str] = []
FAILED: list[str] = []
FAKE_KEY = "sk-fake-key-0123456789abcdef"


def check(name: str, cond: bool, detail: str = "") -> bool:
    if cond:
        PASSED.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_csv() -> bytes:
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, 49):
        rows.append(f"2019-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},"
                    f"{0.004 + i * 0.0004:.6f},{0.003 + i * 0.0003:.6f},0.002000")
    return ("\n".join(rows) + "\n").encode("utf-8")


class Server:
    """临时后端进程：独立数据库/上传目录，跑完即清理。"""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.tmp = Path(tempfile.mkdtemp(prefix=f"fma_e2e_{mode}_"))
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.db_path = self.tmp / "app.db"
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        env = dict(os.environ)
        env.update(
            {
                "DATABASE_URL": "sqlite:///" + self.db_path.as_posix(),
                "UPLOAD_DIR": str(self.tmp / "uploads"),
                "DATA_DIR": str(self.tmp / "data"),
                "DOUBAO_API_KEY": FAKE_KEY,
                "DOUBAO_MODEL": "ep-fake-2026",
                "LLM_FAKE": "true",
                "LLM_FAKE_MODE": self.mode,
                # 本机无 Docker：显式选择 local 开发模式（生产默认 docker 且禁止自动降级）
                "EXECUTOR_MODE": "local",
                "EXECUTOR_ALLOW_INSECURE_LOCAL": "true",
                "WORKER_POLL_SECONDS": "0.2",
                "LOG_LEVEL": "warning",
            }
        )
        self.proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 40
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"后端进程退出（code={self.proc.returncode}）")
            try:
                if httpx.get(f"{self.base}/api/health", timeout=2).status_code == 200:
                    return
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


def new_session(client: httpx.Client, base: str) -> str:
    data = client.post(f"{base}/api/auth/session", json={}).json()
    return data.get("token", "")


def run_task(base: str, *, models: list[str], db_path: Path, question: str) -> dict:
    """上传 CSV → 提交任务 → 轮询直到终态，返回快照。"""
    with httpx.Client(timeout=30) as client:
        token = new_session(client, base)
        headers = {"Authorization": f"Bearer {token}"}
        up = client.post(
            f"{base}/api/files",
            headers=headers,
            files={"file": ("capm_monthly.csv", make_csv(), "text/csv")},
            data={"kind": "data"},
        )
        up.raise_for_status()
        file_row = up.json()
        assert file_row.get("file_id"), f"上传返回异常：{file_row}"

        created = client.post(
            f"{base}/api/experiment",
            headers=headers,
            json={
                "question": {"text": question},
                "data_files": [{"file_id": file_row["file_id"]}],
                "models": models,
                "options": {"max_retries": 3},
            },
        )
        created.raise_for_status()
        exp_id = created.json().get("experiment_id") or created.json().get("id")
        assert exp_id, f"提交返回异常：{created.json()}"

        deadline = time.time() + 90
        snap: dict = {}
        while time.time() < deadline:
            resp = client.get(f"{base}/api/experiment/{exp_id}", headers=headers)
            resp.raise_for_status()
            snap = resp.json()
            status = snap.get("status") or (snap.get("experiment") or {}).get("status")
            if status in {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}:
                return snap
            time.sleep(0.5)
        raise RuntimeError(f"任务 {exp_id} 90 秒内未进入终态：{json.dumps(snap, ensure_ascii=False)[:400]}")


def model_calls(db_path: Path) -> list[dict]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT * FROM model_calls ORDER BY id").fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def scenario_ok() -> None:
    print("\n=== 场景 1：正常生成代码（假适配器，验证链路） ===")
    srv = Server("ok")
    srv.start()
    try:
        question = "用上传的月度数据估计 CAPM 的 beta，并用 t 检验判断 beta 是否显著大于 1。"
        snap = run_task(srv.base, models=["doubao"], db_path=srv.db_path, question=question)

        # A9：代码会被真实执行；A10：执行日志会发回模型判断完成度；A11：按 A10 结论决定是否修代码。
        # 终态仍是 partial：这是 A7 以来“只要有模型成功就记部分完成”的既有口径（A13 未改动 status）
        check("任务进入终态 partial（代码已执行，既有终态口径）", snap.get("status") == "partial",
              str(snap.get("status")))
        runs = snap.get("models") or []
        check("快照包含 1 个模型执行记录", len(runs) == 1, str(len(runs)))
        run = runs[0] if runs else {}
        steps = {s.get("key"): s for s in (run.get("steps") or [])}
        check("generate_code 步骤 = done", steps.get("generate_code", {}).get("status") == "done",
              str(steps.get("generate_code", {}).get("status")))
        check("generate_code message 含行数与耗时",
              "行" in (steps.get("generate_code", {}).get("message") or ""),
              str(steps.get("generate_code", {}).get("message"))[:80])
        check("execute_code 步骤 = done", steps.get("execute_code", {}).get("status") == "done",
              str(steps.get("execute_code", {}).get("status")))
        check("inspect 步骤 = done（A10 决策已完成）", steps.get("inspect", {}).get("status") == "done",
              str(steps.get("inspect", {}).get("status")))
        fix_st = steps.get("fix_code", {}).get("status")
        check("fix_code 步骤已结束（A11 已实现：done/skipped/err，不得停在 pending）",
              fix_st in {"done", "skipped", "err"}, str(fix_st))
        check("后续步骤不再 pending",
              all(s.get("status") != "pending" for s in (run.get("steps") or [])))

        attempts = run.get("attempts") or []
        check("attempts 第 1 条已写入", len(attempts) == 1, str(len(attempts)))
        code = (attempts[0].get("code") if attempts else "") or ""
        check("attempts 里是真实抽取的代码", "read_csv" in code and "RESULT_JSON" in code, code[:60].replace("\n", " "))
        check("attempt 已记录真实执行结果", attempts and attempts[0].get("status") == "success"
              and attempts[0].get("exit_code") == 0,
              str(attempts and (attempts[0].get("status"), attempts[0].get("exit_code"))))
        check("attempt 里有真实 stdout（假适配器代码会打印 RESULT_JSON）",
              attempts and "RESULT_JSON" in (attempts[0].get("stdout") or ""),
              str(attempts and (attempts[0].get("stdout") or "")[:80]))
        check("retries = 0（本阶段没有代码重试）", run.get("retries") == 0, str(run.get("retries")))
        check("answer 保持空字符串（没有编造答案）", run.get("answer") == "", repr(run.get("answer")))
        check("metrics 保持空列表", run.get("metrics") == [], str(run.get("metrics")))

        err = run.get("error") or ""
        check("执行成功时 run.error 为空（有真实输出就不写报错）", err == "", err[:120])

        models_public = httpx.get(f"{srv.base}/api/models", timeout=10).json()
        doubao = next((m for m in (models_public.get("models") or []) if m.get("id") == "doubao"), None)
        check("调用成功后模型状态变 online", bool(doubao) and doubao.get("status") == "online",
              str(doubao and doubao.get("status")))

        raw = json.dumps(snap, ensure_ascii=False)
        check("快照里没有 API Key", FAKE_KEY not in raw and "sk-fake" not in raw)
        models_raw = json.dumps(models_public, ensure_ascii=False)
        check("公开模型列表里没有 API Key", FAKE_KEY not in models_raw and "key_configured" not in models_raw)

        calls = [c for c in model_calls(srv.db_path) if c.get("purpose") == "generate_code"]
        check("model_calls 落库 1 条 generate_code", len(calls) == 1, str(len(calls)))
        if calls:
            row = calls[0]
            prompt = row.get("prompt_text") or ""
            check("调用记录 status=ok", row.get("status") == "ok")
            check("调用记录含 api_model", row.get("api_model") == "ep-fake-2026", str(row.get("api_model")))
            check("提示词里含题目原文", "CAPM" in prompt)
            check("提示词里含字段名与类型", "stock_ret(浮点)" in prompt, prompt[:0])
            check("提示词里含样本量", "48 行" in prompt)
            check("调用记录不含 Key", FAKE_KEY not in (prompt + (row.get("raw_text") or "") + (row.get("code") or "")))
            check("调用记录存了 usage", bool(row.get("usage_json")) and "total_tokens" in (row.get("usage_json") or ""))
    finally:
        srv.stop()


def scenario_auth() -> None:
    print("\n=== 场景 2：鉴权失败（401） ===")
    srv = Server("auth")
    srv.start()
    try:
        snap = run_task(srv.base, models=["doubao"], db_path=srv.db_path, question="估计 CAPM beta")
        run = (snap.get("models") or [{}])[0]
        steps = {s.get("key"): s for s in (run.get("steps") or [])}
        check("鉴权失败：generate_code = err", steps.get("generate_code", {}).get("status") == "err")
        check("鉴权失败：文案点明 Key", "鉴权失败" in (run.get("error") or ""), (run.get("error") or "")[:100])
        check("鉴权失败：没有写入任何代码", (run.get("attempts") or []) == [])
        check("鉴权失败：任务终态 failed", snap.get("status") == "failed")

        resp = httpx.get(f"{srv.base}/api/models", timeout=10).json()
        doubao = next((m for m in (resp.get("models") or []) if m.get("id") == "doubao"), None)
        check("鉴权失败后模型转 offline（前端会禁用）", bool(doubao) and doubao.get("status") == "offline",
              str(doubao and doubao.get("status")))

        calls = model_calls(srv.db_path)
        check("失败也留痕：model_calls 有 1 条 error", len(calls) == 1 and calls[0].get("status") == "error"
              and calls[0].get("error_code") == "auth", str(calls[0].get("error_code") if calls else None))
    finally:
        srv.stop()


def scenario_no_code() -> None:
    print("\n=== 场景 3：模型只回文字、不给代码 ===")
    srv = Server("no_code")
    srv.start()
    try:
        snap = run_task(srv.base, models=["doubao"], db_path=srv.db_path, question="估计 CAPM beta")
        run = (snap.get("models") or [{}])[0]
        check("无代码：generate_code = err", {s.get("key"): s for s in (run.get("steps") or [])}
              .get("generate_code", {}).get("status") == "err")
        check("无代码：文案明确指出未返回可执行代码", "未返回可执行的 Python 代码" in (run.get("error") or ""),
              (run.get("error") or "")[:120])
        check("无代码：绝不把说明文字当代码写入 attempts", (run.get("attempts") or []) == [])
        calls = model_calls(srv.db_path)
        check("无代码：原文被留存便于排查", bool(calls) and "抱歉" in (calls[0].get("raw_text") or ""))
        check("无代码：error_code=no_code", bool(calls) and calls[0].get("error_code") == "no_code",
              str(calls[0].get("error_code") if calls else None))
    finally:
        srv.stop()


def main() -> int:
    scenario_ok()
    scenario_auth()
    scenario_no_code()
    print(f"\n通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        print("失败项：" + "；".join(FAILED))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

