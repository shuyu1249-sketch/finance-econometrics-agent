r"""A12 独立结果校验的**真实模型**联调脚本（真实 API + 真实 Python 执行 + 真实 SQLite）。

与 tests/test_validation_e2e.py 的区别：
- e2e 用桩模型，只能证明链路、判定规则与独立性；
- 本脚本用 .env 里配置的真实大模型（默认 deepseek）真的写代码、真的在 A9 执行，
  A12 用**原始数据独立重算**去核对模型给的结果，因此能证明：
  1) A12 在真实输出上能跑通、能给出可读的失败原因；
  2) 模型算对了 A12 会通过，算漏了/算错了 A12 会拦住；
  3) 全程不额外调用模型（校验阶段只读执行记录）。

三个真实场景（都完整走 A8→A9→A10→A11→A12）：
  A. 常规 CAPM，题目明确要 alpha/beta/t/p/R² → 期望 passed（或至少不是 failed）
  B. 在 A 基础上多要一个 Durbin-Watson（模型常漏）→ 漏了就该 failed 并列出缺项
  C. 题目要数据里没有的 size（规模因子）→ 不因为代码跑通就判通过

脚本不做“美化”：模型没做到就如实打印 A12 的 failed / unverifiable 结论。

用法（在 houduan 目录）：
    .\.venv\Scripts\python.exe tools\real_validation_check.py
    .\.venv\Scripts\python.exe tools\real_validation_check.py --model deepseek --scenario A --save docs\evidence\real_validation.json

前置：.env 里填好真实 API Key；本机没有 Docker，脚本用 local 模式并显式允许
（与生产默认 docker 模式不同，只为让真实代码能在本机跑起来）。
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

CAPM_Q = (
    "使用CAPM模型分析基金超额收益与市场超额收益之间的关系，"
    "计算alpha、beta、t统计量、p值和R2，并说明回归结果。"
)
CAPM_DW_Q = (
    "使用CAPM模型分析基金超额收益与市场超额收益之间的关系，"
    "计算alpha、beta、t统计量、p值、R2，以及 Durbin-Watson 统计量 dw，并说明回归结果。"
)
SIZE_Q = (
    "使用 size（公司规模）和 mkt_ret 解释 stock_ret 的收益，"
    "报告 size 的回归系数 beta、t 统计量和 R2，并说明结果。"
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def capm_csv(n: int = 120) -> bytes:
    """带噪声的月度 CAPM 数据：y = 0.001 + 1.10x + eps，rf 固定 0.002。"""
    import numpy as np

    rng = np.random.default_rng(20261220)
    x = rng.normal(0.006, 0.045, n)
    y = 0.001 + 1.10 * x + rng.normal(0, 0.018, n)
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(n):
        year = 2010 + i // 12
        month = 1 + i % 12
        rows.append(f"{year}-{month:02d}-01,{y[i]:.6f},{x[i]:.6f},0.002000")
    return ("\n".join(rows) + "\n").encode("utf-8")


class Backend:
    def __init__(self, exec_timeout: int = 180) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fma_validation_real_"))
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.db_path = self.tmp / "app.db"
        self.log = self.tmp / "backend.log"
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
                "LLM_FAKE": "false",
                "EXECUTOR_ENABLED": "true",
                "EXECUTOR_MODE": "local",
                "EXECUTOR_ALLOW_INSECURE_LOCAL": "true",
                "EXECUTOR_TIMEOUT_SECONDS": str(self.exec_timeout),
                "FIX_ENABLED": "true",
                "FIX_MAX_RETRIES": "3",
                "DECISION_ENABLED": "true",
                "VALIDATION_ENABLED": "true",
                "WORKER_POLL_SECONDS": "0.3",
                "LOG_LEVEL": "info",
            }
        )
        self._fh = open(self.log, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "info"],
            cwd=str(ROOT), env=env, stdout=self._fh, stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"后端退出，日志：{self.log}")
            try:
                if httpx.get(f"{self.base}/api/health", timeout=2).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise RuntimeError("后端启动超时")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        try:
            self._fh.close()
        except Exception:
            pass


def submit(base: str, *, models: list[str], question: str, csv_bytes: bytes,
           filename: str, timeout: int = 1200) -> dict:
    with httpx.Client(timeout=120) as client:
        token = client.post(f"{base}/api/auth/session", json={}).json().get("token", "")
        headers = {"Authorization": f"Bearer {token}"}
        up = client.post(
            f"{base}/api/files", headers=headers,
            files={"file": (filename, csv_bytes, "text/csv")},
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
        print(f"  任务已提交：{exp_id}")
        deadline = time.time() + timeout
        snap: dict = {}
        while time.time() < deadline:
            snap = client.get(f"{base}/api/experiment/{exp_id}", headers=headers).json()
            status = snap.get("status") or (snap.get("experiment") or {}).get("status")
            if status in {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}:
                snap["_id"] = exp_id
                return snap
            time.sleep(1.5)
        raise RuntimeError(f"任务 {exp_id} 未在 {timeout}s 内结束")


def print_report(snap: dict) -> dict:
    """打印真实执行 + A12 校验的完整结论，返回可存盘的摘要。"""
    out: dict = {"experiment_id": snap.get("_id"), "status": snap.get("status"), "models": {}}
    print(f"\n  任务终态：{snap.get('status')}｜{(snap.get('error') or '')[:200]}")
    for run in snap.get("models") or []:
        attempts = run.get("attempts") or []
        print(f"  —— {run.get('model_id')}：{run.get('status')}，执行 {len(attempts)} 次，"
              f"重试 {run.get('retries')} 次")
        for a in attempts:
            dec = (a.get("decision") or {}).get("decision") or "未判断"
            print(f"     #{a.get('index')} {a.get('status'):8s} exit={a.get('exit_code')} 决策={dec}")
        corr = (attempts[-1].get("correction") if attempts else {}) or {}
        if corr:
            print(f"     纠错：{corr.get('status')}｜{corr.get('retry_count')}/{corr.get('max_retries')}")

        report = (snap.get("validation") or {}).get("models", {}).get(run.get("model_id")) or {}
        print(f"     A12 独立校验：{report.get('validation_status')}｜{report.get('summary', '')}")
        for c in report.get("checks") or []:
            print(f"       [{c.get('status'):12s}] ({c.get('category')}) {c.get('name')}"
                  + (f"｜{c.get('actual')[:90]}" if c.get("actual") else ""))
        out["models"][run.get("model_id")] = {
            "attempts": len(attempts),
            "retries": run.get("retries"),
            "correction": corr.get("status"),
            "validation": {
                "status": report.get("validation_status"),
                "summary": report.get("summary"),
                "counts": {k: report.get(k) for k in
                           ("passed_count", "failed_count", "partial_count", "unverifiable_count")},
                "checks": [
                    {k: c.get(k) for k in ("category", "name", "status", "expected", "actual", "evidence", "message")}
                    for c in report.get("checks") or []
                ],
            },
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek", help="deepseek / doubao / kimi（需 .env 有 Key）")
    ap.add_argument("--scenario", default="all", help="A / B / C / all")
    ap.add_argument("--save", default="", help="把结果 JSON 存到指定路径（便于留证据）")
    args = ap.parse_args()

    scenarios = {"A", "B", "C"} if args.scenario == "all" else {args.scenario.upper()}
    be = Backend().start()
    out = {"model": args.model, "scenarios": {}}
    try:
        if "A" in scenarios:
            print("\n=== 真实场景 A：常规 CAPM（题目要 alpha/beta/t/p/R²） ===")
            snap = submit(be.base, models=[args.model], question=CAPM_Q,
                          csv_bytes=capm_csv(), filename="capm_monthly.csv")
            out["scenarios"]["A_常规CAPM"] = print_report(snap)

        if "B" in scenarios:
            print("\n=== 真实场景 B：多要一个 Durbin-Watson（模型常漏） ===")
            snap = submit(be.base, models=[args.model], question=CAPM_DW_Q,
                          csv_bytes=capm_csv(), filename="capm_monthly.csv")
            out["scenarios"]["B_要求dw"] = print_report(snap)

        if "C" in scenarios:
            print("\n=== 真实场景 C：题目要数据里没有的 size ===")
            snap = submit(be.base, models=[args.model], question=SIZE_Q,
                          csv_bytes=capm_csv(), filename="capm_monthly.csv")
            out["scenarios"]["C_缺变量size"] = print_report(snap)
    finally:
        be.stop()

    if args.save:
        path = Path(args.save)
        if not path.is_absolute():
            path = ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已保存：{path}")

    print("\n说明：以上是**真实模型 + 真实执行 + 真实独立重算**的结果，脚本不修改也不美化结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
