r"""A11 自动纠错的**真实模型**联调脚本（真实 API + 真实 Python 执行 + 真实 SQLite）。

与 tests/test_fix_e2e.py 的区别：
- test_fix_e2e.py 用桩服务，只能证明链路与次数控制；
- 本脚本用 .env 里配置的**真实大模型**（默认 deepseek），代码真的在 A9 执行器里跑，
  修复请求也真的发到厂商接口，因此能证明「真实模型能否按反馈修好代码」。

跑两个场景（都完整走 A8→A9→A10→A11）：
1. 常规任务：CAPM 估计。用于验证**不该纠错时不会乱纠错**（期望重试 0 次）；
2. 百分号字符串列：数据里的收益率写成 "1.20%"，第一次极可能因为字符串参与计算而报错，
   模型需按真实 traceback 改成先清洗再计算。用于验证**真实模型修复后再执行、再判断**。

脚本只读取并打印真实结果，不做任何断言式“美化”：模型没修好就如实打印“未修好”。

用法（在 houduan 目录）：
    .\.venv\Scripts\python.exe tools\real_fix_check.py
    .\.venv\Scripts\python.exe tools\real_fix_check.py --model doubao --scenario 1

前置：.env 里填好真实 API Key；本机没有 Docker，所以脚本用 local 模式并显式允许
（与生产默认的 docker 模式不同，这里只是为了让真实代码能在本机跑起来）。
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


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def dirty_csv(n: int = 4000) -> bytes:
    """前 n-10 行干净、尾部藏一个 "N/A" 的脏值。

    数据画像只抽样前 2000 行，所以提示词里看不出脏值（列仍显示为浮点），
    模型第一版代码通常直接参与计算 → 真实 TypeError/ValueError →
    修复必须按 traceback 加清洗，这是“代码可修”的真实触发条件。
    """
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, n + 1):
        ret = f"{0.004 + (i % 50) * 0.0004:.6f}"
        if i == n - 10:
            ret = "N/A"  # 脏值藏在抽样窗口之外
        rows.append(
            f"{2000 + (i - 1) // 12}-{1 + (i - 1) % 12:02d}-{1 + (i - 1) % 28:02d},"
            f"{ret},{0.003 + (i % 40) * 0.0003:.6f},0.002000"
        )
    return ("\n".join(rows) + "\n").encode("utf-8")


def capm_csv() -> bytes:
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, 61):
        rows.append(
            f"2020-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},"
            f"{0.004 + i * 0.0004:.6f},{0.003 + i * 0.0003:.6f},0.002000"
        )
    return ("\n".join(rows) + "\n").encode("utf-8")


def percent_csv() -> bytes:
    """收益率带百分号的“脏数据”：直接参与计算会 TypeError，必须清洗后才能算。"""
    rows = ["date,stock_ret,mkt_ret,rf"]
    for i in range(1, 61):
        rows.append(
            f"2020-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},"
            f"{(0.4 + i * 0.04):.2f}%,{(0.3 + i * 0.03):.2f}%,0.20%"
        )
    return ("\n".join(rows) + "\n").encode("utf-8")


def gbk_csv() -> bytes:
    """GBK 编码 + 中文列名：pandas 默认按 utf-8 读会 UnicodeDecodeError，必须显式指定编码。

    这是 A11 需求书里点名的“数据文件读取错误，且能通过修改代码解决”的典型场景。
    """
    rows = ["日期,股票收益率,市场收益率,无风险利率"]
    for i in range(1, 61):
        rows.append(
            f"2020-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},"
            f"{0.004 + i * 0.0004:.6f},{0.003 + i * 0.0003:.6f},0.002000"
        )
    return ("\n".join(rows) + "\n").encode("gbk")


class Backend:
    def __init__(self, exec_timeout: int = 120) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fma_fix_real_"))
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
                # 本机没有 Docker：local 模式 + 显式允许（生产默认 docker，不在本脚本改）
                "EXECUTOR_ENABLED": "true",
                "EXECUTOR_MODE": "local",
                "EXECUTOR_ALLOW_INSECURE_LOCAL": "true",
                "EXECUTOR_TIMEOUT_SECONDS": str(self.exec_timeout),
                "FIX_ENABLED": "true",
                "FIX_MAX_RETRIES": "3",
                "DECISION_ENABLED": "true",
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
           filename: str, max_retries: int = 3, timeout: int = 900) -> dict:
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
            "options": {"max_retries": max_retries},
        })
        created.raise_for_status()
        exp_id = created.json().get("experiment_id") or created.json().get("id")
        print(f"  任务已提交：{exp_id}（模型 {models}，max_retries={max_retries}）")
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


def report(snap: dict) -> None:
    print(f"\n  任务终态：{snap.get('status')}｜{snap.get('error', '')[:160]}")
    for run in snap.get("models") or []:
        attempts = run.get("attempts") or []
        print(f"  —— {run.get('model_id')}：{run.get('status')}，执行 {len(attempts)} 次，"
              f"重试 {run.get('retries')} 次")
        for a in attempts:
            dec = (a.get("decision") or {}).get("decision") or "未判断"
            stderr_tail = [ln for ln in (a.get("stderr") or "").strip().splitlines() if ln.strip()]
            print(f"     #{a.get('index')} {a.get('status'):8s} exit={a.get('exit_code')} "
                  f"决策={dec}"
                  + (f" ｜ 修复说明：{(a.get('fix_explanation') or '')[:70]}" if a.get("fix_explanation") else ""))
            if stderr_tail:
                print(f"        错误末行：{stderr_tail[-1][:150]}")
        corr = (attempts[-1].get("correction") if attempts else {}) or {}
        if corr:
            print(f"     纠错：{corr.get('status')}｜已用 {corr.get('retry_count')}/{corr.get('max_retries')}"
                  f"｜{corr.get('reason', '')[:110]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek", help="deepseek / doubao / kimi（需 .env 有 Key）")
    ap.add_argument("--scenario", default="all", help="1~10 / all")
    ap.add_argument("--save", default="", help="把结果 JSON 存到指定路径（便于留证据）")
    args = ap.parse_args()

    scenarios = (
        {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"} if args.scenario == "all"
        else {args.scenario}
    )
    be = Backend().start()
    out = {"model": args.model, "scenarios": {}}
    try:
        if "1" in scenarios:
            print("\n=== 真实场景 1：常规 CAPM 任务（验证不该纠错时不纠错） ===")
            snap = submit(
                be.base, models=[args.model], csv_bytes=capm_csv(), filename="capm_monthly.csv",
                question="用 capm_monthly.csv 估计 CAPM 的 beta 与 alpha，并报告 beta 的 t 统计量。",
            )
            report(snap)
            out["scenarios"]["1_常规任务"] = {
                "status": snap.get("status"),
                "attempts": [len(r.get("attempts") or []) for r in snap.get("models") or []],
                "retries": [r.get("retries") for r in snap.get("models") or []],
                "correction": ((snap.get("models") or [{}])[0].get("attempts") or [{}])[-1].get("correction"),
            }

        if "2" in scenarios:
            print("\n=== 真实场景 2：百分号字符串列（真实运行报错 → 真实模型修复 → 再跑再判） ===")
            snap = submit(
                be.base, models=[args.model], csv_bytes=percent_csv(), filename="returns_pct.csv",
                question="用 returns_pct.csv 估计 CAPM：把收益率列（形如 \"1.20%\"）换算成小数后"
                         "回归 stock_ret 对 mkt_ret，报告 beta 与 t 统计量。",
            )
            report(snap)
            run = (snap.get("models") or [{}])[0]
            attempts = run.get("attempts") or []
            out["scenarios"]["2_百分号数据"] = {
                "status": snap.get("status"),
                "attempts": len(attempts),
                "retries": run.get("retries"),
                "statuses": [a.get("status") for a in attempts],
                "correction": (attempts[-1].get("correction") if attempts else None),
            }

        if "3" in scenarios:
            print("\n=== 真实场景 3：GBK 编码 + 中文列名（首次读取必失败 → 模型按 traceback 修 → 重跑） ===")
            snap = submit(
                be.base, models=[args.model], csv_bytes=gbk_csv(), filename="capm_gbk.csv",
                question="用 capm_gbk.csv（中文列名：日期、股票收益率、市场收益率、无风险利率）"
                         "估计 CAPM：股票收益率对市场收益率回归，报告 beta 与 t 统计量。",
            )
            report(snap)
            run = (snap.get("models") or [{}])[0]
            attempts = run.get("attempts") or []
            out["scenarios"]["3_GBK数据"] = {
                "status": snap.get("status"),
                "attempts": len(attempts),
                "retries": run.get("retries"),
                "statuses": [a.get("status") for a in attempts],
                "first_stderr_tail": [
                    ln for ln in ((attempts[0].get("stderr") or "").strip().splitlines() if attempts else [])
                    if ln.strip()
                ][-1:],
                "correction": (attempts[-1].get("correction") if attempts else None),
            }

        if "4" in scenarios:
            print("\n=== 真实场景 4：严格输出契约（首轮常缺项 → A10 判 needs_revision → 真实修复） ===")
            snap = submit(
                be.base, models=[args.model], csv_bytes=capm_csv(), filename="capm_monthly.csv",
                question="用 capm_monthly.csv 估计 CAPM。必须同时满足："
                         "(1) OLS 估计 alpha、beta；"
                         "(2) 报告 beta 的 t 统计量与 p 值；"
                         "(3) 计算残差一阶自相关系数 rho1；"
                         "(4) 把残差写成工作目录下的 residuals.csv（列名 residual）；"
                         "(5) RESULT_JSON 里必须包含 alpha、beta、t_beta、p_beta、r2、rho1 六个字段。",
            )
            report(snap)
            run = (snap.get("models") or [{}])[0]
            attempts = run.get("attempts") or []
            out["scenarios"]["4_严格输出契约"] = {
                "status": snap.get("status"),
                "attempts": len(attempts),
                "retries": run.get("retries"),
                "statuses": [a.get("status") for a in attempts],
                "decisions": [((a.get("decision") or {}).get("decision")) for a in attempts],
                "fix_explanations": [a.get("fix_explanation") for a in attempts if a.get("fix_explanation")],
                "correction": (attempts[-1].get("correction") if attempts else None),
            }

        if "5" in scenarios:
            print("\n=== 真实场景 5：题目要求数据里没有的因子（考察真实 cannot_repair） ===")
            snap = submit(
                be.base, models=[args.model], csv_bytes=capm_csv(), filename="capm_monthly.csv",
                question="用 capm_monthly.csv 估计 Fama-French 三因子模型，必须报告 SMB 与 HML 的系数与 "
                         "t 统计量，并给出三因子回归结果；数据里的因子按原样使用。",
            )
            report(snap)
            run = (snap.get("models") or [{}])[0]
            attempts = run.get("attempts") or []
            out["scenarios"]["5_数据无法支撑"] = {
                "status": snap.get("status"),
                "attempts": len(attempts),
                "retries": run.get("retries"),
                "statuses": [a.get("status") for a in attempts],
                "decisions": [((a.get("decision") or {}).get("decision")) for a in attempts],
                "correction": (attempts[-1].get("correction") if attempts else None),
            }

        if "6" in scenarios:
            print("\n=== 真实场景 6：抽样窗口外的脏值（首轮真实报错 → 真实修复 → 重跑 → 再判） ===")
            snap = submit(
                be.base, models=[args.model], csv_bytes=dirty_csv(), filename="capm_dirty.csv",
                question="用 capm_dirty.csv 估计 CAPM：股票收益率对市场收益率做 OLS 回归，"
                         "报告 alpha、beta、beta 的 t 统计量与 R²。",
            )
            report(snap)
            run = (snap.get("models") or [{}])[0]
            attempts = run.get("attempts") or []
            out["scenarios"]["6_抽样外脏值"] = {
                "status": snap.get("status"),
                "attempts": len(attempts),
                "retries": run.get("retries"),
                "statuses": [a.get("status") for a in attempts],
                "decisions": [((a.get("decision") or {}).get("decision")) for a in attempts],
                "first_stderr_tail": [
                    ln for ln in ((attempts[0].get("stderr") or "").strip().splitlines() if attempts else [])
                    if ln.strip()
                ][-1:],
                "fix_explanations": [a.get("fix_explanation") for a in attempts if a.get("fix_explanation")],
                "correction": (attempts[-1].get("correction") if attempts else None),
            }
    finally:
        be.stop()

    if "7" in scenarios:
        # 超时属于“可能通过优化代码解决”的代码问题：单独用 20s 超时的实例来验证
        print("\n=== 真实场景 7：首版代码跑太慢触发超时 → 模型优化代码 → 重跑（单独实例，超时 20s） ===")
        be_to = Backend(exec_timeout=20).start()
        try:
            snap = submit(
                be_to.base, models=[args.model], csv_bytes=dirty_csv(1200), filename="capm_boot.csv",
                question="用 capm_boot.csv 估计 CAPM 的 beta，并用 2000 次 bootstrap 给出 beta 的 95% 置信区间；"
                         "每次重抽样都要重新拟合 OLS，最后报告 beta、置信区间下界与上界。",
                timeout=1200,
            )
            report(snap)
            run = (snap.get("models") or [{}])[0]
            attempts = run.get("attempts") or []
            out["scenarios"]["7_超时后优化"] = {
                "status": snap.get("status"),
                "attempts": len(attempts),
                "retries": run.get("retries"),
                "statuses": [a.get("status") for a in attempts],
                "decisions": [((a.get("decision") or {}).get("decision")) for a in attempts],
                "fix_explanations": [a.get("fix_explanation") for a in attempts if a.get("fix_explanation")],
                "correction": (attempts[-1].get("correction") if attempts else None),
            }
        finally:
            be_to.stop()
            print(f"超时实例日志：{be_to.log}")

    if "9" in scenarios:
        print("\n=== 真实场景 9：逐次 statsmodels 拟合的慢任务（20s 超时 → 真实修复或如实停止） ===")
        be_slow = Backend(exec_timeout=20).start()
        try:
            snap = submit(
                be_slow.base, models=[args.model], csv_bytes=capm_csv(), filename="capm_monthly.csv",
                question="用 capm_monthly.csv 估计 CAPM，并做 2000 次 bootstrap 估计 beta 的 95% 置信区间："
                         "每一次重抽样都必须用 statsmodels.api.OLS 重新拟合，并对每次拟合分别做 "
                         "Jarque-Bera 与 Durbin-Watson 检验，最后报告 beta、置信区间上下界、"
                         "以及两次检验 p<0.05 的比例。不要减少重抽样次数。",
                timeout=1500,
            )
            report(snap)
            run = (snap.get("models") or [{}])[0]
            attempts = run.get("attempts") or []
            out["scenarios"]["9_慢任务超时"] = {
                "status": snap.get("status"),
                "attempts": len(attempts),
                "retries": run.get("retries"),
                "statuses": [a.get("status") for a in attempts],
                "decisions": [((a.get("decision") or {}).get("decision")) for a in attempts],
                "fix_explanations": [a.get("fix_explanation") for a in attempts if a.get("fix_explanation")],
                "correction": (attempts[-1].get("correction") if attempts else None),
            }
        finally:
            be_slow.stop()
            print(f"慢任务实例日志：{be_slow.log}")

    if "10" in scenarios:
        print("\n=== 真实场景 10：六项诊断齐备（首轮常漏项 → A10 判 needs_revision → 真实修复补齐） ===")
        be10 = Backend().start()
        try:
            snap = submit(
                be10.base, models=[args.model], csv_bytes=capm_csv(), filename="capm_monthly.csv",
                question="用 capm_monthly.csv 估计 CAPM，并在 RESULT_JSON 里一次性给出这 8 个字段："
                         "alpha、beta、t_beta（普通 OLS 的 t 值）、nw_t_lag6（Newey-West lag=6 的 t 值）、"
                         "bg_p（Breusch-Godfrey LM 检验 p 值，滞后 4 阶）、white_p（White 异方差检验 p 值）、"
                         "reset_p（Ramsey RESET 检验 p 值）、jb_p（残差 Jarque-Bera 检验 p 值）。"
                         "同时用文字说明每个检验的结论。",
            )
            report(snap)
            run = (snap.get("models") or [{}])[0]
            attempts = run.get("attempts") or []
            out["scenarios"]["10_六项诊断"] = {
                "status": snap.get("status"),
                "attempts": len(attempts),
                "retries": run.get("retries"),
                "statuses": [a.get("status") for a in attempts],
                "decisions": [((a.get("decision") or {}).get("decision")) for a in attempts],
                "fix_explanations": [a.get("fix_explanation") for a in attempts if a.get("fix_explanation")],
                "changed_points": [
                    a.get("fix_changed_points") for a in attempts if a.get("fix_changed_points")
                ],
                "correction": (attempts[-1].get("correction") if attempts else None),
            }
        finally:
            be10.stop()
            print(f"场景 10 实例日志：{be10.log}")

    print("\n" + "=" * 66)
    print("真实联调结果（原样输出，未修好就是未修好）：")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    if args.save:
        target = Path(args.save)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"结果已保存：{target}")
    print(f"后端日志：{be.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
