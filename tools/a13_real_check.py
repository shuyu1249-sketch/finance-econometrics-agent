r"""A13 结果输出：**真实模型 + 真实执行 + 真实校验**的联调与截图脚本。

它做的事情：
1. 用临时数据库启动真实后端（uvicorn，本机 local 执行器，.env 里的真实 API Key）；
2. 用真实任务跑若干场景（A8→A9→A10→A11→A12 全链路）；
3. 对每个场景直接读 `GET /api/experiment/{id}` 的**真实响应**，检查 A13 结果页
   依赖的派生字段（outcome / final_answer / result_metrics / decision / correction /
   validation）是否真的存在；
4. 用真实浏览器（Edge headless + CDP，见 tools/a13_shot.js）打开结果页截图。

脚本不写入任何模拟结果：页面看到什么，就是后端返回什么。

用法（在 houduan 目录）：
    .\.venv\Scripts\python.exe tools\a13_real_check.py
    .\.venv\Scripts\python.exe tools\a13_real_check.py --scenario A B --model deepseek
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
FIXTURE = ROOT / "tests" / "fixtures" / "capm_monthly.csv"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CAPM_Q = (
    "使用CAPM模型分析基金超额收益与市场超额收益之间的关系，"
    "计算alpha、beta、t统计量、p值和R2，并说明回归结果。"
)
# 故意要求一个数据文件里没有的因子（SMB）：模型只能报缺失或硬凑，
# A12 的“要求检查/指标检查”会判 failed（执行成功但要求未满足）
SMB_Q = (
    "使用CAPM模型分析基金超额收益与市场超额收益之间的关系，"
    "并在同一个回归中加入规模因子 SMB 作为解释变量，"
    "报告 alpha、beta、SMB系数、t统计量、p值和R2，并说明回归结果。"
)
# 数据文件用分号分隔：模型默认 pd.read_csv 会读成一列，第一次执行真的报错，
# 再由 A11 按错误信息改成正确分隔符 → 产生真实的自动纠错过程
NET_Q = (
    "数据文件是一份基金与市场的月度收益数据，请做 CAPM 回归："
    "计算基金超额收益与市场超额收益，估算 alpha、beta、t统计量、p值和R2，"
    "并在最后输出 RESULT_JSON，说明回归结果。"
)


def capm_csv(n: int = 120, sep: str = ",") -> bytes:
    """确定性生成一份月度 CAPM 数据（y = 0.001 + 1.10x + eps，rf 固定 0.002）。

    用生成的数据而不是“随便挑一列”：A12 会用原始数据独立重算，
    真实模型算对了就该 passed，算错了就该 failed，脚本不做干预。
    `sep` 用来造“分隔符不是逗号”的 CSV：模型默认 pd.read_csv 会读成一列，
    第一次执行真的报 KeyError，A11 再按错误信息改成正确的分隔符。
    """
    import numpy as np

    rng = np.random.default_rng(20261220)
    x = rng.normal(0.006, 0.045, n)
    y = 0.001 + 1.10 * x + rng.normal(0, 0.018, n)
    rows = [sep.join(["date", "stock_ret", "mkt_ret", "rf"])]
    for i in range(n):
        year = 2010 + i // 12
        month = 1 + i % 12
        rows.append(sep.join([f"{year}-{month:02d}-01", f"{y[i]:.6f}", f"{x[i]:.6f}", "0.002000"]))
    return ("\n".join(rows) + "\n").encode("utf-8")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Backend:
    def __init__(self, mode: str = "local", timeout: int = 120) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="fma_a13_"))
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.db_path = self.tmp / "app.db"
        self.log = self.tmp / "backend.log"
        self.mode = mode
        self.exec_timeout = timeout
        self.proc: subprocess.Popen | None = None
        self._fh = None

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
                "EXECUTOR_MODE": self.mode,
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
                raise RuntimeError("后端退出，日志：" + str(self.log))
            try:
                if httpx.get(self.base + "/api/health", timeout=2).status_code == 200:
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
            if self._fh:
                self._fh.close()
        except Exception:
            pass


class Browser:
    """Edge headless + CDP，用来给真实页面截图（不注入任何数据）。"""

    def __init__(self, port: int = 9333) -> None:
        self.port = port
        self.profile = Path(tempfile.mkdtemp(prefix="fma_a13_browser_"))
        self.proc: subprocess.Popen | None = None

    def start(self) -> "Browser":
        if not EDGE.exists():
            return self
        self.proc = subprocess.Popen(
            [str(EDGE), "--headless=new", f"--remote-debugging-port={self.port}",
             f"--user-data-dir={self.profile}", "--no-first-run", "--no-default-browser-check",
             "--disable-gpu", "--hide-scrollbars", "--window-size=1440,1000", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{self.port}/json/version", timeout=1).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.4)
        return self

    def shot(self, base: str, token: str, hash_: str, out: Path, full: bool = True, wait: int = 3500,
             width: int | None = None, height: int | None = None, click: str = "") -> dict:
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["node", str(ROOT / "tools" / "a13_shot.js"), "--base", base, "--token", token,
               "--hash", hash_, "--out", str(out), "--cdp", str(self.port), "--wait", str(wait)]
        if width:
            cmd += ["--width", str(width)]
        if height:
            cmd += ["--height", str(height)]
        if click:
            cmd += ["--click", click]
        if not full:
            cmd.append("--no-full")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            print("    截图失败：" + (r.stderr or "").strip()[:300])
            return {}
        print("    截图：" + str(out) + " " + r.stdout.strip()[:200])
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            return {}

    def ui(self, base: str, token: str, hash_: str, wait: int = 3500) -> dict:
        """在真实页面上点按钮，返回交互检查结果（tools/a13_ui_check.js）。"""
        cmd = ["node", str(ROOT / "tools" / "a13_ui_check.js"), "--base", base, "--token", token,
               "--hash", hash_, "--cdp", str(self.port), "--wait", str(wait)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            print("    交互检查失败：" + (r.stderr or "").strip()[:300])
            return {"checks": [], "error": (r.stderr or "").strip()[:300]}
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as exc:  # noqa: BLE001
            return {"checks": [], "error": f"结果解析失败 {exc}"}

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def create_task(base: str, token: str, *, question: str, model, filename: str,
                csv_bytes: bytes) -> str:
    headers = {"Authorization": f"Bearer {token}"}
    models = [model] if isinstance(model, str) else list(model)
    with httpx.Client(timeout=120) as client:
        up = client.post(base + "/api/files", headers=headers,
                         files={"file": (filename, csv_bytes, "text/csv")}, data={"kind": "data"})
        up.raise_for_status()
        created = client.post(base + "/api/experiment", headers=headers, json={
            "question": {"text": question},
            "data_files": [{"file_id": up.json()["file_id"]}],
            "models": models,
            "options": {"max_retries": 3},
        })
        created.raise_for_status()
        body = created.json()
        exp_id = str(body.get("experiment_id") or body.get("id"))
        print("    任务已提交：" + exp_id)
        return exp_id


def wait_done(base: str, token: str, exp_id: str, timeout: int = 900) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(timeout=120) as client:
        deadline = time.time() + timeout
        while time.time() < deadline:
            snap = client.get(base + f"/api/experiment/{exp_id}", headers=headers).json()
            if snap.get("status") in {"succeeded", "partial", "failed", "error", "cancelled", "timeout"}:
                snap["_id"] = exp_id
                return snap
            time.sleep(2)
    raise RuntimeError("任务未在限定时间内结束：" + exp_id)


def submit(base: str, token: str, *, question: str, model, filename: str,
           csv_bytes: bytes, timeout: int = 900) -> dict:
    exp_id = create_task(base, token, question=question, model=model,
                         filename=filename, csv_bytes=csv_bytes)
    return wait_done(base, token, exp_id, timeout=timeout)


def perm_probe(base: str, owner_token: str, exp_id: str) -> dict:
    """权限实测：另一个普通用户 / 未登录，都不能读到这个任务。"""
    with httpx.Client(timeout=30) as client:
        other = client.post(base + "/api/auth/session", json={}).json().get("token", "")
        out = {"exp_id": exp_id, "checks": []}

        def rec(name, resp, expect):
            out["checks"].append({"name": name, "status": resp.status_code, "expect": expect,
                                  "ok": resp.status_code == expect})

        rec("任务所有者读取", client.get(base + f"/api/experiment/{exp_id}",
                                        headers={"Authorization": f"Bearer {owner_token}"}), 200)
        rec("其他普通用户读取", client.get(base + f"/api/experiment/{exp_id}",
                                          headers={"Authorization": f"Bearer {other}"}), 403)
        rec("未登录读取", client.get(base + f"/api/experiment/{exp_id}"), 401)
        rec("其他普通用户申请 stream-ticket",
            client.post(base + f"/api/experiment/{exp_id}/stream-ticket",
                        headers={"Authorization": f"Bearer {other}"}), 403)
        rec("其他普通用户尝试取消任务",
            client.post(base + f"/api/experiment/{exp_id}/cancel",
                        headers={"Authorization": f"Bearer {other}"}), 403)
    return out


def summarize(snap: dict) -> dict:
    """只做事实汇总：不改写、不补齐。"""
    out = {
        "experiment_id": snap.get("_id"),
        "status": snap.get("status"),
        "outcome": snap.get("outcome"),
        "duration_ms": snap.get("duration_ms"),
        "models": [],
    }
    for run in snap.get("models") or []:
        attempts = run.get("attempts") or []
        rep = run.get("validation") or {}
        dec = run.get("decision") or {}
        corr = run.get("correction") or {}
        out["models"].append({
            "model_id": run.get("model_id"),
            "status": run.get("status"),
            "attempts": len(attempts),
            "retries": run.get("retries"),
            "final_answer_len": len(run.get("final_answer") or ""),
            "final_answer_source": run.get("final_answer_source"),
            "result_json_ok": run.get("result_json_ok"),
            "result_metrics": [r.get("key") for r in (run.get("result_metrics") or [])],
            "decision": dec.get("decision"),
            "correction_status": corr.get("status"),
            "correction_retries": corr.get("retry_count"),
            "validation_status": rep.get("validation_status"),
            "validation_counts": {k: rep.get(k) for k in
                                  ("passed_count", "failed_count", "partial_count", "unverifiable_count")},
            "validation_checks": [
                {k: c.get(k) for k in ("category", "name", "status", "expected", "actual", "evidence", "message")}
                for c in (rep.get("checks") or [])
            ],
            "attempt_status": [(a.get("index"), a.get("status"), (a.get("correction") or {}).get("retry_count"))
                               for a in attempts],
            "fix_notes": [(a.get("index"), a.get("fix_explanation") or a.get("fix_note"),
                           a.get("fix_changed_points")) for a in attempts if a.get("generated_by") == "fix"],
        })
    return out


def print_facts(s: dict) -> None:
    print(f"    终态 status={s['status']}  outcome={json.dumps(s['outcome'], ensure_ascii=False)}")
    for m in s["models"]:
        print(f"    {m['model_id']}: {m['status']} 执行 {m['attempts']} 次 / 重试 {m['retries']} "
              f"| 结论 {m['final_answer_len']} 字（{m['final_answer_source'] or '无'}）"
              f"| 指标 {len(m['result_metrics'])} 个 | A10 {m['decision']} | A12 {m['validation_status']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek")
    ap.add_argument("--scenario", nargs="*", default=["A", "B", "C", "D"])
    ap.add_argument("--shot-dir", default=str(ROOT / "docs" / "evidence" / "a13_screens"))
    ap.add_argument("--save", default=str(ROOT / "docs" / "evidence" / "a13_real_scenarios.json"))
    ap.add_argument("--ui-check", action="store_true", help="在真实页面上点按钮做交互检查")
    args = ap.parse_args()

    shot_dir = Path(args.shot_dir)
    shot_dir.mkdir(parents=True, exist_ok=True)
    evidence: dict = {"model": args.model, "scenarios": {}}
    want = {s.upper() for s in args.scenario}

    be = Backend(mode="local", timeout=120).start()
    browser = Browser().start()
    try:
        with httpx.Client(timeout=60) as client:
            token = client.post(be.base + "/api/auth/session", json={}).json().get("token", "")
        print("    访客会话已建立：" + token[:12] + "…")

        scenarios = [
            ("A", "正常完成（CAPM，题目要 alpha/beta/t/p/R²）", CAPM_Q, capm_csv()),
            ("B", "A12 校验未通过（题目要 SMB，数据里没有这个因子）", SMB_Q, capm_csv()),
            ("C", "自动纠错（数据文件用分号分隔，模型首次按逗号读必报错）", NET_Q, capm_csv(sep=";")),
        ]
        for code, title, question, data in scenarios:
            if code not in want:
                continue
            print(f"\n=== 场景 {code}：{title} ===")
            snap = submit(be.base, token, question=question, model=args.model,
                          filename="capm_monthly.csv", csv_bytes=data)
            s = summarize(snap)
            print_facts(s)
            if code == "C" and not any(a[2] for a in s["models"][0]["attempt_status"]):
                print("    [注意] 本次没有触发自动纠错（首次执行没报错），需要换更难的场景再试")
            evidence["scenarios"][code] = s
            browser.shot(be.base, token, "#/result/" + str(snap["_id"]),
                         shot_dir / f"{code}-result.png", full=True)
            if code == "A":  # 窄屏适配证据（1024 宽）
                browser.shot(be.base, token, "#/result/" + str(snap["_id"]),
                             shot_dir / "A-narrow-1024.png", full=True, width=1024, height=900)
                # A13 权限实测：换一个普通用户 / 不登录，都应该读不到这条任务
                pm = perm_probe(be.base, token, str(snap["_id"]))
                evidence["permission"] = pm
                print("    权限实测：" + "；".join(
                    f"{c['name']}={c['status']}({ 'OK' if c['ok'] else '期望 ' + str(c['expect'])})"
                    for c in pm["checks"]))
            if args.ui_check and code in {"B", "C"}:
                ui = browser.ui(be.base, token, "#/result/" + str(snap["_id"]))
                evidence.setdefault("ui", {})[code] = ui
                okn = sum(1 for c in ui.get("checks", []) if c.get("ok"))
                print(f"    交互检查（{code}）：{okn}/{len(ui.get('checks', []))} 通过" +
                      ("" if okn == len(ui.get("checks", [])) else
                       "｜失败：" + "、".join(c["name"] for c in ui.get("checks", []) if not c.get("ok"))))

        if "E" in want:
            print("\n=== 场景 E：多模型同一任务（deepseek + kimi，独立展示）===")
            snap = submit(be.base, token, question=CAPM_Q, model=[args.model, "kimi"],
                          filename="capm_monthly.csv", csv_bytes=capm_csv())
            s = summarize(snap)
            print_facts(s)
            evidence["scenarios"]["E"] = s
            browser.shot(be.base, token, "#/result/" + str(snap["_id"]),
                         shot_dir / "E-multimodel.png", full=True)
            # 切到第二个模型的标签页，证明两个模型的代码/日志/校验是各自独立展示的
            if len(s["models"]) > 1:
                browser.shot(be.base, token, "#/result/" + str(snap["_id"]),
                             shot_dir / "E-multimodel-2nd.png", full=True,
                             click='[data-act="rModel"][data-id="1"]')

        if "F" in want:
            print("\n=== 场景 F：任务执行中的页面（不许提前显示成功） ===")
            exp_id = create_task(be.base, token, question=CAPM_Q, model=args.model,
                                 filename="capm_monthly.csv", csv_bytes=capm_csv())
            shot1 = browser.shot(be.base, token, "#/result/" + exp_id,
                                 shot_dir / "F-running.png", full=True, wait=1200)
            print(f"    执行中页面：hero=「{shot1.get('heroText','')}」")
            snap = wait_done(be.base, token, exp_id)
            s = summarize(snap)
            print_facts(s)
            evidence["scenarios"]["F"] = s
            evidence["running_page"] = {
                "experiment_id": exp_id,
                "hero_text_while_running": shot1.get("heroText", ""),
                "live_text_while_running": shot1.get("live", ""),
                "screenshot": "F-running.png",
                "final_status": s["status"],
                "final_outcome": (s.get("outcome") or {}).get("code"),
            }

        if "D" in want:
            print("\n=== 场景 D：执行环境错误（EXECUTOR_MODE=docker，本机没有 docker）===")
            be2 = Backend(mode="docker", timeout=60).start()
            try:
                with httpx.Client(timeout=60) as client:
                    token2 = client.post(be2.base + "/api/auth/session", json={}).json().get("token", "")
                snap = submit(be2.base, token2, question=CAPM_Q, model=args.model,
                              filename="capm_monthly.csv", csv_bytes=capm_csv(), timeout=420)
                s = summarize(snap)
                print_facts(s)
                evidence["scenarios"]["D"] = s
                browser.shot(be2.base, token2, "#/result/" + str(snap["_id"]),
                             shot_dir / "D-infra_error.png", full=True)
            finally:
                be2.stop()
    finally:
        browser.stop()
        be.stop()

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save).write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n真实场景事实已保存：" + args.save)
    print("截图目录：" + str(shot_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
