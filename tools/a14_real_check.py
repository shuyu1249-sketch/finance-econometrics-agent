r"""A14 运行记录：**真实模型 + 真实执行 + 真实 SQLite** 的联调、截图与重启验证脚本。

它做的事情（全部是真实运行，没有任何桩数据）：
1. 用临时数据库 + 临时 uploads 启动真实后端（uvicorn，local 执行器，.env 里的真实 API Key）；
2. 真跑三类任务：正常完成、自动纠错、多模型；
3. 对每条实验直接读 `GET /api/experiment/{id}/record`，逐项检查 A14 应保存的内容
   （题目、数据文件哈希、环境快照、提示词版本、初始代码、每次执行 stdout/stderr/exit_code、
   A10 决策、A11 修复链、A12 校验报告、最终输出），缺什么就如实报缺；
4. 真停后端再真启动，复核同一条实验的记录是否还能完整读回；
5. 用真实浏览器（Edge headless + CDP）给记录列表页与详情页截图；
6. 导出结构化记录 JSON，检查里面没有密钥。

用法（在 houduan 目录）：
    .\.venv\Scripts\python.exe tools\a14_real_check.py
    .\.venv\Scripts\python.exe tools\a14_real_check.py --scenario A C --model deepseek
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
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CAPM_Q = ("使用CAPM模型分析基金超额收益与市场超额收益之间的关系，"
          "计算alpha、beta、t统计量、p值和R2，并说明回归结果。")
NET_Q = ("数据文件是一份基金与市场的月度收益数据，请做 CAPM 回归："
         "计算基金超额收益与市场超额收益，估算 alpha、beta、t统计量、p值和R2，"
         "并在最后输出 RESULT_JSON，说明回归结果。")
MULTI_Q = ("用这份月度收益数据做 CAPM 回归，报告 alpha、beta、t统计量与 R2，"
           "最后输出 RESULT_JSON。")


def capm_csv(n: int = 120, sep: str = ",") -> bytes:
    import numpy as np

    rng = np.random.default_rng(20261221)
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
    """同一个 tmp 目录可以被 stop 后重新 start，用来验证重启持久性。"""

    def __init__(self, store: Path | None = None, timeout: int = 180) -> None:
        self.tmp = store or Path(tempfile.mkdtemp(prefix="fma_a14_real_"))
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.db_path = self.tmp / "app.db"
        self.exec_timeout = timeout
        self.proc: subprocess.Popen | None = None
        self._fh = None

    def start(self) -> "Backend":
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        env = dict(os.environ)
        env.pop("LLM_FAKE", None)
        env.update({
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
        })
        self._fh = open(self.tmp / "backend.log", "a", encoding="utf-8")
        self.proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"],
            cwd=str(ROOT), env=env, stdout=self._fh, stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("后端退出，日志：" + str(self.tmp / "backend.log"))
            try:
                if httpx.get(self.base + "/api/health", timeout=2).status_code == 200:
                    print(f"    后端已启动 {self.base}（库：{self.db_path}）")
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise RuntimeError("后端启动超时")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        try:
            if self._fh:
                self._fh.close()
                self._fh = None
        except Exception:  # noqa: BLE001
            pass


class Browser:
    def __init__(self, port: int = 9345) -> None:
        self.port = port
        self.profile = Path(tempfile.mkdtemp(prefix="fma_a14_browser_"))
        self.proc: subprocess.Popen | None = None

    def start(self) -> "Browser":
        if not EDGE.exists():
            print("    [注意] 未找到 Edge，跳过截图")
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

    def shot(self, base: str, token: str, hash_: str, out: Path, wait: int = 5000,
             click: str = "", width: int | None = None, height: int | None = None,
             sel: str = "", slices: int = 1) -> dict:
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["node", str(ROOT / "tools" / "a13_shot.js"), "--base", base, "--token", token,
               "--hash", hash_, "--out", str(out), "--cdp", str(self.port), "--wait", str(wait)]
        if click:
            cmd += ["--click", click]
        if width:
            cmd += ["--width", str(width)]
        if height:
            cmd += ["--height", str(height)]
        if sel:
            cmd += ["--sel", sel]
        if slices > 1:
            cmd += ["--slices", str(slices)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if r.returncode != 0:
            print("    截图失败：" + (r.stderr or "").strip()[:300])
            return {}
        print("    截图：" + str(out))
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            return {}

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def submit(base: str, token: str, *, question: str, models: list[str], csv_bytes: bytes,
           filename: str = "capm_monthly.csv") -> str:
    headers = {"Authorization": f"Bearer {token}"}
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
        exp_id = str(created.json().get("experiment_id"))
        print("    任务已提交：" + exp_id)
        return exp_id


def wait_done(base: str, token: str, exp_id: str, timeout: int = 1500) -> dict:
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


def record_of(base: str, token: str, exp_id: str) -> dict:
    with httpx.Client(timeout=120) as client:
        r = client.get(base + f"/api/experiment/{exp_id}/record",
                       headers={"Authorization": f"Bearer {token}"})
        r.raise_for_status()
        return r.json()


def audit(rec: dict, *, need_repair: bool, models: int) -> tuple[list[dict], bool]:
    """逐项核对 A14 应保存的内容；返回 (检查明细, 是否全部通过)。"""
    checks: list[dict] = []

    def ck(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:300]})

    meta = rec.get("experiment") or {}
    ck("实验基本信息（编号/用户/标题/起止时间/耗时）",
       meta.get("experiment_id") and meta.get("user_id") and meta.get("title")
       and meta.get("started_at") and meta.get("completed_at") and (meta.get("duration_ms") or 0) > 0,
       f'{meta.get("status")}/{meta.get("outcome", {}).get("code")}')
    ck("用户原始题目", bool(meta.get("question_text")), (meta.get("question_text") or "")[:40])
    ck("记录状态", meta.get("record_state") in {"final", "interrupted"}, meta.get("record_state"))

    files = rec.get("files") or []
    ck("数据文件及 SHA-256", bool(files) and all(len(f.get("file_hash") or "") == 64 for f in files),
       f"{len(files)} 个；{(files[0]['file_hash'][:12] if files else '')}")
    ck("文件是相对存储引用（不暴露绝对路径）",
       all(":" not in (f.get("storage_ref") or "") for f in files),
       (files[0].get("storage_ref") if files else ""))

    env = rec.get("env") or {}
    ck("运行环境快照（Python/依赖/执行器）",
       bool(env.get("python_version")) and bool((env.get("packages") or {}).get("pandas"))
       and bool(env.get("executor_mode")),
       f'{env.get("python_version")}/{env.get("executor_mode")}')

    prompts = rec.get("prompts") or []
    types = {p.get("prompt_type") for p in prompts}
    ck("提示词版本 + 哈希（A8/A10/A11 中实际用到的）",
       {"generate_code", "decide"} <= types and all(len(p.get("prompt_hash") or "") == 64 for p in prompts),
       str(sorted(types)))
    ck("提示词完整文本快照可追溯",
       bool(rec.get("prompt_templates")) and all(len(t.get("sha256") or "") == 64 for t in rec["prompt_templates"]),
       str([(t["prompt_type"], t["version"]) for t in rec.get("prompt_templates") or []]))

    rules = rec.get("rules") or []
    ck("规则版本（含内容哈希）", bool(rules) and all(r.get("version") for r in rules),
       str([(r["rule_key"], r["version"]) for r in rules]))

    attempts = rec.get("attempts") or []
    ck("每次执行都有代码 + stdout/stderr/exit_code",
       bool(attempts) and all("code" in a and "stdout" in a and "stderr" in a and "exit_code" in a
                              for a in attempts), f"{len(attempts)} 次")
    ck("初始代码保留（不被最终修复版覆盖）",
       bool(attempts) and attempts[0].get("generated_by") in {None, "", "model"} and bool(attempts[0].get("code")),
       f'attempt#1 generated_by={attempts[0].get("generated_by") if attempts else "?"}')
    ck("执行状态如实（success/failed/timeout）",
       all(a.get("status") in {"success", "failed", "timeout", "generated", "skipped"} for a in attempts),
       str([a.get("status") for a in attempts]))
    ck("执行耗时记录", all((a.get("exec_duration_ms") or 0) > 0 for a in attempts if a.get("status") != "generated"),
       str([a.get("exec_duration_ms") for a in attempts]))

    decisions = rec.get("decisions") or []
    ck("A10 决策记录（绑定执行序号）",
       bool(decisions) and all(d.get("attempt_no") for d in decisions),
       str([(d.get("attempt_no"), d.get("decision")) for d in decisions]))

    repairs = rec.get("repairs") or []
    if need_repair:
        ck("A11 修复链（本次真的发生了纠错）", len(repairs) >= 1, f"{len(repairs)} 次修复")
        ck("修复记录含前后代码与错误信息",
           all(r.get("before_code_sha256") and r.get("after_code") for r in repairs),
           str([(r.get("repair_no"), r.get("base_attempt_no"), r.get("result_attempt_no")) for r in repairs]))
    else:
        ck("A11 状态可查（本次未触发纠错则为空）", repairs == [], f"{len(repairs)} 次修复")

    vals = rec.get("validations") or []
    ck("A12 校验报告（结构化 checks + 四个计数）",
       bool(vals) and all(isinstance(v.get("checks"), list) and v.get("checks") for v in vals)
       and all((v.get("passed_count") or 0) + (v.get("failed_count") or 0) + (v.get("partial_count") or 0)
               + (v.get("unverifiable_count") or 0) == len(v.get("checks") or []) for v in vals),
       str([(v.get("model_id"), v.get("validation_status"), len(v.get("checks") or [])) for v in vals]))
    ck("校验报告对应最终代码哈希", all(v.get("code_sha256") for v in vals),
       str([ (v.get("code_sha256") or "")[:10] for v in vals]))

    outs = [o for o in (rec.get("outputs") or []) if o.get("model_id")]
    ck("最终输出（结论 + 指标 + 最终代码 + 日志）",
       bool(outs) and all(o.get("answer") is not None and o.get("final_code") for o in outs),
       str([(o.get("model_id"), len(o.get("answer") or ""), [m.get("key") for m in (o.get("metrics") or [])])
            for o in outs]))
    ck("多模型各自独立记录", len(outs) == models and len({o.get("model_id") for o in outs}) == models,
       f"{len(outs)}/{models}")
    ok_all = all(c["ok"] for c in checks)
    return checks, ok_all


def summarize(rec: dict) -> dict:
    meta = rec.get("experiment") or {}
    return {
        "experiment_id": meta.get("experiment_id"),
        "title": meta.get("title"),
        "status": meta.get("status"),
        "outcome": (meta.get("outcome") or {}).get("code"),
        "record_state": meta.get("record_state"),
        "duration_ms": meta.get("duration_ms"),
        "question": meta.get("question_text"),
        "files": [{k: f.get(k) for k in ("original_filename", "file_size", "file_hash", "storage_ref", "verify_status")}
                  for f in rec.get("files") or []],
        "env": {"python_version": (rec.get("env") or {}).get("python_version"),
                "executor_mode": (rec.get("env") or {}).get("executor_mode"),
                "packages": (rec.get("env") or {}).get("packages")},
        "prompts": [{k: p.get(k) for k in ("prompt_type", "prompt_version", "prompt_hash", "prompt_chars")}
                    for p in rec.get("prompts") or []],
        "rules": [{k: r.get(k) for k in ("rule_key", "version", "sha256")} for r in rec.get("rules") or []],
        "attempts": [{"attempt_no": a.get("attempt_no"), "model_id": a.get("model_id"),
                      "status": a.get("status"), "exit_code": a.get("exit_code"),
                      "code_sha256": (a.get("code_sha256") or "")[:16],
                      "stdout_bytes": a.get("stdout_bytes"), "stderr_bytes": a.get("stderr_bytes"),
                      "exec_duration_ms": a.get("exec_duration_ms"), "generated_by": a.get("generated_by")}
                     for a in rec.get("attempts") or []],
        "decisions": [{"model_id": d.get("model_id"), "attempt_no": d.get("attempt_no"),
                       "decision": d.get("decision"), "reason": (d.get("reason") or "")[:80]}
                      for d in rec.get("decisions") or []],
        "repairs": [{"model_id": r.get("model_id"), "repair_no": r.get("repair_no"),
                     "base_attempt_no": r.get("base_attempt_no"), "result_attempt_no": r.get("result_attempt_no"),
                     "error_message": (r.get("error_message") or "")[:120],
                     "explanation": (r.get("explanation") or "")[:120],
                     "changed_points": r.get("changed_points")}
                    for r in rec.get("repairs") or []],
        "validations": [{"model_id": v.get("model_id"), "version_no": v.get("version_no"),
                         "validation_status": v.get("validation_status"),
                         "passed": v.get("passed_count"), "failed": v.get("failed_count"),
                         "partial": v.get("partial_count"), "unverifiable": v.get("unverifiable_count"),
                         "checks": len(v.get("checks") or [])}
                        for v in rec.get("validations") or []],
        "outputs": [{"model_id": o.get("model_id"), "answer": (o.get("answer") or "")[:200],
                     "metrics": o.get("metrics"), "final_attempt_no": o.get("final_attempt_no")}
                    for o in rec.get("outputs") or []],
    }


def maybe_secret(text: str) -> list[str]:
    import re

    hits = []
    for m in re.finditer(r"sk-[A-Za-z0-9]{8,}", text):
        hits.append(m.group(0)[:8] + "…")
    for m in re.finditer(r"(?i)(authorization|api[_-]?key)\s*[:=]\s*[\"']?[^\s\"',]+", text):
        hits.append(m.group(0)[:40])
    return hits[:5]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek")
    ap.add_argument("--model2", default="kimi")
    ap.add_argument("--scenario", nargs="*", default=["A", "C", "E"])
    ap.add_argument("--shot-dir", default=str(ROOT / "docs" / "evidence" / "a14_screens"))
    ap.add_argument("--save", default=str(ROOT / "docs" / "evidence" / "a14_real_scenarios.json"))
    ap.add_argument("--keep", action="store_true", help="保留临时库目录（默认保留，便于人工复查）")
    args = ap.parse_args()

    shot_dir = Path(args.shot_dir)
    shot_dir.mkdir(parents=True, exist_ok=True)
    evidence: dict = {"model": args.model, "model2": args.model2, "scenarios": {}, "real_run": True}
    want = {s.upper() for s in args.scenario}

    be = Backend().start()
    browser = Browser().start()
    ids: dict[str, str] = {}
    try:
        with httpx.Client(timeout=60) as client:
            token = client.post(be.base + "/api/auth/session", json={}).json().get("token", "")
        print("    访客会话已建立：" + token[:10] + "…")

        plan = [("A", "正常完成（CAPM，题目要 alpha/beta/t/p/R²）", CAPM_Q, capm_csv(), [args.model], False),
                ("C", "自动纠错（分号分隔 CSV，模型首次按逗号读会真报错）", NET_Q, capm_csv(sep=";"), [args.model], True),
                ("E", "多模型同一任务（两个模型各自独立记录）", MULTI_Q, capm_csv(), [args.model, args.model2], False)]
        for code, title, question, data, models, need_repair in plan:
            if code not in want:
                continue
            print(f"\n=== 场景 {code}：{title} ===")
            exp_id = submit(be.base, token, question=question, models=models, csv_bytes=data)
            snap = wait_done(be.base, token, exp_id)
            rec = record_of(be.base, token, exp_id)
            checks, ok_all = audit(rec, need_repair=need_repair, models=len(models))
            print(f"    终态 status={snap.get('status')} outcome={(snap.get('outcome') or {}).get('code')}")
            for c in checks:
                if not c["ok"]:
                    print(f"    [缺] {c['name']} -> {c['detail']}")
            print(f"    记录核对：{sum(1 for c in checks if c['ok'])}/{len(checks)} 项符合")
            evidence["scenarios"][code] = {"summary": summarize(rec), "checks": checks, "all_ok": ok_all,
                                           "screenshot": f"{code}-record.png"}
            ids[code] = exp_id
            # 页面顶部（A13 结果概览）与 A14 追溯面板分开截：整页太长会超图片尺寸上限
            browser.shot(be.base, token, "#/result/" + exp_id, shot_dir / f"{code}-result-top.png",
                         wait=5000, width=1440, height=1200)
            info = browser.shot(be.base, token, "#/result/" + exp_id, shot_dir / f"{code}-record.png",
                                wait=5000, sel="#sec-a14", slices=2)
            evidence["scenarios"][code]["screenshot_slices"] = info.get("outs") or []
            if code == "C":
                fix_key = "a14fix-" + args.model + "-1"
                browser.shot(be.base, token, "#/result/" + exp_id, shot_dir / "C-repairs-detail.png",
                             wait=4000, sel=f'details[data-k="{fix_key}"]',
                             click=f'details[data-k="{fix_key}"] summary')

        if ids:
            print("\n=== 记录列表页（真实数据库） ===")
            info = browser.shot(be.base, token, "#/history", shot_dir / "history-list.png", wait=6000)
            evidence["history_page"] = {"screenshot": "history-list.png",
                                        "rows_text": (info.get("heroText") or "")[:300]}

            print("\n=== 单次实验详情的导出 JSON（真实接口） ===")
            first = next(iter(ids.values()))
            with httpx.Client(timeout=120) as client:
                exp = client.get(be.base + f"/api/experiment/{first}/export",
                                 headers={"Authorization": f"Bearer {token}"})
                exp.raise_for_status()
                body = exp.text
                raw = exp.content
            (shot_dir / "export-sample.json").write_bytes(raw)
            hits = maybe_secret(body)
            evidence["export"] = {"experiment_id": first, "bytes": len(raw),
                                  "schema": (json.loads(body).get("export") or {}).get("schema"),
                                  "secret_hits": hits,
                                  "secrets_included": (json.loads(body).get("security") or {}).get("secrets_included"),
                                  "file": "export-sample.json"}
            print(f"    导出 {len(raw)} 字节，schema={(json.loads(body).get('export') or {}).get('schema')}，"
                  f"疑似密钥 {len(hits)} 处")

            print("\n=== 后端重启后重新读取同一条实验 ===")
            before = {c: summarize(record_of(be.base, token, i)) for c, i in ids.items()}
            be.stop()
            print("    后端已停止")
            be.start()
            after = {c: summarize(record_of(be.base, token, i)) for c, i in ids.items()}
            same = {c: before[c] == after[c] for c in before}
            print("    重启前后记录一致：" + json.dumps(same, ensure_ascii=False))
            with httpx.Client(timeout=60) as client:
                total = client.get(be.base + "/api/experiments?size=20",
                                   headers={"Authorization": f"Bearer {token}"}).json().get("total")
                vfy = client.post(be.base + f"/api/experiment/{first}/record/verify-files",
                                  headers={"Authorization": f"Bearer {token}"},
                                  json={}).json()
            print(f"    重启后列表 total={total}；文件重算哈希 checked={vfy.get('checked')} "
                  f"mismatch={vfy.get('mismatch')} missing={vfy.get('missing')}")
            evidence["restart"] = {"consistent": same, "list_total": total,
                                   "verify": {k: vfy.get(k) for k in ("checked", "mismatch", "missing")},
                                   "screenshot": "history-after-restart.png"}
            browser.shot(be.base, token, "#/history", shot_dir / "history-after-restart.png", wait=6000)

        evidence["shot_dir"] = str(shot_dir)
    finally:
        browser.stop()
        be.stop()
        if not args.keep:
            print(f"    临时目录保留在：{be.tmp}")

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save).write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    total_ck = sum(len(s.get("checks") or []) for s in evidence["scenarios"].values())
    ok_ck = sum(1 for s in evidence["scenarios"].values() for c in (s.get("checks") or []) if c["ok"])
    print(f"\n真实运行核对：{ok_ck}/{total_ck} 项符合；证据已保存：{args.save}")
    print("截图目录：" + str(shot_dir))
    return 0 if ok_ck == total_ck else 1


if __name__ == "__main__":
    raise SystemExit(main())
