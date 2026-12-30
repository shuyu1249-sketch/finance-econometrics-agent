r"""A10 真实联调：真实模型生成代码 → A9 真实执行 → **真实把执行日志发回模型判断完成度**。

做什么（全部走真实链路，不使用假适配器、不使用桩服务）：
  1. 用户会话登录 → 上传 tests\fixtures\capm_monthly.csv（真实 72 行数据）
  2. 用真实在线模型（默认 deepseek）提交一个 CAPM 分析任务
  3. A9 执行器真实跑代码 → A10 把真实 stdout / stderr / exit_code / 耗时发回**同一个模型**
  4. 打印模型返回的决策 JSON（decision / reason / evidence / missing_requirements / confidence）
  5. 从 SQLite 里取出这次决策调用的**真实提示词片段与原文**，证明执行日志确实被发了出去
  6. 落盘到 data\real_decision_<模型>_<任务号>.json

前提：
  - 后端已在运行（默认 http://127.0.0.1:8000），且已加载 A10 代码（改完代码要重启）
  - .env 里对应模型已配置真实 Key，LLM_FAKE=false，DECISION_ENABLED=true
  - 执行器可用（GET /api/health 的 executor = true）

运行：
    .\.venv\Scripts\python.exe tools\real_decision_check.py --model deepseek
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "capm_monthly.csv"
DATA = ROOT / "data"
DB = DATA / "app.db"

QUESTION = (
    "请读取上传的数据文件，计算各变量的描述性统计量（均值、标准差、最小值、中位数、最大值），"
    "并估计 CAPM 模型 excess_ret = alpha + beta * mkt_excess + e，"
    "输出 beta 的点估计、标准误、t 值和 R²。"
)

TERMINAL = {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}


def decision_rows(exp_id: str) -> list[dict]:
    """从真实数据库里取这次任务的决策调用记录（purpose=decide）。"""
    if not DB.exists():
        return []
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT * FROM model_calls WHERE experiment_id=? AND purpose='decide' ORDER BY id",
            (exp_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek", help="doubao / kimi / deepseek / qwen")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--timeout", type=int, default=420, help="等任务终态的最长秒数")
    ap.add_argument("--question", default="", help="自定义题目（留空用默认 CAPM 题目）")
    args = ap.parse_args()
    question = (args.question or "").strip() or QUESTION

    if not FIXTURE.exists():
        print(f"缺少测试数据 {FIXTURE}，先运行 tools/make_test_data.py")
        return 2

    with httpx.Client(timeout=60) as c:
        health = c.get(f"{args.base}/api/health").json()
        info = health.get("executor_info") or {}
        print(f"后端 {args.base}：status={health.get('status')} executor={health.get('executor')} "
              f"mode={info.get('mode')}")
        if not health.get("executor"):
            print("执行器不可用，先修好再跑")
            return 1

        token = c.post(f"{args.base}/api/auth/session", json={}).json().get("token", "")
        headers = {"Authorization": f"Bearer {token}"}
        with FIXTURE.open("rb") as fh:
            up = c.post(
                f"{args.base}/api/files",
                headers=headers,
                files={"file": (FIXTURE.name, fh, "text/csv")},
                data={"kind": "data"},
            )
        up.raise_for_status()
        file_info = up.json()
        print(f"已上传 {file_info['name']}：{file_info.get('rows')} 行 × {file_info.get('cols')} 列")

        created = c.post(
            f"{args.base}/api/experiment",
            headers=headers,
            json={
                "question": {"text": question},
                "data_files": [{"file_id": file_info["file_id"]}],
                "models": [args.model],
                "options": {"max_retries": 3},
            },
        )
        created.raise_for_status()
        exp_id = created.json().get("experiment_id") or created.json().get("id")
        print(f"任务已提交：{exp_id}，等待终态（生成代码 → 执行 → 决策）...")

        deadline = time.time() + args.timeout
        snap: dict = {}
        while time.time() < deadline:
            snap = c.get(f"{args.base}/api/experiment/{exp_id}", headers=headers).json()
            if snap.get("status") in TERMINAL:
                break
            time.sleep(1.0)
        else:
            print("超时未进入终态")
            return 1

    print(f"\n任务终态：{snap.get('status')}")
    print(f"任务说明：{(snap.get('error') or '')[:300]}")
    runs = snap.get("models") or []
    if not runs:
        print("没有模型记录")
        return 1
    run = runs[0]
    steps = {s.get("key"): s for s in (run.get("steps") or [])}
    print(f"\n模型：{run.get('model_name')}（{run.get('model_id')}） 状态={run.get('status')}")
    for key in ("generate_code", "execute_code", "inspect", "fix_code", "validate", "finalize"):
        st = steps.get(key, {})
        print(f"  {key:14s} {str(st.get('status')):8s} {(st.get('message') or '')[:120]}")

    attempts = run.get("attempts") or []
    att = attempts[0] if attempts else {}
    code = att.get("code") or ""
    stdout = att.get("stdout") or ""
    dec = att.get("decision") or {}

    print(f"\n代码：{len(code.splitlines())} 行；exit_code={att.get('exit_code')}；"
          f"执行耗时={att.get('exec_duration_ms')} ms；模式={att.get('exec_mode')}")
    print("\n—— 执行器真实 stdout（节选）——")
    print((stdout or "（空）")[:2000])

    print("\n—— A10 决策结果（模型真返回的 JSON）——")
    print(json.dumps(
        {
            k: dec.get(k)
            for k in ("decision", "reason", "evidence", "missing_requirements", "confidence",
                      "ok", "call_status", "parse_status", "error_code", "api_model", "latency_ms")
        },
        ensure_ascii=False,
        indent=2,
    ))

    rows = decision_rows(exp_id)
    print(f"\n—— 数据库里的决策调用记录：{len(rows)} 条 ——")
    prompt_snippet = ""
    raw_text = ""
    if rows:
        row = rows[-1]
        prompt_text = row.get("prompt_text") or ""
        raw_text = row.get("raw_text") or ""
        print(f"purpose={row.get('purpose')} status={row.get('status')} api_model={row.get('api_model')} "
              f"prompt_version={row.get('prompt_version')} latency={row.get('latency_ms')}ms "
              f"tokens={(json.loads(row.get('usage_json') or '{}')).get('total_tokens')}")
        # 截取“执行状态 / stdout / stderr”三段，证明日志真的进了提示词
        for mark in ("执行器返回的执行状态", "标准输出 stdout", "错误输出 stderr", "结构化结果 RESULT_JSON"):
            idx = prompt_text.find(mark)
            if idx >= 0:
                prompt_snippet += "…" + prompt_text[idx: idx + 320] + "…\n"
        print("\n—— 决策提示词里的执行日志片段（真实落库内容，节选）——")
        print(prompt_snippet or "（未找到执行日志段落）")

    out = DATA / f"real_decision_{args.model}_{exp_id}.json"
    out.write_text(
        json.dumps(
            {
                "experiment_id": exp_id,
                "model_id": run.get("model_id"),
                "question": question,
                "terminal_status": snap.get("status"),
                "exec": {
                    "status": att.get("status"),
                    "exit_code": att.get("exit_code"),
                    "exec_duration_ms": att.get("exec_duration_ms"),
                    "exec_mode": att.get("exec_mode"),
                    "stdout": stdout,
                    "stderr": att.get("stderr") or "",
                },
                "code": code,
                "decision": dec,
                "decision_call": {
                    "prompt_excerpt": prompt_snippet,
                    "raw_text": raw_text,
                    "record": {k: rows[-1].get(k) for k in
                               ("status", "api_model", "prompt_version", "latency_ms", "error_code")}
                    if rows else {},
                },
                "steps": {k: {"status": v.get("status"), "message": v.get("message")}
                          for k, v in steps.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n已落盘：{out.name}")

    ok = dec.get("ok") is True and dec.get("decision") in {"completed", "needs_revision"}
    print(f"\n结论：{'真实模型返回了合法决策 JSON，并已落库' if ok else '本次没有拿到合法的决策结果（如实记录，不冒充成功）'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

