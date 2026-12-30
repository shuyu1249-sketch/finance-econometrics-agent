r"""A9 真实联调：真实模型生成代码 + 执行器真实运行（不执行假数据、不用假适配器）。

做什么：
  1. 登录（用户会话）→ 上传 tests\fixtures\capm_monthly.csv（真实 72 行数据）
  2. 用真实在线模型（默认 deepseek）提交一个"描述性统计 + CAPM"任务
  3. 等任务进入终态，把每个步骤、模型生成的代码、执行器返回的
     stdout / stderr / exit_code / 耗时 全部打印出来
  4. 把代码与运行输出落盘到 data\real_exec_<模型>_<任务号>.py / .stdout.txt

前提：
  - 后端已在运行（默认 http://127.0.0.1:8000）
  - .env 里对应模型已配置真实 Key，且 LLM_FAKE=false
  - 执行器可用（GET /api/health 的 executor = true）

运行：
    .\.venv\Scripts\python.exe tools\real_exec_check.py --model deepseek
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "capm_monthly.csv"
DATA = ROOT / "data"

QUESTION = (
    "请读取上传的数据文件，计算各变量的描述性统计量（均值、标准差、最小值、中位数、最大值），"
    "并估计 CAPM 模型 excess_ret = alpha + beta * mkt_excess + e，"
    "输出 beta 的点估计、标准误、t 值和 R²。"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek", help="doubao / kimi / deepseek / qwen")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--timeout", type=int, default=300, help="等任务终态的最长秒数")
    args = ap.parse_args()

    if not FIXTURE.exists():
        print(f"缺少测试数据 {FIXTURE}，先运行 tools/make_test_data.py")
        return 2

    with httpx.Client(timeout=60) as c:
        health = c.get(f"{args.base}/api/health").json()
        info = health.get("executor_info") or {}
        print(f"后端 {args.base}：status={health.get('status')} executor={health.get('executor')} "
              f"mode={info.get('mode')} detail={info.get('detail')}")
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
        print(f"已上传 {file_info['name']}：{file_info.get('rows')} 行 × {file_info.get('cols')} 列 "
              f"字段={file_info.get('columns')}")

        created = c.post(
            f"{args.base}/api/experiment",
            headers=headers,
            json={
                "question": {"text": QUESTION},
                "data_files": [{"file_id": file_info["file_id"]}],
                "models": [args.model],
                "options": {"max_retries": 3},
            },
        )
        created.raise_for_status()
        exp_id = created.json().get("experiment_id") or created.json().get("id")
        print(f"任务已提交：{exp_id}，等待终态 ...")

        deadline = time.time() + args.timeout
        snap: dict = {}
        while time.time() < deadline:
            snap = c.get(f"{args.base}/api/experiment/{exp_id}", headers=headers).json()
            if snap.get("status") in {"succeeded", "partial", "failed", "error", "cancelled", "timeout"}:
                break
            time.sleep(1.0)
        else:
            print("超时未进入终态")
            return 1

    print(f"\n任务终态：{snap.get('status')}")
    print(f"说明：{(snap.get('error') or '')[:400]}")
    runs = snap.get("models") or []
    if not runs:
        print("没有模型记录")
        return 1
    run = runs[0]
    steps = {s.get("key"): s for s in (run.get("steps") or [])}
    print(f"\n模型：{run.get('model_name')}（{run.get('model_id')}） 状态={run.get('status')}")
    for key in ("generate_code", "execute_code", "inspect"):
        st = steps.get(key, {})
        print(f"  {key:14s} {st.get('status'):8s} {(st.get('message') or '')[:110]}")

    attempts = run.get("attempts") or []
    att = attempts[0] if attempts else {}
    code = att.get("code") or ""
    stdout = att.get("stdout") or ""
    stderr = att.get("stderr") or ""
    print(f"\n代码：{len(code.splitlines())} 行；exit_code={att.get('exit_code')}；"
          f"执行耗时={att.get('exec_duration_ms')} ms；模式={att.get('exec_mode')}")
    print("\n—— 真实 stdout ——")
    print(stdout[:4000] or "（空）")
    if stderr.strip():
        print("\n—— 真实 stderr ——")
        print(stderr[-2000:])

    DATA.mkdir(parents=True, exist_ok=True)
    py = DATA / f"real_exec_{args.model}_{exp_id}.py"
    py.write_text(code, encoding="utf-8")
    out = DATA / f"real_exec_{args.model}_{exp_id}.stdout.txt"
    out.write_text(stdout + ("\n\n[stderr]\n" + stderr if stderr else ""), encoding="utf-8")
    print(f"\n已落盘：{py.name}（{len(code.splitlines())} 行）、{out.name}")

    ok = att.get("status") == "success" and att.get("exit_code") == 0 and bool(stdout.strip())
    print(f"\n结论：{'代码真实执行成功，输出来自真实运行' if ok else '本次没有拿到成功的真实执行结果'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
