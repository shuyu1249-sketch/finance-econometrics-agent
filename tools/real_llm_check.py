r"""真实在线大模型调用验收（会真实消耗 token，需要先在 .env 里填 Key）。

它走的是**完整真实链路**：
    前端同款 HTTP 接口 → 后台任务 → 数据画像 → 提示词 → 真实 HTTPS 调用厂商接口
    → 抽取代码 → 落库 → 任务快照
没有任何假适配器、没有任何预置代码。

运行（先确保 .env 里对应模型的 *_API_KEY 已填好）：
    .\.venv\Scripts\python.exe tools\real_llm_check.py --model kimi
    .\.venv\Scripts\python.exe tools\real_llm_check.py --model doubao     # 需要 DOUBAO_MODEL=ep-xxxx
    .\.venv\Scripts\python.exe tools\real_llm_check.py --model deepseek --keep-open

退出码：0 = 真实拿到可执行代码；1 = 调用失败（会打印原因）；2 = 没有配置密钥。
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PY = sys.executable
DEFAULT_QUESTION = (
    "请用上传的月度数据估计 CAPM 模型：以 stock_ret 为因变量、mkt_ret - rf 为市场超额收益，"
    "估计 alpha 与 beta，做 beta 的 t 检验（原假设 beta=1），报告 R²、样本量与残差标准差，"
    "并说明估计结果的含义。"
)


def mask(key: str) -> str:
    if not key:
        return "(未配置)"
    return f"{key[:4]}****{key[-4:]}" if len(key) > 10 else "****"


def make_csv(rows: int = 60) -> bytes:
    rnd = random.Random(20261219)
    out = ["date,stock_ret,mkt_ret,rf"]
    for i in range(rows):
        year, month = 2019 + i // 12, i % 12 + 1
        mkt = rnd.gauss(0.006, 0.04)
        rf = 0.0018
        stock = 0.0008 + 1.18 * (mkt - rf) + rnd.gauss(0, 0.012)
        out.append(f"{year}-{month:02d}-01,{stock:.6f},{mkt:.6f},{rf:.6f}")
    return ("\n".join(out) + "\n").encode("utf-8")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Backend:
    def __init__(self, base: str | None) -> None:
        self.base = base
        self.proc: subprocess.Popen | None = None
        self.port = 0

    def __enter__(self) -> "Backend":
        if self.base:
            return self
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        env = dict(os.environ)
        env["LLM_FAKE"] = "false"      # 强制真实调用，杜绝假适配器混进来
        env["WORKER_POLL_SECONDS"] = "0.3"
        # 用真实的 .env 与真实的 data/app.db：跑完可以在前端直接看到这个任务
        self.proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"],
            cwd=str(ROOT), env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 40
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"后端启动失败（exit={self.proc.returncode}）")
            try:
                if httpx.get(f"{self.base}/api/health", timeout=2).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.4)
        raise RuntimeError("后端启动超时")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="kimi", help="doubao / kimi / deepseek / qwen")
    parser.add_argument("--base", default="", help="复用已启动的后端地址，例如 http://127.0.0.1:8011")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--timeout", type=int, default=240, help="等待任务终态的秒数")
    args = parser.parse_args()

    from app.config import settings
    from app.services.llm import registry

    print("=" * 78)
    print("真实模型调用验收（会真实消耗 token）")
    print("=" * 78)
    for mid in ("doubao", "kimi", "deepseek", "qwen"):
        key = settings.model_api_key(mid)
        print(f"  {mid:<9} key={mask(key):<16} api_model={registry.api_model_for(mid) or '(未配置)'}")

    if not settings.model_api_key(args.model):
        print(f"\n[退出] 没有配置 {registry.env_key_name(args.model)}，无法进行真实调用。")
        print(f"       请在 backend/.env 里填写：{registry.env_key_name(args.model)}=你的密钥")
        if args.model == "doubao":
            print("       豆包还需要：DOUBAO_MODEL=ep-xxxxxxxx（Ark 控制台里的推理接入点 ID）")
        return 2
    if not registry.api_model_for(args.model):
        print(f"\n[退出] 没有配置 {registry.env_model_name(args.model)}，不知道该调用哪个模型。")
        return 2

    with Backend(args.base or None) as backend:
        base = backend.base
        with httpx.Client(timeout=60) as client:
            token = client.post(f"{base}/api/auth/session", json={}).json().get("token", "")
            headers = {"Authorization": f"Bearer {token}"}

            up = client.post(
                f"{base}/api/files",
                headers=headers,
                files={"file": ("capm_monthly.csv", make_csv(), "text/csv")},
                data={"kind": "data"},
            )
            up.raise_for_status()
            file_row = up.json()
            print(f"\n[1/4] 已上传数据：{file_row.get('name')}（{file_row.get('rows')} 行 × {file_row.get('cols')} 列）")

            created = client.post(
                f"{base}/api/experiment",
                headers=headers,
                json={
                    "question": {"text": args.question},
                    "data_files": [{"file_id": file_row["file_id"]}],
                    "models": [args.model],
                    "options": {"max_retries": 3},
                },
            )
            created.raise_for_status()
            exp_id = created.json().get("experiment_id")
            print(f"[2/4] 已提交任务：{exp_id}（模型 {args.model}），等待真实调用…")

            deadline = time.time() + args.timeout
            snap: dict = {}
            last_msg = ""
            while time.time() < deadline:
                snap = client.get(f"{base}/api/experiment/{exp_id}", headers=headers).json()
                status = snap.get("status")
                run = (snap.get("models") or [{}])[0]
                step = next((s for s in (run.get("steps") or []) if s.get("key") == "generate_code"), {})
                if step.get("message") and step["message"] != last_msg:
                    last_msg = step["message"]
                    print(f"      … {step.get('status')}: {last_msg[:110]}")
                if status in {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}:
                    break
                time.sleep(1.0)
            else:
                print(f"[失败] {args.timeout} 秒内任务未结束")
                return 1

            run = (snap.get("models") or [{}])[0]
            steps = {s.get("key"): s for s in (run.get("steps") or [])}
            attempts = run.get("attempts") or []
            code = (attempts[0].get("code") if attempts else "") or ""

            print(f"[3/4] 任务结束：status={snap.get('status')}")
            print(f"      generate_code = {steps.get('generate_code', {}).get('status')}"
                  f" | {steps.get('generate_code', {}).get('message', '')[:120]}")
            print(f"      execute_code  = {steps.get('execute_code', {}).get('status')}（A9 执行器真实运行）")

            if not code:
                print(f"\n[失败] 没有拿到代码。原因：{run.get('error')}")
                print(f"       调用记录：{_calls_summary(exp_id)}")
                return 1

            try:
                ast.parse(code)
                syntax_ok = True
            except SyntaxError as exc:
                syntax_ok = False
                print(f"      [警告] 代码语法检查未通过：{exc}")

            out_file = ROOT / "data" / f"real_llm_sample_{args.model}_{exp_id}.py"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(code, encoding="utf-8")

            print(f"[4/4] 已拿到真实代码：{len(code.splitlines())} 行，语法检查 {'通过' if syntax_ok else '未通过'}")
            print(f"      保存到：{out_file}")
            print(f"      调用记录：{_calls_summary(exp_id)}")
            print("\n" + "-" * 78)
            print("生成代码（前 60 行）：")
            print("-" * 78)
            for line in code.splitlines()[:60]:
                print("  " + line)
            if len(code.splitlines()) > 60:
                print(f"  …（共 {len(code.splitlines())} 行，完整内容见上面的文件）")
            print("-" * 78)

            key = settings.model_api_key(args.model)
            leaked = key and (key in json.dumps(snap, ensure_ascii=False))
            print(f"安全检查：任务快照中{'发现' if leaked else '未发现'} API Key")
            if args.base:
                print(f"\n可在前端直接查看任务：{exp_id}")
            return 0 if syntax_ok else 1


def _calls_summary(exp_id: str) -> str:
    """从真实库里读这次调用的留痕（不在库里就说明没写成功）。"""
    db = Path(settings_db_path())
    if not db.exists():
        return "未找到数据库"
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute(
            "SELECT status, api_model, latency_ms, http_status, finish_reason, usage_json "
            "FROM model_calls WHERE experiment_id=? ORDER BY id DESC LIMIT 1",
            (exp_id,),
        ).fetchone()
    finally:
        con.close()
    if not row:
        return "model_calls 中没有记录"
    usage = row["usage_json"]
    return (
        f"status={row['status']} api_model={row['api_model']} http={row['http_status']} "
        f"latency={row['latency_ms']}ms finish={row['finish_reason']} usage={usage}"
    )


def settings_db_path() -> str:
    from app.config import settings

    url = settings.sqlalchemy_url
    return url.replace("sqlite:///", "")


if __name__ == "__main__":
    raise SystemExit(main())
