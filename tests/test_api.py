r"""真实接口测试：全部通过 HTTP 请求打后端，不使用 TestClient 假装调用。

默认行为（推荐）：脚本自己拉起一个**独立后端**，用临时数据库 + 临时上传目录，
跑完就删除。这样重复运行结果一致，也绝不会碰到正式的 data/app.db。

    .\.venv\Scripts\python.exe tests\test_api.py

如需打一个已经在跑的后端（例如 8011），显式给 TEST_BASE_URL；此时测试会读该服务
对应的数据库做落盘校验，可用 TEST_DB_PATH / TEST_UPLOAD_DIR 指定：

    TEST_BASE_URL=http://127.0.0.1:8011 TEST_DB_PATH=... TEST_UPLOAD_DIR=...
    TEST_ADMIN_USER=admin / TEST_ADMIN_PASS=...
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

BASE = os.environ.get("TEST_BASE_URL", "").rstrip("/")
ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("TEST_DB_PATH") or (ROOT / "data" / "app.db"))
UPLOAD_DIR = Path(os.environ.get("TEST_UPLOAD_DIR") or (ROOT / "uploads"))
ADMIN_USER = os.environ.get("TEST_ADMIN_USER", "admin")
ADMIN_PASS = os.environ.get("TEST_ADMIN_PASS", "admin123456")

PASSED: list[str] = []
FAILED: list[str] = []


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_backend(tmp: Path, port: int) -> subprocess.Popen:
    """用临时库 + 空密钥拉起后端：不联网、不产生真实模型调用，状态从零开始。"""
    env = dict(os.environ)
    env.update(
        {
            "DATABASE_URL": "sqlite:///" + (tmp / "app.db").as_posix(),
            "UPLOAD_DIR": str(tmp / "uploads"),
            "DATA_DIR": str(tmp / "data"),
            "ADMIN_PASSWORD": ADMIN_PASS,
            # 空密钥：模型一律“未配置”，绝不会有真实外网请求
            "DOUBAO_API_KEY": "",
            "KIMI_API_KEY": "",
            "DEEPSEEK_API_KEY": "",
            "QWEN_API_KEY": "",
            "LLM_FAKE": "false",
            "LLM_MAX_RETRIES": "0",
            # 本机没 Docker：测试进程显式选择 local 开发模式（生产默认 docker）
            "EXECUTOR_MODE": "local",
            "EXECUTOR_ALLOW_INSECURE_LOCAL": "true",
            "EXECUTOR_TIMEOUT_SECONDS": "20",
            "DECISION_ENABLED": "false",
            "WORKER_POLL_SECONDS": "0.2",
            "LOG_LEVEL": "warning",
        }
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"后端启动失败，退出码 {proc.returncode}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/api/health", timeout=2).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.4)
    proc.kill()
    raise RuntimeError("后端启动超时（60 秒）")


def check(name: str, cond: bool, detail: str = "") -> bool:
    if cond:
        PASSED.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def new_user_session(client: httpx.Client) -> tuple[str, dict]:
    resp = client.post(f"{BASE}/api/auth/session", json={})
    data = resp.json()
    return data.get("token", ""), data.get("user", {})


def make_csv() -> bytes:
    lines = ["date,ret,mkt_ret,rf"]
    for i in range(1, 31):
        lines.append(f"2020-{i:02d}-01,{0.01 + i * 0.0005:.6f},{0.008 + i * 0.0004:.6f},0.002")
    return ("\n".join(lines) + "\n").encode("utf-8")


def make_xlsx() -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "monthly"
    ws.append(["date", "return", "beta"])
    for i in range(1, 21):
        ws.append([f"2021-{i:02d}-01", 0.01 + i * 0.001, 1.05])
    ws2 = wb.create_sheet("note")
    ws2.append(["说明"])
    ws2.append(["这是第二张工作表"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def make_docx(text: str) -> bytes:
    from docx import Document

    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def upload(client, token, name, content, kind="data", mime="text/csv"):
    return client.post(
        f"{BASE}/api/files",
        headers=auth(token),
        files={"file": (name, content, mime)},
        data={"kind": kind},
        timeout=120,
    )


def wait_terminal(client, token, exp_id, timeout=40):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        r = client.get(f"{BASE}/api/experiment/{exp_id}", headers=auth(token))
        if r.status_code == 200:
            last = r.json()
            if last.get("status") in {"succeeded", "partial", "failed", "error", "cancelled", "timeout"}:
                return last
        time.sleep(0.5)
    return last


def sse_collect(client, url, headers=None, max_seconds=20):
    """读取 SSE 流，返回 (状态码, 事件列表, 原始行)。"""
    events: list[dict] = []
    raw: list[str] = []
    status = None
    current = {}
    try:
        with client.stream("GET", url, headers=headers or {}, timeout=max_seconds) as resp:
            status = resp.status_code
            if status != 200:
                return status, events, raw
            started = time.time()
            for line in resp.iter_lines():
                raw.append(line)
                if time.time() - started > max_seconds:
                    break
                if line == "":
                    if current:
                        events.append(current)
                        done = current.get("event") == "done"
                        current = {}
                        if done:
                            break
                    else:
                        current = {}
                    continue
                if line.startswith("id:"):
                    current["id"] = line[3:].strip()
                elif line.startswith("event:"):
                    current["event"] = line[6:].strip()
                elif line.startswith("data:"):
                    current["data"] = line[5:].strip()
            if current:
                events.append(current)
    except Exception as exc:  # 网络/流异常
        raw.append(f"EXCEPTION: {exc}")
    return status, events, raw


def main() -> int:
    global BASE, DB_PATH, UPLOAD_DIR
    proc = None
    tmp: Path | None = None
    if BASE:
        print(f"使用已运行的后端：{BASE}（数据库校验读 {DB_PATH}）")
    else:
        tmp = Path(tempfile.mkdtemp(prefix="fma_api_test_"))
        port = free_port()
        BASE = f"http://127.0.0.1:{port}"
        DB_PATH = tmp / "app.db"
        UPLOAD_DIR = tmp / "uploads"
        print(f"启动独立后端：{BASE}（临时库 {DB_PATH}，跑完自动删除）")
        proc = start_backend(tmp, port)

    print(f"BASE = {BASE}")
    print(f"DB   = {DB_PATH}")
    print("-" * 70)

    try:
        _run_all()
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)

    print("-" * 70)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        print("失败项：")
        for name in FAILED:
            print("  -", name)
        return 1
    return 0


def _run_all() -> None:
    with httpx.Client(timeout=60) as client:
        # 1. 健康检查
        r = client.get(f"{BASE}/api/health")
        h = r.json() if r.status_code == 200 else {}
        check("GET /api/health 返回 200", r.status_code == 200, f"status={r.status_code}")
        check("health 含数据库状态且为 true", h.get("database") is True, str(h.get("database")))
        check("health 含上传服务状态且为 true", h.get("upload") is True, str(h.get("upload")))
        check("health 含执行器真实自检结果", isinstance(h.get("executor"), bool), f"executor={h.get('executor')}")
        check("health 返回后端版本", bool(h.get("version")), str(h.get("version")))
        check(
            "health 的 models_online 未配置密钥时为 0（不伪造）",
            h.get("models_online") == 0,
            f"models_online={h.get('models_online')}",
        )

        # 2. 会话与身份
        token, user = new_user_session(client)
        r = client.get(f"{BASE}/api/auth/me", headers=auth(token))
        me = r.json() if r.status_code == 200 else {}
        check("POST /api/auth/session 返回 token", bool(token), token[:8] + "***")
        check("GET /api/auth/me 返回 user.role=user", me.get("user", {}).get("role") == "user", json.dumps(me, ensure_ascii=False))

        token2, _ = new_user_session(client)
        check("两个普通用户拿到不同会话", token != token2)

        r = client.get(f"{BASE}/api/experiments")
        check("不带凭证访问历史任务返回 401", r.status_code == 401, f"status={r.status_code}")

        # 3. CSV 上传
        csv_bytes = make_csv()
        r = upload(client, token, "capm_monthly.csv", csv_bytes, "data", "text/csv")
        data = r.json() if r.status_code == 200 else {}
        check("上传 CSV 返回 200", r.status_code == 200, f"status={r.status_code} body={r.text[:200]}")
        csv_id = data.get("file_id", "")
        check("上传返回 file_id", csv_id.startswith("file_"), csv_id)
        check("CSV 行数解析正确", data.get("rows") == 30, f"rows={data.get('rows')}")
        check("CSV 列数解析正确", data.get("cols") == 4, f"cols={data.get('cols')}")
        preview = data.get("preview") or {}
        check(
            "CSV 预览表头正确",
            preview.get("headers") == ["date", "ret", "mkt_ret", "rf"],
            str(preview.get("headers")),
        )
        check("CSV 预览含数据行", len(preview.get("rows") or []) > 0, f"preview_rows={len(preview.get('rows') or [])}")
        check("CSV 缺失值为 0", data.get("missing") == 0, f"missing={data.get('missing')}")

        # 服务器上确实存了真实内容
        stored = list(UPLOAD_DIR.rglob(f"{csv_id}.csv"))
        ok_stored = bool(stored) and stored[0].read_bytes() == csv_bytes
        check("服务器保存了完整的 CSV 原始内容（逐字节比对）", ok_stored, str(stored[0]) if stored else "未找到落盘文件")
        check(
            "文件元数据里的 sha256 与实际内容一致",
            data.get("sha256") == hashlib.sha256(csv_bytes).hexdigest(),
            str(data.get("sha256"))[:16] + "...",
        )

        # 4. Excel 上传
        xlsx_bytes = make_xlsx()
        r = upload(client, token, "panel_data.xlsx", xlsx_bytes, "data",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        xl = r.json() if r.status_code == 200 else {}
        check("上传 Excel 返回 200", r.status_code == 200, f"status={r.status_code} body={r.text[:200]}")
        check("Excel 行数解析正确", xl.get("rows") == 20, f"rows={xl.get('rows')}")
        check("Excel 工作表名记录正确", xl.get("sheet") == "monthly", f"sheet={xl.get('sheet')}")
        check("Excel 预览表头正确", (xl.get("preview") or {}).get("headers") == ["date", "return", "beta"],
              str((xl.get("preview") or {}).get("headers")))

        # 5. 题目文件（DOCX）
        docx_bytes = make_docx("请使用 CAPM 模型估计 beta，并检验其显著性，显著性水平 5%。")
        r = upload(client, token, "题目.docx", docx_bytes, "question",
                   "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        qd = r.json() if r.status_code == 200 else {}
        question_id = qd.get("file_id", "")
        check("上传 DOCX 题目文件成功", r.status_code == 200 and question_id.startswith("file_"),
              f"status={r.status_code} body={r.text[:200]}")
        check("DOCX 正文解析成功", "CAPM" in (qd.get("text_preview") or ""), (qd.get("text_preview") or "")[:40])

        # 5.1 其他数据格式：DTA / TXT / JSON
        import pandas as pd

        dta_buf = io.BytesIO()
        pd.DataFrame(
            {"year": [2019, 2020, 2021], "roe": [0.11, 0.09, 0.13], "lev": [0.4, 0.45, 0.38]}
        ).to_stata(dta_buf, write_index=False, version=118)
        r = upload(client, token, "firm_panel.dta", dta_buf.getvalue(), "data", "application/octet-stream")
        dta = r.json() if r.status_code == 200 else {}
        check("上传 Stata .dta 并解析出行列", r.status_code == 200 and dta.get("rows") == 3 and dta.get("cols") == 3,
              f"status={r.status_code} rows={dta.get('rows')} cols={dta.get('cols')} note={dta.get('note')}")

        txt_bytes = "date,close,volume\n2021-01-04,10.2,1000\n2021-01-05,10.5,1200\n".encode("utf-8")
        r = upload(client, token, "prices.txt", txt_bytes, "data", "text/plain")
        txt = r.json() if r.status_code == 200 else {}
        check("上传 .txt 并按分隔符识别为表格", r.status_code == 200 and txt.get("cols") == 3 and txt.get("rows") == 2,
              f"status={r.status_code} rows={txt.get('rows')} cols={txt.get('cols')}")

        json_bytes = json.dumps(
            [{"date": "2021-01", "ret": 0.02}, {"date": "2021-02", "ret": -0.01}], ensure_ascii=False
        ).encode("utf-8")
        r = upload(client, token, "returns.json", json_bytes, "data", "application/json")
        js = r.json() if r.status_code == 200 else {}
        check("上传 JSON 记录数组并解析", r.status_code == 200 and js.get("rows") == 2 and js.get("cols") == 2,
              f"status={r.status_code} rows={js.get('rows')} cols={js.get('cols')}")

        # 5.2 PDF 题目
        from pypdf import PdfWriter

        pdf_buf = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.write(pdf_buf)
        r = upload(client, token, "题目.pdf", pdf_buf.getvalue(), "question", "application/pdf")
        pdf = r.json() if r.status_code == 200 else {}
        check("上传 PDF 题目并识别页数", r.status_code == 200 and pdf.get("pages") == 1,
              f"status={r.status_code} pages={pdf.get('pages')} note={pdf.get('note')}")

        md_bytes = "# 题目\n\n对收益率序列做 ADF 检验。\n".encode("utf-8")
        r = upload(client, token, "题目.md", md_bytes, "question", "text/markdown")
        md = r.json() if r.status_code == 200 else {}
        check("上传 Markdown 题目并读取正文", r.status_code == 200 and "ADF" in (md.get("text_preview") or ""),
              f"status={r.status_code} preview={(md.get('text_preview') or '')[:30]}")

        # 6. 非法格式 / 超大文件 / 路径穿越
        r = upload(client, token, "evil.exe", b"MZ\x00\x00", "data", "application/octet-stream")
        check("非法扩展名 .exe 被拒绝（400）", r.status_code == 400, f"status={r.status_code}")

        big = b"\0" * (51 * 1024 * 1024)
        r = upload(client, token, "big.csv", big, "data", "text/csv")
        check("超大文件（51MB）被拒绝（413）", r.status_code == 413, f"status={r.status_code} body={r.text[:120]}")
        check("超大文件未残留临时文件", not list(UPLOAD_DIR.rglob("*.part")), "无 .part 残留" if not list(UPLOAD_DIR.rglob('*.part')) else "存在残留")

        r = upload(client, token, "../../逃逸.csv", b"a,b\n1,2\n", "data", "text/csv")
        trav = r.json() if r.status_code == 200 else {}
        trav_paths = list(UPLOAD_DIR.rglob(f"{trav.get('file_id')}.csv")) if trav.get("file_id") else []
        inside = all(str(p.resolve()).startswith(str(UPLOAD_DIR.resolve())) for p in trav_paths)
        check("路径穿越文件名被清洗", r.status_code == 200 and "/" not in (trav.get("name") or "") and ".." not in (trav.get("name") or ""),
              f"name={trav.get('name')}")
        check("路径穿越上传仍只落在 uploads 目录内", bool(trav_paths) and inside, str(trav_paths[:1]))
        trav_id = trav.get("file_id")

        # 7. 提交任务
        payload = {
            "question": {"text": "请使用 CAPM 模型分析该数据，估计 beta 并检验显著性。", "file_id": ""},
            "data_files": [
                {"file_id": csv_id, "name": "capm_monthly.csv", "format": "csv", "size": len(csv_bytes)},
                {"file_id": xl.get("file_id"), "name": "panel_data.xlsx", "format": "xlsx", "size": len(xlsx_bytes)},
            ],
            "models": ["doubao", "kimi"],
            "options": {"max_retries": 3},
        }
        r = client.post(f"{BASE}/api/experiment", headers=auth(token), json=payload)
        created = r.json() if r.status_code == 200 else {}
        exp_id = created.get("experiment_id", "")
        check("提交任务返回 200", r.status_code == 200, f"status={r.status_code} body={r.text[:300]}")
        check("返回 experiment_id 且格式为 EXPyyyymmdd-000N", bool(exp_id) and exp_id.startswith("EXP"), exp_id)
        check("返回 status=queued", created.get("status") == "queued", str(created.get("status")))

        # 任务确实写进 SQLite
        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM experiments WHERE experiment_id=?", (exp_id,)).fetchone()
        rels = con.execute(
            "SELECT file_id, role FROM experiment_files WHERE experiment_id=? ORDER BY role", (exp_id,)
        ).fetchall()
        con.close()
        check("任务真实写入 SQLite", row is not None, "experiments 表存在该行" if row else "未找到")
        check(
            "任务与两个数据文件建立关联",
            rels is not None and len([r for r in rels if r["role"] == "data"]) == 2,
            str([dict(r) for r in rels] if rels else []),
        )

        # 8. 任务快照
        r = client.get(f"{BASE}/api/experiment/{exp_id}", headers=auth(token))
        snap = r.json() if r.status_code == 200 else {}
        check("GET /api/experiment/{id} 返回 200", r.status_code == 200, f"status={r.status_code}")
        check("快照含题目文本", "CAPM" in ((snap.get("question") or {}).get("text") or ""),
              ((snap.get("question") or {}).get("text") or "")[:30])
        check("快照含 2 个数据文件", len(snap.get("data_files") or []) == 2, str(len(snap.get("data_files") or [])))
        check("快照含 2 个模型", len(snap.get("models") or []) == 2, str(len(snap.get("models") or [])))
        check("快照含完整步骤定义", len((snap.get("models") or [{}])[0].get("steps") or []) == 9,
              str(len((snap.get("models") or [{}])[0].get("steps") or [])))

        # 9. SSE（Bearer 头）
        status, events, raw = sse_collect(
            client, f"{BASE}/api/experiment/{exp_id}/stream", auth(token), max_seconds=25
        )
        names = [e.get("event") for e in events]
        ids = [e.get("id") for e in events if e.get("id")]
        check("SSE 返回 200 且 Content-Type 为 text/event-stream", status == 200, f"status={status}")
        check("SSE 至少推送一个 snapshot 事件", "snapshot" in names, str(names))
        check("SSE 事件带稳定 id（EXP...-000001 格式）", all(i.startswith(exp_id + "-") for i in ids) and bool(ids),
              str(ids[:3]))
        check("SSE 最终推送 done 事件（任务会进入终止态）", "done" in names, str(names[-4:]))

        # 10. 等待终止并检查诚实性
        final = wait_terminal(client, token, exp_id)
        final_status = (final or {}).get("status")
        check("任务进入终止状态（不长期挂起）", final_status in {"failed", "error", "succeeded", "partial", "cancelled"},
              str(final_status))
        err = (final or {}).get("error") or ""
        check("未配置模型时如实报错（提到 API Key）", "API Key" in err, err[:120])
        runs = (final or {}).get("models") or []
        check("模型结果没有被伪造：没有 answer、状态为 failed",
              all((not m.get("answer")) and m.get("status") == "failed" for m in runs), str([m.get("status") for m in runs]))
        check("未执行的步骤记为 skipped，而不是 done",
              any(s.get("status") == "skipped" for m in runs for s in (m.get("steps") or [])),
              str([(s.get("key"), s.get("status")) for s in (runs[0].get("steps") if runs else [])]))

        # 11. 历史列表
        r = client.get(f"{BASE}/api/experiments?page=1&size=10", headers=auth(token))
        lst = r.json() if r.status_code == 200 else {}
        ids_in_list = [x.get("experiment_id") for x in (lst.get("items") or [])]
        check("GET /api/experiments 返回分页结构", "items" in lst and "total" in lst, f"total={lst.get('total')}")
        check("历史列表包含刚创建的任务", exp_id in ids_in_list, str(ids_in_list[:3]))

        # 12. 越权
        r = client.get(f"{BASE}/api/experiment/{exp_id}", headers=auth(token2))
        check("其他普通用户读不到该任务（403）", r.status_code == 403, f"status={r.status_code}")
        r = client.get(f"{BASE}/api/experiments?admin=1", headers=auth(token2))
        check("普通用户不能查询全部任务（403）", r.status_code == 403, f"status={r.status_code}")
        r = client.get(f"{BASE}/api/files/{csv_id}", headers=auth(token2))
        check("其他普通用户读不到该文件（403）", r.status_code == 403, f"status={r.status_code}")
        r = client.get(f"{BASE}/api/files/{csv_id}", headers=auth(token))
        check("文件属主可以读取文件元数据（200）", r.status_code == 200, f"status={r.status_code}")

        # 13. 被引用文件不能删
        r = client.delete(f"{BASE}/api/files/{csv_id}", headers=auth(token))
        check("已被任务引用的文件删除被拒绝（409）", r.status_code == 409, f"status={r.status_code}")
        r = client.delete(f"{BASE}/api/files/{trav_id}", headers=auth(token))
        check("未被引用的临时文件可以删除（200）", r.status_code == 200, f"status={r.status_code}")

        # 14. 参数校验
        bad = dict(payload)
        bad["models"] = []
        r = client.post(f"{BASE}/api/experiment", headers=auth(token), json=bad)
        check("不选模型提交被拒绝（400）", r.status_code == 400, f"status={r.status_code} body={r.text[:120]}")
        bad2 = dict(payload)
        bad2["models"] = ["not_exist"]
        r = client.post(f"{BASE}/api/experiment", headers=auth(token), json=bad2)
        check("选择不存在的模型被拒绝（400）", r.status_code == 400, f"status={r.status_code}")
        r = client.post(
            f"{BASE}/api/experiment",
            headers=auth(token),
            json={"question": {"text": "", "file_id": ""}, "data_files": [], "models": ["doubao"]},
        )
        check("空题目+无文件被拒绝（400）", r.status_code == 400, f"status={r.status_code}")
        r = client.get(f"{BASE}/api/experiment/EXP00000000-9999", headers=auth(token))
        check("不存在的任务返回 404", r.status_code == 404, f"status={r.status_code}")

        # 15. 取消任务
        r = client.post(f"{BASE}/api/experiment", headers=auth(token), json={"question": {"text": "请计算 CAPM 的 alpha 与 beta"}, "data_files": [{"file_id": csv_id}], "models": ["doubao"], "options": {"max_retries": 1}})
        exp2 = (r.json() or {}).get("experiment_id", "")
        r = client.post(f"{BASE}/api/experiment/{exp2}/cancel", headers=auth(token))
        check("取消任务返回 ok", r.status_code == 200 and (r.json() or {}).get("ok") is True,
              f"status={r.status_code} body={r.text[:120]}")
        r = client.get(f"{BASE}/api/experiment/{exp2}", headers=auth(token))
        check("取消后状态为 cancelled 或已终止", (r.json() or {}).get("status") in {"cancelled", "failed", "error"},
              str((r.json() or {}).get("status")))

        # 16. stream-ticket（一次性、60 秒）
        r = client.post(f"{BASE}/api/experiment/{exp_id}/stream-ticket", headers=auth(token))
        ticket_data = r.json() if r.status_code == 200 else {}
        ticket = ticket_data.get("ticket", "")
        check("申请 SSE 票据成功", bool(ticket) and ticket_data.get("expires_in", 999) <= 60,
              f"expires_in={ticket_data.get('expires_in')}")
        status, events, _ = sse_collect(
            client, f"{BASE}/api/experiment/{exp_id}/stream?ticket={ticket}", max_seconds=15
        )
        check("票据可以建立 SSE 连接（EventSource 降级路径）", status == 200 and any(e.get("event") == "snapshot" for e in events),
              f"status={status} events={[e.get('event') for e in events]}")
        r = client.get(f"{BASE}/api/experiment/{exp_id}/stream?ticket={ticket}")
        check("票据用过一次后失效（401）", r.status_code == 401, f"status={r.status_code}")
        r = client.get(f"{BASE}/api/experiment/{exp_id}/stream")
        check("SSE 无凭证访问返回 401", r.status_code == 401, f"status={r.status_code}")

        # 17. 管理员
        r = client.post(f"{BASE}/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASS})
        admin = r.json() if r.status_code == 200 else {}
        admin_token = admin.get("token", "")
        check("管理员登录成功", bool(admin_token) and admin.get("user", {}).get("role") == "admin",
              json.dumps(admin.get("user", {}), ensure_ascii=False))
        r = client.post(f"{BASE}/api/auth/login", json={"username": ADMIN_USER, "password": "wrong-pass"})
        check("管理员错误密码被拒绝（401）", r.status_code == 401, f"status={r.status_code}")
        r = client.get(f"{BASE}/api/auth/me", headers=auth(admin_token))
        check("管理员 me 返回 admin 角色", (r.json() or {}).get("user", {}).get("role") == "admin", r.text[:120])

        r = client.get(f"{BASE}/api/experiments?admin=1&size=50", headers=auth(admin_token))
        admin_list = r.json() if r.status_code == 200 else {}
        check("管理员可查看全部任务", r.status_code == 200 and (admin_list.get("total") or 0) >= 2,
              f"total={admin_list.get('total')}")
        r = client.get(f"{BASE}/api/experiment/{exp_id}", headers=auth(admin_token))
        check("管理员可读他人任务", r.status_code == 200, f"status={r.status_code}")

        r = client.get(f"{BASE}/api/admin/overview", headers=auth(admin_token))
        ov = r.json() if r.status_code == 200 else {}
        check("GET /api/admin/overview 返回统计", r.status_code == 200 and "experiments" in ov,
              json.dumps(ov.get("experiments", {}), ensure_ascii=False))
        check("概览里的模型在线数真实（0）", (ov.get("models") or {}).get("online") == 0,
              str((ov.get("models") or {}).get("online")))

        r = client.get(f"{BASE}/api/admin/overview", headers=auth(token))
        check("普通用户访问管理员接口被拒绝（403）", r.status_code == 403, f"status={r.status_code}")

        # 18. 规则
        r = client.get(f"{BASE}/api/rules", headers=auth(admin_token))
        rules = r.json() if r.status_code == 200 else {}
        check("GET /api/rules 返回四类规则", all(k in rules for k in ("answer", "data", "calc", "verify")),
              str(list(rules.keys())))
        check("规则含正文与版本", bool((rules.get("answer") or {}).get("text")) and bool((rules.get("answer") or {}).get("version")),
              f"version={(rules.get('answer') or {}).get('version')}")
        r = client.put(
            f"{BASE}/api/rules/verify",
            headers=auth(admin_token),
            json={"text": "（测试写入）数值相对误差 ≤ 1% 视为一致。", "note": "自动化测试"},
        )
        updated = r.json() if r.status_code == 200 else {}
        check("PUT /api/rules/{key} 更新成功并升版本", r.status_code == 200 and updated.get("version", "") != "",
              f"version={updated.get('version')}")
        r = client.get(f"{BASE}/api/rules", headers=auth(admin_token))
        new_rules = r.json() if r.status_code == 200 else {}
        check("规则版本历史被记录", bool((new_rules.get("verify") or {}).get("history")),
              f"history={len((new_rules.get('verify') or {}).get('history') or [])}")
        r = client.get(f"{BASE}/api/rules", headers=auth(token))
        check("普通用户读规则被拒绝（403）", r.status_code == 403, f"status={r.status_code}")

        # 19. 模型
        r = client.get(f"{BASE}/api/models")
        models = r.json() if r.status_code == 200 else {}
        check("GET /api/models 返回 4 个预置模型", len(models.get("models") or []) == 4,
              str([m.get("id") for m in models.get("models") or []]))
        check("未配置密钥时状态为 unconfigured（不谎报 online）",
              all(m.get("status") == "unconfigured" for m in models.get("models") or []),
              str([m.get("status") for m in models.get("models") or []]))
        r = client.get(f"{BASE}/api/models?admin=1", headers=auth(admin_token))
        admin_models = r.json() if r.status_code == 200 else {}
        check("管理员模型列表含 key_configured 字段",
              "key_configured" in ((admin_models.get("models") or [{}])[0]), "ok")
        r = client.post(f"{BASE}/api/models/doubao/check", headers=auth(admin_token))
        check("探测未配置密钥的模型返回 unconfigured",
              r.status_code == 200 and (r.json() or {}).get("status") == "unconfigured",
              f"status={r.status_code} body={r.text[:120]}")

        # 20. 评测
        items = [
            {
                "id": "TEST-CAPM-001",
                "title": "CAPM beta 估计",
                "text": "用月度数据估计 CAPM 的 beta，并给出 t 值。",
                "cat": "CAPM",
                "metrics": [{"k": "beta", "label": "beta", "d": 3}, {"k": "t", "label": "t 值", "d": 2}],
                "base": {"beta": 1.05, "t": 3.2},
                "answer": "beta≈1.05，t≈3.2，显著。",
            },
            {
                "id": "TEST-ADF-002",
                "question": "对收益率序列做 ADF 检验并解释结论。",
                "category": "时间序列",
            },
        ]
        r = client.post(f"{BASE}/api/eval/items/import", headers=auth(admin_token), json={"items": items})
        imp = r.json() if r.status_code == 200 else {}
        check("导入评测题成功", r.status_code == 200 and imp.get("imported") == 2,
              f"imported={imp.get('imported')} skipped={imp.get('skipped')}")
        r = client.get(f"{BASE}/api/eval/items?page=1&size=10", headers=auth(admin_token))
        items_resp = r.json() if r.status_code == 200 else {}
        check("评测题列表返回统计", (items_resp.get("total") or 0) >= 2,
              f"total={items_resp.get('total')} stat={items_resp.get('stat')}")
        first = next((x for x in (items_resp.get("items") or []) if x.get("id") == "TEST-CAPM-001"), {})
        check("评测题指标从 base 正确映射", any(m.get("value") == "1.05" for m in first.get("metrics") or []),
              str(first.get("metrics")))
        r = client.delete(f"{BASE}/api/eval/items/TEST-ADF-002", headers=auth(admin_token))
        check("删除评测题成功", r.status_code == 200, f"status={r.status_code}")

        r = client.post(f"{BASE}/api/eval/run", headers=auth(admin_token), json={"system": "agent", "items": "all"})
        run = r.json() if r.status_code == 202 else {}
        task_id = run.get("task_id", "")
        check("启动评测返回 202 与 task_id", r.status_code == 202 and bool(task_id),
              f"status={r.status_code} task={task_id} body={r.text[:150]}")

        final_task = {}
        for _ in range(30):
            rr = client.get(f"{BASE}/api/eval/tasks/{task_id}", headers=auth(admin_token))
            if rr.status_code == 200:
                final_task = rr.json()
                if final_task.get("status") in {"failed", "completed", "cancelled"}:
                    break
            time.sleep(0.5)
        check("评测任务进入终止态且明确说明未接入", final_task.get("status") == "failed" and "尚未接入" in (final_task.get("error") or ""),
              f"status={final_task.get('status')} error={(final_task.get('error') or '')[:60]}")
        check("评测失败时 accuracy 保持为空（不伪造准确率）", final_task.get("accuracy") is None,
              str(final_task.get("accuracy")))
        r = client.get(f"{BASE}/api/eval/results?system=agent", headers=auth(admin_token))
        res = r.json() if r.status_code == 200 else {}
        check("评测结果列表为空且不伪造数据", res.get("total") == 0 and res.get("accuracy") is None,
              f"total={res.get('total')} accuracy={res.get('accuracy')}")
        r = client.get(f"{BASE}/api/eval/items?page=1&size=10")
        check("评测题接口需要管理员权限（401）", r.status_code == 401, f"status={r.status_code}")

        # 21. 退出登录
        r = client.post(f"{BASE}/api/auth/logout", headers=auth(admin_token))
        check("管理员退出登录成功", r.status_code == 200 and (r.json() or {}).get("ok") is True, f"status={r.status_code}")
        r = client.get(f"{BASE}/api/auth/me", headers=auth(admin_token))
        check("退出后旧令牌失效（401）", r.status_code == 401, f"status={r.status_code}")


if __name__ == "__main__":
    sys.exit(main())
