r"""A14 运行记录 + 历史查询接口测试：真实 HTTP、真实后端进程、临时数据库。

不联网、不调模型（模型密钥留空 → 任务必然失败），所以这里**只**验证：
接口契约、字段结构、搜索/筛选/分页、导出、文件哈希校验、权限隔离、
后端重启后的持久化、以及 A7—A13 旧接口没被破坏。

带「真实执行 + 纠错 + 校验」的完整记录请见 tests/test_record_e2e.py。

运行：
    .\.venv\Scripts\python.exe tests\test_record_api.py
"""

from __future__ import annotations

import hashlib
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
ADMIN_USER = "admin"
ADMIN_PASS = "admin123456"
TMP = Path(tempfile.mkdtemp(prefix="fma_a14_api_"))
DB_PATH = TMP / "app.db"
UPLOAD_DIR = TMP / "uploads"

PASSED: list[str] = []
FAILED: list[str] = []

CSV = ("date,stock_ret,mkt_ret,rf\n" + "".join(
    f"2019-{1 + (i - 1) // 12:02d}-{1 + (i - 1) % 28:02d},"
    f"{0.004 + i * 0.0004:.6f},{0.003 + i * 0.0003:.6f},0.002000\n" for i in range(1, 25)
)).encode("utf-8")


def check(name: str, cond, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"  [OK] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name}" + (f" -> {detail}" if detail else ""))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Backend:
    def __init__(self) -> None:
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None

    def start(self) -> "Backend":
        env = dict(os.environ)
        env.update({
            "DATABASE_URL": "sqlite:///" + DB_PATH.as_posix(),
            "UPLOAD_DIR": str(UPLOAD_DIR),
            "DATA_DIR": str(TMP / "data"),
            "ADMIN_PASSWORD": ADMIN_PASS,
            # 空密钥：绝不会有真实外网模型调用
            "DOUBAO_API_KEY": "", "KIMI_API_KEY": "", "DEEPSEEK_API_KEY": "", "QWEN_API_KEY": "",
            "LLM_FAKE": "false", "LLM_MAX_RETRIES": "0",
            "DECISION_ENABLED": "false", "FIX_ENABLED": "false",
            "EXECUTOR_MODE": "local", "EXECUTOR_ALLOW_INSECURE_LOCAL": "true",
            "EXECUTOR_TIMEOUT_SECONDS": "20",
            "WORKER_POLL_SECONDS": "0.2", "LOG_LEVEL": "warning",
        })
        self.proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"],
            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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


def session(base: str) -> tuple[str, dict]:
    with httpx.Client(timeout=30) as c:
        r = c.post(f"{base}/api/auth/session", json={})
        r.raise_for_status()
        data = r.json()
        return data["token"], {"Authorization": f"Bearer {data['token']}"}


def admin_session(base: str) -> dict:
    with httpx.Client(timeout=30) as c:
        r = c.post(f"{base}/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASS})
        r.raise_for_status()
        return {"Authorization": f"Bearer {r.json()['token']}"}


def upload(base: str, headers: dict, name: str, content: bytes, kind: str = "data") -> dict:
    with httpx.Client(timeout=60) as c:
        r = c.post(f"{base}/api/files", headers=headers, files={"file": (name, content, "text/csv")},
                   data={"kind": kind})
        r.raise_for_status()
        return r.json()


def create_exp(base: str, headers: dict, *, question: str, file_ids: list[str], models: list[str]) -> str:
    with httpx.Client(timeout=60) as c:
        r = c.post(f"{base}/api/experiment", headers=headers, json={
            "question": {"text": question},
            "data_files": [{"file_id": f} for f in file_ids],
            "models": models,
            "options": {"max_retries": 3},
        })
        r.raise_for_status()
        return r.json()["experiment_id"]


def wait_done(base: str, headers: dict, exp_id: str, timeout: int = 180) -> dict:
    deadline = time.time() + timeout
    snap: dict = {}
    with httpx.Client(timeout=60) as c:
        while time.time() < deadline:
            snap = c.get(f"{base}/api/experiment/{exp_id}", headers=headers).json()
            if snap.get("status") in {"succeeded", "partial", "failed", "error", "cancelled", "canceled"}:
                return snap
            time.sleep(0.4)
    raise RuntimeError(f"任务 {exp_id} 未结束：{json.dumps(snap, ensure_ascii=False)[:200]}")


def get_record(base: str, headers: dict, exp_id: str) -> tuple[int, dict]:
    with httpx.Client(timeout=60) as c:
        r = c.get(f"{base}/api/experiment/{exp_id}/record", headers=headers)
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, {}


def list_exps(base: str, headers: dict, query: str = "") -> dict:
    with httpx.Client(timeout=60) as c:
        r = c.get(f"{base}/api/experiments{('?' + query) if query else ''}", headers=headers)
        r.raise_for_status()
        return r.json()


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 74)
    print("A14 运行记录 · 接口测试（真实 HTTP + 临时库 + 后端重启验证）")
    print(f"临时库：{DB_PATH}")
    print("=" * 74)
    be = Backend().start()
    try:
        token_a, ha = session(be.base)
        token_b, hb = session(be.base)
        check("0 两个用户会话各自独立", token_a != token_b)

        f1 = upload(be.base, ha, "capm_monthly.csv", CSV)
        check("A7 回归：文件上传成功并返回 sha256", bool(f1.get("file_id")) and len(f1.get("sha256") or "") == 64,
              json.dumps(f1, ensure_ascii=False)[:120])

        e1 = create_exp(be.base, ha, question="用 capm_monthly.csv 估计 CAPM 的 beta，并给出 t 统计量。",
                        file_ids=[f1["file_id"]], models=["deepseek"])
        snap1 = wait_done(be.base, ha, e1)
        check("A7—A10 回归：任务能创建并跑到终态", snap1.get("status") in {"failed", "error", "partial"},
              str(snap1.get("status")))

        # ---------------- 1. 记录结构与字段 ----------------
        print("\n== 1. 运行记录接口（GET /api/experiment/{id}/record） ==")
        code, rec = get_record(be.base, ha, e1)
        check("1 本人可读取自己的运行记录（200）", code == 200, str(code))
        need = {"experiment", "files", "env", "prompts", "prompt_templates", "rules", "models",
                "attempts", "decisions", "repairs", "validations", "outputs", "model_calls",
                "timeline", "counts"}
        check("1 记录包含全部区块", need <= set(rec), str(need - set(rec)))
        meta = rec.get("experiment") or {}
        check("1 保存了用户原始题目",
              meta.get("question_text", "").startswith("用 capm_monthly.csv 估计 CAPM 的 beta"), meta.get("question_text"))
        check("1 记录实验编号/用户/状态/时间",
              meta.get("experiment_id") == e1 and meta.get("user_id") and meta.get("status")
              and meta.get("created_at"), json.dumps(meta, ensure_ascii=False)[:140])
        check("1 记录标题（从题目派生）", bool(meta.get("title")), meta.get("title"))
        check("1 记录记录状态 record_state", meta.get("record_state") in {"live", "final", "interrupted"},
              meta.get("record_state"))
        files = rec.get("files") or []
        check("1 数据文件与实验关联成功", len(files) == 1 and files[0]["file_id"] == f1["file_id"],
              json.dumps(files, ensure_ascii=False)[:160])
        fv = files[0] if files else {}
        check("1 文件记录含原始名/存储名/大小/哈希",
              fv.get("original_filename") == "capm_monthly.csv" and fv.get("stored_filename")
              and fv.get("file_size") == len(CSV) and fv.get("file_hash") == hashlib.sha256(CSV).hexdigest(),
              json.dumps(fv, ensure_ascii=False)[:160])
        ref = str(fv.get("storage_ref") or "")
        check("1 文件只给相对存储引用（不含绝对路径）",
              ref and ":" not in ref and not ref.startswith("/") and str(TMP) not in ref, ref)
        env = rec.get("env") or {}
        check("1 保存了运行环境快照（Python + 依赖版本）",
              bool(env.get("python_version")) and bool((env.get("packages") or {}).get("pandas")),
              json.dumps(env, ensure_ascii=False)[:140])
        check("1 环境里不含密钥字段", "api_key" not in json.dumps(env, ensure_ascii=False).lower())
        tpls = rec.get("prompt_templates") or []
        check("1 提示词模板仓库已登记（≥3 套）", len(tpls) >= 3, str(len(tpls)))
        check("1 模板带版本与哈希", all(t.get("version") and len(t.get("sha256") or "") == 64 for t in tpls))
        text = json.dumps(rec, ensure_ascii=False)
        check("1 记录里不出现服务器绝对路径", str(TMP) not in text and "C:\\\\" not in text)
        check("1 记录里不出现 API Key 形态字符串", "sk-" not in text)

        # ---------------- 2. 权限隔离 ----------------
        print("\n== 2. 用户权限隔离 ==")
        code_b, _ = get_record(be.base, hb, e1)
        check("2 用户 B 读用户 A 的记录被拒绝（403）", code_b == 403, str(code_b))
        with httpx.Client(timeout=60) as c:
            r = c.get(f"{be.base}/api/experiment/{e1}/export", headers=hb)
            check("2 用户 B 导出被拒绝（403）", r.status_code == 403, str(r.status_code))
            r2 = c.post(f"{be.base}/api/experiment/{e1}/record/verify-files", headers=hb)
            check("2 用户 B 校验文件被拒绝（403）", r2.status_code == 403, str(r2.status_code))
            r3 = c.get(f"{be.base}/api/experiment/{e1}", headers=hb)
            check("2 用户 B 读任务详情仍被拒绝（原有规则未被破坏）", r3.status_code == 403, str(r3.status_code))
        lb = list_exps(be.base, hb)
        check("2 用户 B 的历史列表看不到用户 A 的实验", all(i["experiment_id"] != e1 for i in lb["items"]),
              str([i["experiment_id"] for i in lb["items"]]))
        code_nf, _ = get_record(be.base, ha, "exp_not_exist_999")
        check("2 不存在的实验返回 404", code_nf == 404, str(code_nf))
        with httpx.Client(timeout=60) as c:
            r = c.get(f"{be.base}/api/experiment/../../etc/passwd/record", headers=ha)
            check("2 路径穿越式编号不会读到文件（4xx）", r.status_code in {400, 404, 405}, str(r.status_code))

        hadm = admin_session(be.base)
        code_adm, rec_adm = get_record(be.base, hadm, e1)
        check("2 管理员沿用原设计可读（200）", code_adm == 200, str(code_adm))
        check("2 管理员读到的是同一条记录", (rec_adm.get("experiment") or {}).get("experiment_id") == e1)

        # ---------------- 3. 列表 / 搜索 / 筛选 / 分页 ----------------
        print("\n== 3. 历史列表：搜索 / 筛选 / 分页 ==")
        f2 = upload(be.base, ha, "returns_monthly.csv", CSV.replace(b"stock_ret", b"fund_ret"))
        e2 = create_exp(be.base, ha, question="用 returns_monthly.csv 计算基金的超额收益与夏普比率。",
                        file_ids=[f2["file_id"]], models=["qwen"])
        wait_done(be.base, ha, e2)
        e3 = create_exp(be.base, ha, question="用 capm_monthly.csv 做 Fama-MacBeth 两阶段回归。",
                        file_ids=[f1["file_id"]], models=["deepseek", "qwen"])
        wait_done(be.base, ha, e3)

        lst = list_exps(be.base, ha, "page=1&size=20")
        ids = [i["experiment_id"] for i in lst["items"]]
        check("3 连续三次实验各占一条记录", len(set(ids)) == 3 and {e1, e2, e3} == set(ids), str(ids))
        item = next(i for i in lst["items"] if i["experiment_id"] == e1)
        for key in ("title", "outcome", "record_state", "validation_status", "retries", "model_ids",
                    "record_available", "question_preview", "created_at", "status", "duration_ms"):
            if key not in item:
                check(f"3 列表项含字段 {key}", False, str(sorted(item)))
                break
        else:
            check("3 列表项含 A14 新增字段（title/outcome/record_state/validation_status/retries/model_ids）", True)
        check("3 列表响应回显当前筛选条件", isinstance(lst.get("filters"), dict), str(lst.get("filters")))

        q_hit = list_exps(be.base, ha, "q=夏普")
        check("3 关键词搜索命中题目", [i["experiment_id"] for i in q_hit["items"]] == [e2],
              str([i["experiment_id"] for i in q_hit["items"]]))
        q_id = list_exps(be.base, ha, "q=" + e3)
        check("3 关键词搜索也能按实验编号命中", [i["experiment_id"] for i in q_id["items"]] == [e3])
        q_miss = list_exps(be.base, ha, "q=根本不存在的关键词XYZ")
        check("3 搜索无结果时 total=0（不返回全部）", q_miss["total"] == 0 and not q_miss["items"], str(q_miss["total"]))
        st = list_exps(be.base, ha, "status=running")
        check("3 按状态筛选（running 应为空）", st["total"] == 0, str(st["total"]))
        st2 = list_exps(be.base, ha, "status=failed")
        check("3 按状态筛选（failed 能查到自己失败的实验）",
              all(i["status"] == "failed" for i in st2["items"]) and st2["total"] >= 1, str(st2["total"]))
        md = list_exps(be.base, ha, "model=qwen")
        check("3 按模型筛选（qwen 命中 2 条）", {i["experiment_id"] for i in md["items"]} == {e2, e3},
              str([i["experiment_id"] for i in md["items"]]))
        oc = list_exps(be.base, ha, "outcome=completed")
        check("3 按结论筛选（无成功实验时为 0）", oc["total"] == 0, str(oc["total"]))
        oc2 = list_exps(be.base, ha, "outcome=validation_failed")
        check("3 按结论筛选参数可用（不会 500）", "items" in oc2, str(oc2)[:80])

        p1 = list_exps(be.base, ha, "page=1&size=2")
        p2 = list_exps(be.base, ha, "page=2&size=2")
        check("3 分页 size=2 第一页 2 条", len(p1["items"]) == 2, str(len(p1["items"])))
        check("3 分页第二页 1 条且不重复",
              len(p2["items"]) == 1 and not ({i["experiment_id"] for i in p1["items"]}
                                             & {i["experiment_id"] for i in p2["items"]}), str(p2["items"]))
        check("3 分页 total 保持总数", p1["total"] == 3 and p2["total"] == 3, f"{p1['total']}/{p2['total']}")
        with httpx.Client(timeout=60) as c:
            r = c.get(f"{be.base}/api/experiments?page=0&size=0", headers=ha)
        check("3 非法分页参数按原有契约被拒绝（422，不会被当成全量导出）",
              r.status_code == 422, str(r.status_code))

        # ---------------- 4. 导出 ----------------
        print("\n== 4. 记录导出 ==")
        with httpx.Client(timeout=60) as c:
            r = c.get(f"{be.base}/api/experiment/{e1}/export", headers=ha)
        check("4 导出返回 200 且是 JSON", r.status_code == 200 and "json" in r.headers.get("content-type", ""),
              r.headers.get("content-type"))
        check("4 导出带下载文件名", e1 in (r.headers.get("content-disposition") or ""),
              r.headers.get("content-disposition"))
        payload = r.json()
        check("4 导出是结构化对象（不是拼起来的文本）",
              isinstance(payload, dict) and payload.get("export", {}).get("schema") == "a14-record-1")
        check("4 导出含实验元数据与执行记录键",
              payload.get("experiment", {}).get("experiment_id") == e1
              and all(k in payload for k in ("files", "attempts", "decisions", "repairs", "validations", "outputs")))
        body = r.text
        check("4 导出不含密钥/绝对路径", "sk-" not in body and str(TMP) not in body)
        check("4 导出声明不含密钥", payload.get("security", {}).get("secrets_included") is False)

        # ---------------- 5. 文件哈希校验 ----------------
        print("\n== 5. 文件完整性校验接口 ==")
        with httpx.Client(timeout=120) as c:
            v = c.post(f"{be.base}/api/experiment/{e1}/record/verify-files", headers=ha)
        check("5 校验接口返回 200", v.status_code == 200, str(v.status_code))
        vd = v.json()
        check("5 未改动时 1 个文件全部一致", vd.get("checked") == 1 and vd.get("mismatch") == 0
              and vd.get("missing") == 0 and vd["items"][0]["status"] == "ok", json.dumps(vd, ensure_ascii=False)[:200])
        stored = Path(UPLOAD_DIR) / str(files[0]["storage_ref"])
        check("5 存储文件真实存在（在持久化 uploads 目录，不在执行器临时工作目录）",
              stored.exists() and "exec_work" not in stored.as_posix(), str(stored))

        original = stored.read_bytes()
        stored.write_bytes(original + b"2019-03-01,0.03,0.02,0.002\n")
        with httpx.Client(timeout=120) as c:
            v2 = c.post(f"{be.base}/api/experiment/{e1}/record/verify-files", headers=ha).json()
        check("5 文件被改写后报 mismatch", v2.get("mismatch") == 1, json.dumps(v2, ensure_ascii=False)[:200])
        stored.write_bytes(original)
        with httpx.Client(timeout=120) as c:
            v3 = c.post(f"{be.base}/api/experiment/{e1}/record/verify-files", headers=ha).json()
        check("5 恢复文件后重新校验回到 ok", v3.get("mismatch") == 0 and v3["items"][0]["status"] == "ok")

        backup = stored.read_bytes()
        stored.unlink()
        with httpx.Client(timeout=120) as c:
            v4 = c.post(f"{be.base}/api/experiment/{e1}/record/verify-files", headers=ha).json()
        check("5 文件丢失后报 missing（不静默）", v4.get("missing") == 1, json.dumps(v4, ensure_ascii=False)[:200])
        stored.write_bytes(backup)
        code_rec, rec_after = get_record(be.base, ha, e1)
        check("5 校验状态被写回记录（verify_status 已更新）",
              rec_after["files"][0]["verify_status"] in {"ok", "missing", "mismatch"},
              rec_after["files"][0]["verify_status"])

        # ---------------- 6. 后端重启 ----------------
        print("\n== 6. 后端重启后记录仍在 ==")
        before = get_record(be.base, ha, e1)[1]
        be.stop()
        be = Backend().start()
        check("6 重启后同一个用户凭证仍可用（token 落库）",
              httpx.get(f"{be.base}/api/health", headers=ha, timeout=10).status_code == 200)
        code_r, rec_r = get_record(be.base, ha, e1)
        check("6 重启后记录仍可读取（200）", code_r == 200, str(code_r))
        check("6 重启后题目仍然完整",
              (rec_r.get("experiment") or {}).get("question_text") == before["experiment"]["question_text"])
        check("6 重启后文件关联与哈希仍在",
              rec_r["files"][0]["file_hash"] == before["files"][0]["file_hash"], rec_r["files"][0]["file_hash"][:12])
        check("6 重启后提示词模板仍在", len(rec_r.get("prompt_templates") or []) == len(before.get("prompt_templates") or []))
        lst_r = list_exps(be.base, ha, "size=20")
        check("6 重启后历史列表仍为 3 条", lst_r["total"] == 3, str(lst_r["total"]))
        with httpx.Client(timeout=120) as c:
            v5 = c.post(f"{be.base}/api/experiment/{e1}/record/verify-files", headers=ha).json()
        check("6 重启后文件仍可校验（ok）", v5.get("checked") == 1 and v5.get("mismatch") == 0,
              json.dumps(v5, ensure_ascii=False)[:160])

        # ---------------- 7. 旧接口回归 ----------------
        print("\n== 7. A6—A13 回归（旧接口没被改坏） ==")
        with httpx.Client(timeout=60) as c:
            home = c.get(f"{be.base}/")
            check("7 GET / 仍返回前端页面", home.status_code == 200 and "<html" in home.text.lower(),
                  str(home.status_code))
            models = c.get(f"{be.base}/api/models", headers=ha)
            check("7 /api/models 正常", models.status_code == 200 and "models" in models.json(),
                  str(models.status_code))
            detail = c.get(f"{be.base}/api/experiment/{e1}", headers=ha).json()
            check("7 任务详情结构未变（status/models/outcome）",
                  detail.get("status") and isinstance(detail.get("models"), list) and detail.get("outcome"))
            check("7 详情里 models 仍是模型运行列表",
                  all("model_id" in m for m in detail["models"]), str(detail["models"])[:120])
            rules = c.get(f"{be.base}/api/rules", headers=ha)
            check("7 /api/rules 需要管理员权限（原设计未变，普通用户 403）", rules.status_code == 403,
                  str(rules.status_code))
            rules_adm = c.get(f"{be.base}/api/rules", headers=hadm)
            check("7 管理员可读 /api/rules", rules_adm.status_code == 200, str(rules_adm.status_code))
            ticket = c.post(f"{be.base}/api/experiment/{e1}/stream-ticket", headers=ha)
            check("7 SSE 一次性票据接口仍可用", ticket.status_code in {200, 404}, str(ticket.status_code))

        with sqlite3.connect(DB_PATH) as con:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            a14 = {"prompt_templates", "record_envs", "experiment_rule_snapshots", "record_attempts",
                   "record_decisions", "record_repairs", "validation_records", "experiment_outputs",
                   "schema_migrations"}
            check("7 A14 新表全部真实存在于数据库", a14 <= tables, str(a14 - tables))
            n_exp = con.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
            n_file = con.execute("SELECT COUNT(*) FROM experiment_files").fetchone()[0]
            check("7 数据库里确实有 3 条实验记录", n_exp == 3, str(n_exp))
            check("7 实验文件关联已落库", n_file >= 3, str(n_file))
    finally:
        be.stop()

    print("-" * 74)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        for name in FAILED:
            print("  失败：" + name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
