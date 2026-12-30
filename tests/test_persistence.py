"""重启后持久化验证：需要先手动重启后端，再运行本脚本。

验证点：
1. 重启后管理员账号仍可登录（数据没丢）；
2. 重启前创建的任务仍能按 id 查到，且数据文件关联、行数列数完整；
3. 文件元数据接口仍可访问，且服务器上的物理文件仍存在；
4. 重启时处于 queued 状态的任务被标记为 error（如实告知中断，不伪装成功）；
5. 另一个普通用户仍然无法访问别人的任务。
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import httpx

BASE = os.environ.get("TEST_BASE_URL", "http://127.0.0.1:8011").rstrip("/")
ROOT = Path(__file__).resolve().parent.parent
# 允许指定被验证服务所用的库/上传目录（默认仍指向开发库 data/app.db）
DB_PATH = Path(os.environ.get("TEST_DB_PATH") or (ROOT / "data" / "app.db"))
UPLOAD_DIR = Path(os.environ.get("TEST_UPLOAD_DIR") or (ROOT / "uploads"))
ADMIN_USER = os.environ.get("TEST_ADMIN_USER", "admin")
ADMIN_PASS = os.environ.get("TEST_ADMIN_PASS", "admin123456")

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASSED if cond else FAILED).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))


def auth(t: str) -> dict:
    return {"Authorization": f"Bearer {t}"}


def main() -> int:
    with httpx.Client(timeout=30) as client:
        r = client.post(f"{BASE}/api/auth/login", json={"username": ADMIN_USER, "password": ADMIN_PASS})
        admin_token = (r.json() or {}).get("token", "") if r.status_code == 200 else ""
        check("重启后管理员仍能登录（用户表持久化）", bool(admin_token), f"status={r.status_code}")

        r = client.get(f"{BASE}/api/experiments?admin=1&size=50", headers=auth(admin_token))
        data = r.json() if r.status_code == 200 else {}
        items = data.get("items") or []
        check("重启后历史任务仍在（experiments 表持久化）", (data.get("total") or 0) >= 2, f"total={data.get('total')}")

        target = next((x for x in items if x.get("experiment_id") == "EXP20261219-0001"), None)
        check("能查到重启前创建的任务 EXP20261219-0001", target is not None, str([x.get("experiment_id") for x in items][:4]))

        if target:
            r = client.get(f"{BASE}/api/experiment/EXP20261219-0001", headers=auth(admin_token))
            snap = r.json() if r.status_code == 200 else {}
            files = snap.get("data_files") or []
            check("重启后任务快照仍可读取", r.status_code == 200 and bool(snap.get("experiment_id")), f"status={r.status_code}")
            check("重启后数据文件关联仍在", len(files) == 2, str(len(files)))
            check("重启后文件行数元数据仍在", any(f.get("rows") == 30 for f in files), str([f.get("rows") for f in files]))
            check("重启后首次上传的 CSV 预览仍在", bool(files[0].get("columns")), str(files[0].get("columns")))

            csv_id = next((f["file_id"] for f in files if f.get("format") == "csv"), "")
            if csv_id:
                r = client.get(f"{BASE}/api/files/{csv_id}", headers=auth(admin_token))
                meta = r.json() if r.status_code == 200 else {}
                check("重启后文件元数据接口可用", r.status_code == 200, f"status={r.status_code}")
                found = list(UPLOAD_DIR.rglob(f"{csv_id}.csv"))
                check("重启后服务器上的物理文件仍存在", bool(found), str(found[:1]))
                check("文件大小与元数据一致", bool(found) and found[0].stat().st_size == meta.get("size"),
                      f"disk={found[0].stat().st_size if found else 'NA'} meta={meta.get('size')}")

        # 重启时被中断的任务必须标记为 error
        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        row = con.execute(
            "SELECT status, error FROM experiments WHERE experiment_id='EXP20261219-9001'"
        ).fetchone()
        con.close()
        check("重启时 queued 的任务被标记为 error（不伪装成功）",
              row is not None and row[0] == "error" and "重启" in (row[1] or ""),
              str(row))

        # 另一个普通用户依旧无权访问
        r = client.post(f"{BASE}/api/auth/session", json={})
        other = (r.json() or {}).get("token", "")
        r = client.get(f"{BASE}/api/experiment/EXP20261219-0001", headers=auth(other))
        check("重启后越权访问仍然被拒绝（403）", r.status_code == 403, f"status={r.status_code}")

    print("-" * 70)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        print("失败项：")
        for n in FAILED:
            print("  -", n)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
