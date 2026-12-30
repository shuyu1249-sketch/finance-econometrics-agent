r"""规则 V2.0 接入的**真实在线大模型**端到端联调（真实 API + 真实执行 + 真实 SQLite）。

与 tests/test_rules_v2_e2e.py 的区别：
- e2e 用本地桩模型，只能证明链路；
- 本脚本用 .env 里的真实模型（默认 deepseek）真的生成代码、真的在 A9 执行、
  真的走 A10 决策与 A12 校验，用来证明规则块确实进入了真实模型调用、规则核对确实写入了真实记录。

检查项：
  1) 任务终态与 A12 结论（真实执行结果，不美化）
  2) rule_plan_json 落库：规则版本/指纹/识别/7 步计划/数据质量/方法参数/声明
  3) 真实模型调用记录：提示词版本、以及提示词快照里确实包含“规则执行口径 V2.0”
  4) A12 报告中出现“规则核对：…”条目（7.5/8.3/9.2 并入）
  5) /record 与导出 JSON 都能查到 rule_engine，且不含密钥

用法（在 houduan 目录）：
    .\.venv\Scripts\python.exe tools\real_rules_v2_check.py
    .\.venv\Scripts\python.exe tools\real_rules_v2_check.py --model deepseek

前置：.env 已配置真实 API Key；本机无 Docker，使用 local 模式（脚本内显式允许，仅本机演示）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.real_validation_check import Backend, submit  # noqa: E402

CAPM_Q = (
    "使用数据文件中的 r_stock（基金收益）与 r_mkt（市场收益），以 rf 为无风险利率，"
    "估计 CAPM 单因子模型，计算 alpha、beta、t 统计量、p 值与 R2，并说明回归结果。"
)
DATA = ROOT.parent / "数据样例" / "capm_monthly.csv"


def admin_token(base: str) -> str:
    with httpx.Client(timeout=30) as c:
        return c.post(f"{base}/api/auth/login",
                      json={"username": "admin", "password": "admin123456"}).json().get("token", "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek")
    ap.add_argument("--save", default=str(ROOT / "docs" / "evidence" / "rules_v2" / "real_rules_v2.json"))
    args = ap.parse_args()

    if not DATA.exists():
        print(f"[FAIL] 找不到数据样例：{DATA}")
        return 2
    csv_bytes = DATA.read_bytes()

    be = Backend(exec_timeout=180)
    ok = True
    summary: dict = {}
    try:
        be.start()
        print(f"后端已启动：{be.base}（local 执行器，真实模型 {args.model}）")
        snap = submit(be.base, models=[args.model], question=CAPM_Q,
                      csv_bytes=csv_bytes, filename="capm_monthly.csv", timeout=1500)
        exp_id = snap["_id"]
        print(f"任务终态：{snap.get('status')}｜{str(snap.get('error') or '')[:200]}")

        token = admin_token(be.base)
        with httpx.Client(timeout=120) as c:
            rec = c.get(f"{be.base}/api/experiment/{exp_id}/record",
                        headers={"Authorization": f"Bearer {token}"}).json()
            export = c.get(f"{be.base}/api/experiment/{exp_id}/export",
                           headers={"Authorization": f"Bearer {token}"}).json()

        plan = rec.get("rule_engine") or {}
        export_body = export.get("record") if isinstance(export.get("record"), dict) else export
        checks_to_assert = [
            ("规则快照已落库", bool(plan.get("rule_version"))),
            ("规则版本=2.0", plan.get("rule_version") == "2.0"),
            ("规则指纹 64 位", len(str(plan.get("rule_digest") or "")) == 64),
            ("任务识别非空", bool((plan.get("profile") or {}).get("task_types"))),
            ("执行计划 7 步", len((plan.get("plan") or {}).get("subtasks") or []) == 7),
            ("默认参数已下发", bool((plan.get("plan") or {}).get("params"))),
            ("数据质量报告非空", bool((plan.get("data_quality") or {}).get("files"))),
            ("声明清单非空", bool(plan.get("declarations"))),
            ("机器核对明细非空", bool(plan.get("checks"))),
            ("导出 JSON 含规则快照", bool((export_body.get("rule_engine") or {}).get("rule_version"))),
        ]

        models = ((rec.get("validation_snapshot") or {}).get("models")) or {}
        rep = models.get(args.model) or {}
        names = [str(x.get("name") or "") for x in rep.get("checks") or []]
        checks_to_assert.append(("A12 出现规则核对项", any(n.startswith("规则核对：") for n in names)))
        checks_to_assert.append(("A12 结论不是 failed", rep.get("validation_status") != "failed"))

        prompts = rec.get("prompt_templates") or []
        gen = next((p for p in prompts if p.get("prompt_type") == "generate_code"), {})
        # 提示词模板快照只存“模板骨架”，运行期拼进去的规则块要去真实调用记录里查
        import sqlite3  # noqa: PLC0415

        con = sqlite3.connect(be.db_path)
        try:
            rows = con.execute(
                "select purpose, prompt_version, prompt_text from model_calls "
                "where experiment_id=? order by created_at", (exp_id,)
            ).fetchall()
        finally:
            con.close()
        gen_prompts = [r[2] or "" for r in rows if r[0] == "generate_code"]
        decide_prompts = [r[2] or "" for r in rows if r[0] == "decide"]
        checks_to_assert.append(("真实代码生成提示词含规则块",
                                 any("规则执行口径 V2.0" in p for p in gen_prompts)))
        checks_to_assert.append(("真实决策提示词含规则块（L1—L4）",
                                 any("规则执行口径 V2.0" in p and "L4" in p for p in decide_prompts)))
        checks_to_assert.append(("提示词版本为 codegen-v2", str(gen.get("version")) == "codegen-v2"))

        calls = rec.get("model_calls") or []
        purposes = {str(c.get("purpose") or "") for c in calls}
        checks_to_assert.append(("有真实 generate_code 调用", "generate_code" in purposes))
        params_ok = all(
            c.get("temperature") is not None and c.get("max_tokens") is not None
            for c in calls if str(c.get("purpose")) in {"generate_code", "decide", "fix_code"}
        )
        checks_to_assert.append(("每次模型调用都记录了真实参数", params_ok))

        text = json.dumps(export, ensure_ascii=False)
        checks_to_assert.append(("导出不含 Bearer/ak- 等敏感串",
                                 "Bearer " not in text and "ak-" not in text))

        for name, cond in checks_to_assert:
            print(("[PASS] " if cond else "[FAIL] ") + name)
            ok = ok and bool(cond)

        summary = {
            "experiment_id": exp_id,
            "status": snap.get("status"),
            "model": args.model,
            "validation_status": rep.get("validation_status"),
            "validation_summary": rep.get("summary"),
            "rule_version": plan.get("rule_version"),
            "rule_digest": plan.get("rule_digest"),
            "profile": (plan.get("profile") or {}).get("task_types"),
            "plan_steps": len((plan.get("plan") or {}).get("subtasks") or []),
            "params": [p.get("key") for p in (plan.get("plan") or {}).get("params") or []],
            "data_quality": (plan.get("data_quality") or {}).get("summary"),
            "rule_checks": [c.get("name") for c in (plan.get("checks") or {}).get(args.model, {}).get("checks") or []],
            "declarations": (plan.get("declarations") or {}).get(args.model),
            "prompt_version": gen.get("version"),
            "checks": [{"name": n, "ok": bool(c)} for n, c in checks_to_assert],
            "note": "真实在线大模型调用；不是桩、不是 Mock",
        }
        save = Path(args.save)
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n证据已保存：{save}")
    finally:
        be.stop()

    print("\n" + "=" * 70)
    print("结论：" + ("真实模型端到端通过" if ok else "存在未通过项，见上方 [FAIL]"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
