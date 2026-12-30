r"""Agent 核心能力的**真实在线模型**联调脚本（真实 API + 真实执行器 + 真实 SQLite）。

与 tests/test_agent_core_e2e.py 的区别：
  - e2e 用本地桩模型，只能证明链路与判定逻辑，**不代表真实模型能力**；
  - 本脚本用 .env 里配置的真实大模型（默认 deepseek）真写代码、真执行、真校验，
    用来证明：长上下文分块/检索、需求完整性判断、运行监控记录在真实调用下确实生效。

本脚本覆盖（单次真实调用链）：
  R1 长题目（>4000 字）→ 分块 + 摘要 + 按阶段检索，代码生成/决策/纠错提示词都拿到相关片段
  R2 需求完整性 → 因变量已明确，不打断；默认口径写入记录
  R3 运行监控 → 记录真实 token 用量、调用耗时、每模型成功率、执行器状态
  R4 A14 可追溯 → /record 与导出都能看到 agent_core，且不含任何密钥

不覆盖：重新规划需要“先错一次”的真实失败，成本高且不可控，已由单测 + 桩 e2e 覆盖。

用法（在 houduan 目录）：
    .\.venv\Scripts\python.exe tools\real_agent_core_check.py --model deepseek \
        --save docs\evidence\agent_core\real_agent_core.json

前置：.env 里填好真实 API Key；本机没有 Docker，脚本用 local 模式并显式允许
（与生产默认 docker 模式不同，只为让真实代码能在本机跑起来）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.real_validation_check import Backend, capm_csv  # noqa: E402

TERMINAL = {"succeeded", "partial", "failed", "error", "cancelled", "canceled", "timeout"}

QUESTION = (
    "使用 CAPM 单因子模型分析股票收益：因变量为 stock_ret（个股收益率），"
    "解释变量为 mkt_ret（市场组合收益率），无风险利率列为 rf。"
    "请先用 rf 构造超额收益，再估计 alpha、beta，报告 t 统计量、p 值与 R2，并解释 beta 的经济含义。"
)

APPENDIX = (
    "\n\n## 研究说明（长文档，用于真实场景下的长上下文处理验证）\n"
    "变量定义：stock_ret 为个股收益率（小数），mkt_ret 为市场组合收益率，rf 为无风险利率。\n"
    "数据口径：月度数据；缺失值必须声明，不得静默删除；收益率保留 6 位小数，t 值保留 3 位小数。\n"
    "分析约束：显著性水平 0.05；不做与题目无关的额外模型；结论必须给出样本区间、观测数与局限。\n"
    "输出要求：必须输出 alpha、beta、t 统计量、p 值、R2 与一句经济含义解释。\n"
    + "补充背景：相关文献讨论了市场风险溢价的时变特征、beta 的稳定性以及样本选择对估计的影响。" * 110
)


def submit(base: str, question: str, csv_bytes: bytes, timeout: int = 1500) -> dict:
    with httpx.Client(timeout=120) as client:
        token = client.post(f"{base}/api/auth/session", json={}).json().get("token", "")
        headers = {"Authorization": f"Bearer {token}"}
        up = client.post(
            f"{base}/api/files", headers=headers,
            files={"file": ("capm_monthly.csv", csv_bytes, "text/csv")},
            data={"kind": "data"},
        )
        up.raise_for_status()
        created = client.post(f"{base}/api/experiment", headers=headers, json={
            "question": {"text": question},
            "data_files": [{"file_id": up.json()["file_id"]}],
            "models": ["deepseek"],
            "options": {"max_retries": 3},
        })
        created.raise_for_status()
        exp_id = created.json().get("experiment_id") or created.json().get("id")
        print(f"  真实任务已提交：{exp_id}（题目 {len(question)} 字）")
        deadline = time.time() + timeout
        snap: dict = {}
        while time.time() < deadline:
            snap = client.get(f"{base}/api/experiment/{exp_id}", headers=headers).json()
            status = snap.get("status") or (snap.get("experiment") or {}).get("status")
            if status in TERMINAL:
                snap["_id"] = exp_id
                snap["_token"] = token
                return snap
            if status == "awaiting_input":
                print("  ⚠ 真实模型链路把任务暂停成 awaiting_input（需要人工补充信息）")
                snap["_id"] = exp_id
                snap["_token"] = token
                return snap
            time.sleep(2)
        raise RuntimeError(f"任务 {exp_id} 未在 {timeout}s 内结束")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    be = Backend(exec_timeout=240).start()
    out: dict = {"model": args.model, "kind": "real_online_model", "checks": []}
    try:
        snap = submit(be.base, QUESTION + APPENDIX, capm_csv(120))
        token = snap["_token"]
        exp_id = snap["_id"]
        with httpx.Client(timeout=120) as c:
            rec = c.get(f"{be.base}/api/experiment/{exp_id}/record",
                        headers={"Authorization": f"Bearer {token}"}).json()
            exported = c.get(f"{be.base}/api/experiment/{exp_id}/export",
                             headers={"Authorization": f"Bearer {token}"}).json()

        core = rec.get("agent_core") or {}
        ctx = core.get("context") or {}
        rt = core.get("runtime") or {}
        totals = rt.get("totals") or {}
        cl = core.get("clarify") or {}
        runs = snap.get("models") or []
        attempts = sum(len(r.get("attempts") or []) for r in runs)
        val = (snap.get("validation") or {}).get("models", {}).get("deepseek") or {}
        checks = [
            ("R0 任务在真实模型下正常结束", snap.get("status") in {"succeeded", "partial"}, snap.get("status")),
            ("R1 长题目触发分块", ctx.get("enabled") is True and int(ctx.get("chunk_count") or 0) > 1,
             f"chunks={ctx.get('chunk_count')} chars={ctx.get('total_chars')}"),
            ("R1 记录含结构化摘要与来源", bool(ctx.get("summary")) and bool(ctx.get("chunks")),
             str(list(ctx.get("summary") or {}))[:120]),
            ("R2 未因信息不足被打断", str(cl.get("level")) in {"defaults", "sufficient"}
             and len(cl.get("questions") or []) == 0, str(cl.get("level"))),
            ("R2 默认口径已声明", bool(cl.get("defaults")), str((cl.get("defaults") or [])[:1])),
            ("R3 真实模型调用有 token 与耗时记录",
             int(totals.get("calls") or 0) >= 1 and int(totals.get("tokens") or 0) > 0
             and totals.get("avg_latency_ms") is not None,
             json.dumps(totals, ensure_ascii=False)[:200]),
            ("R3 按模型汇总成功率", bool(rt.get("models")) and rt["models"][0].get("success_rate") is not None,
             str((rt.get("models") or [])[:1])[:160]),
            ("R3 执行器状态被记录", (rt.get("executor") or {}).get("mode") in {"local", "docker"},
             json.dumps(rt.get("executor") or {}, ensure_ascii=False)[:160]),
            ("R4 真实执行了 Python 代码", attempts >= 1
             and any((a.get("exit_code") == 0) for r in runs for a in (r.get("attempts") or [])),
             f"attempts={attempts}"),
            ("R4 A12 对真实结果给出结论", bool(val.get("validation_status")), str(val.get("validation_status"))),
            ("R5 导出含 agent_core 且不含密钥",
             "agent_core" in json.dumps(exported, ensure_ascii=False)
             and "sk-" not in json.dumps(exported, ensure_ascii=False)
             and "Bearer " not in json.dumps(exported, ensure_ascii=False), "ok"),
        ]
        print("\n真实模型联调结果：")
        for name, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name} | {detail}")
            out["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)[:400]})
        out.update({
            "experiment_id": exp_id,
            "status": snap.get("status"),
            "attempts": attempts,
            "validation": {"status": val.get("validation_status"), "summary": val.get("summary")},
            "agent_core": {
                "context": {"enabled": ctx.get("enabled"), "chunk_count": ctx.get("chunk_count"),
                            "total_chars": ctx.get("total_chars"),
                            "summary_fields": list(ctx.get("summary") or {})},
                "clarify": {"level": cl.get("level"), "defaults": cl.get("defaults")},
                "runtime": {"totals": totals, "models": rt.get("models"),
                            "executor": rt.get("executor"), "strategies": rt.get("strategies")},
            },
        })
        if args.save:
            path = Path(args.save)
            if not path.is_absolute():
                path = ROOT / path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n证据已保存：{path}")
        return 0 if all(c[1] for c in checks) else 1
    finally:
        be.stop()


if __name__ == "__main__":
    raise SystemExit(main())
