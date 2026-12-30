"""规则 V2.0 · 第九章：输出组装 + 第十章：终止判定。

两件事：
1. `check_outputs`：对最终答复做“必需要素”核对（表9-1），缺什么就明确记 partial/failed，
   不因为代码跑通就宣布完成（对应 L1—L4 四级成功标准）；
2. `build_declarations`：把默认参数、数据处理、前提满足情况、相关/因果边界、样本限制
   组织成**可核对的声明清单**（9.5），附在运行记录与最终说明里；
3. `terminate`：按第十章生成异常终止说明（已完成步骤、停止环节、错误类别、证据、建议），
   禁止编造“部分结果”。
"""

from __future__ import annotations

import re
from typing import Any

from app.services.rules_v2 import loader

STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_PARTIAL = "partial"
STATUS_UNVERIFIABLE = "unverifiable"

CAUSAL_METHODS = {"iv", "panel", "policy", "event"}


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    low = (text or "").lower()
    return any(w.lower() in low for w in words)


def _metric_keys(payload: dict | None) -> set[str]:
    out: set[str] = set()
    if not isinstance(payload, dict):
        return out
    for key, value in payload.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out.add(str(key).lower())
        elif isinstance(value, dict):
            for k2, v2 in value.items():
                if isinstance(v2, (int, float)) and not isinstance(v2, bool):
                    out.add(str(k2).lower())
    return out


def _element_check(element: str, *, payload: dict | None, conclusion: str, stdout: str, code: str) -> tuple[str, str]:
    """把一个“必需要素”映射成可核对的证据。返回 (status, actual)。"""
    text = f"{conclusion}\n{stdout}"
    keys = _metric_keys(payload)
    el = element

    if any(k in el for k in ("概念界定", "机制说明", "区别", "解读", "经济解释", "注意事项", "理由")):
        if len((conclusion or "").strip()) >= 20:
            return STATUS_PASSED, "结论文本已给出"
        return STATUS_PARTIAL, "结论过短或为空"
    if "公式" in el or "推导" in el:
        ok = _has_any(text, ("=", "公式", "推导", "f(", "β", "sigma", "σ"))
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已出现公式/推导" if ok else "未发现公式或推导步骤")
    if "数值结果" in el or "指标数值" in el:
        # VAR/GARCH 的键名常带序列名（std_stock_ret、adf_p_stock、f_stat_bond_to_stock），
        # 旧逻辑只认完全等于 mean/std/beta 的键，Q028 因此被误判“没有数值指标”。
        base = {"mean", "std", "beta", "alpha", "r2", "car", "var", "sharpe", "adf_p", "p_value"}
        ok = bool(keys & base) or any(
            k.startswith(("mean_", "std_", "beta_", "alpha_", "r2_", "adf_p_", "p_", "f_stat", "corr_"))
            for k in keys
        )
        return (STATUS_PASSED if ok else STATUS_PARTIAL), (f"上报指标 {len(keys)} 个" if ok else "没有可核对的数值指标")
    if "样本量" in el:
        ok = bool(keys & {"sample_size", "nobs", "n_obs", "n"}) or _has_any(text, ("样本量", "observations", "N ="))
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已报告样本量" if ok else "未报告样本量")
    if "描述统计表" in el:
        ok = _has_any(text, ("mean", "均值", "std", "标准差", "median", "中位数"))
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已输出描述统计" if ok else "未发现描述统计输出")
    if "回归表" in el or "系数" in el:
        # ADF/单位根题没有回归表：这是“检验表”，不能拿回归表要素判 partial。
        if _has_any(text, ("adf", "单位根", "平稳性检验")) and not _has_any(
            code, ("OLS(", "PanelOLS", "IV2SLS", "smf.", "VAR(")
        ):
            return STATUS_PASSED, "本题为平稳性检验，ADF 结果已输出"
        ok = bool(keys & {"beta", "alpha", "coef", "coefficient"}) or _has_any(
            text, ("coef", "系数", "std err", "标准误", "Observations", "R-squared", "R²")
        )
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已输出系数/回归结果" if ok else "未发现回归表要素")
    if "p 值" in el or "检验统计量" in el:
        ok = any(k.startswith("p_") or k.endswith("_p") or k in {"pvalue", "p_value"} for k in keys) or _has_any(
            text, ("p 值", "p-value", "pvalue", "t 统计量", "F 统计量")
        )
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已报告检验统计量/p 值" if ok else "未发现检验结果")
    if "模型设定" in el or "估计方法" in el:
        ok = _has_any(
            code,
            ("OLS(", "PanelOLS", "IV2SLS", "arch_model", "ARIMA", "VAR(", "Logit", "Probit", "Tobit", "PCA(", "smf."),
        ) or _has_any(conclusion, ("模型", "估计", "回归"))
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("代码/结论体现了估计方法" if ok else "未体现估计方法")
    if "诊断" in el:
        # 基础模型诊断（R²/F/p/标准误/残差）与专项检验（VIF/Hausman/ADF/ARCH/KMO/DW/稳健）都算
        ok = _has_any(
            text,
            ("vif", "hausman", "adf", "arch", "kmo", "ljung", "dw", "残差", "稳健",
             "r2", "r²", "调整r", "f统计", "f_stat", "f 统计", "p值", "p 值",
             "标准误", "jb", "jarque", "shapiro", "breusch", "white", "自相关", "异方差"),
        )
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已输出诊断结果" if ok else "未发现诊断输出")
    if "清洗前后" in el or "质量报告" in el or "处理动作" in el:
        ok = _has_any(text, ("缺失", "去重", "缩尾", "winsor", "清洗", "剔除", "样本量从"))
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已说明数据处理" if ok else "未说明数据处理动作")
    if "口径" in el or "参数" in el:
        ok = _has_any(text, ("口径", "ddof", "窗口", "置信", "阶数", "参数", "年化", "标准误", "缩尾", "匹配", "5%"))
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已说明口径/参数" if ok else "未说明口径与参数")
    if "回测" in el or "合理性" in el:
        ok = _has_any(text, ("回测", "失败率", "backtest", "合理性", "稳健", "稳定", "低估", "局限",
                             "偏误", "不等于", "厚尾", "收敛", "杠杆", "吸收", "宜改用"))
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已给合理性/回测说明" if ok else "未给合理性说明")
    if "对照" in el:
        ok = _has_any(text, ("课程", "理论", "框架", "文献", "对照", "比较", "garch", "gjr"))
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已与课程框架对照" if ok else "未与课程框架对照")
    if "子任务" in el:
        ok = len(text.strip()) >= 40
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("已按子任务组织" if ok else "内容不足")
    if "结论" in el:
        ok = len((conclusion or "").strip()) >= 20
        return (STATUS_PASSED if ok else STATUS_PARTIAL), ("结论已给出" if ok else "结论过短或为空")
    return STATUS_UNVERIFIABLE, "该要素没有自动核对规则"


def check_outputs(
    *,
    required: list[str],
    payload: dict | None,
    conclusion: str,
    stdout: str,
    code: str,
) -> list[dict]:
    checks: list[dict] = []
    for element in required or []:
        status, actual = _element_check(
            element, payload=payload, conclusion=conclusion, stdout=stdout, code=code
        )
        checks.append(
            {
                "id": f"output_{len(checks) + 1}",
                "name": f"输出要素：{element}",
                "status": status,
                "expected": f"按表9-1 必须输出：{element}",
                "actual": actual,
                "message": "" if status == STATUS_PASSED else "必需要素未完整给出，按第九章不得宣布完成",
                "rule": "9.2",
                "severity": "soft",
            }
        )
    return checks


def build_declarations(assessment: Any, data_quality: Any = None, checks: list[dict] | None = None) -> list[str]:
    """生成 9.5 要求的声明清单（只写本次真实采用/真实发现的内容）。"""
    lines: list[str] = []
    plan = getattr(assessment, "plan", None)
    profile = getattr(assessment, "profile", None)
    if plan is not None:
        for item in plan.params:
            lines.append(f"默认参数：{item.get('rule')}（取值：{item.get('value')}，来源：{item.get('chapter')}）")
    if data_quality is not None:
        counts = data_quality.counts() if hasattr(data_quality, "counts") else {}
        if counts:
            lines.append(
                f"数据处理：自动留痕 {counts.get('auto', 0)} 项、需声明 {counts.get('explain', 0)} 项、"
                f"需停止 {counts.get('stop', 0)} 项（详见数据质量报告）"
            )
        for f in getattr(data_quality, "files", []) or []:
            if getattr(f, "winsor_plan", None):
                cols = "、".join(item["column"] for item in f.winsor_plan[:5])
                lines.append(f"缩尾计划：{f.name} 对 {cols} 按上下 1% 缩尾（脚本执行后需报告影响观测数）")
    if profile is not None and plan is not None:
        for m in plan.methods:
            if m.prereq_status == "unmet":
                lines.append(f"前提未满足：{m.label}——{m.prereq_note}")
            elif m.prereq_status == "unverified" and m.prereq_note:
                lines.append(f"前提待核对：{m.label}——{m.prereq_note}")
        if set(profile.methods) & CAUSAL_METHODS:
            lines.append("相关与因果：只有识别策略（工具变量/固定效应/平行趋势等）成立时才能作因果表述，否则只作相关分析")
        if profile.has_data_files:
            lines.append("样本范围：结论只适用于本次上传数据的样本区间与字段口径")
    failed = [c for c in (checks or []) if c.get("status") in {STATUS_FAILED, STATUS_PARTIAL}]
    for c in failed[:5]:
        lines.append(f"核对提示：{c.get('name')}——{c.get('actual')}")
    # 去重并限制长度，避免刷屏
    out: list[str] = []
    for line in lines:
        text = str(line).strip()
        if text and text not in out:
            out.append(text[:300])
    return out[:14]


def terminate(
    *,
    reason_code: str,
    evidence: str = "",
    completed_steps: list[str] | None = None,
    suggestions: str = "",
) -> dict:
    """按第十章生成异常终止说明（结构化 + 一段可读文字）。"""
    conf = loader.termination()
    abnormal = {item.get("code"): item for item in conf.get("abnormal", [])}
    item = abnormal.get(reason_code) or {
        "code": reason_code,
        "label": reason_code or "异常终止",
        "evidence": "",
    }
    steps = [s for s in (completed_steps or []) if s]
    advice = suggestions or "按第十章要求补充缺失信息或调整方法前提后重新提交"
    parts = [
        f"异常终止（{item.get('label')}）",
        "已完成步骤：" + ("、".join(steps) if steps else "无（在开始执行前即终止）"),
        f"停止环节：{item.get('label')}",
        f"证据：{evidence or item.get('evidence') or '见执行日志'}",
        "后续建议：" + advice,
    ]
    text = "｜".join(parts)
    return {
        "code": str(item.get("code") or reason_code),
        "label": str(item.get("label") or ""),
        "text": text,
        "completed_steps": steps,
        "evidence": evidence or str(item.get("evidence") or ""),
        "suggestions": advice,
        "required_items": list(conf.get("required_items") or []),
    }
