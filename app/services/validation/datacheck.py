"""A12 任务要求落地检查 + 代码/数据一致性检查。

- requirement 类：题目要求的方法有没有在代码里落地、结论有没有给出、题目是否有歧义；
- data 类：最终代码是否真的读本次数据、样本区间是否符合、有没有伪造数据/把缺失填 0、
  上报样本量是否超过真实观测数。
"""

from __future__ import annotations

import re
from datetime import datetime

from app.services.validation import rules
from app.services.validation.dataset import DatasetBundle
from app.services.validation.metrics import MetricsBundle
from app.services.validation.models import (
    CAT_DATA,
    CAT_REQUIREMENT,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PASSED,
    STATUS_UNVERIFIABLE,
    Check,
)
from app.services.validation.requirements import RequirementSet

GENERIC_REGRESSION = (
    r"sm\.OLS", r"OLS\(", r"lstsq", r"polyfit", r"linregress", r"PanelOLS", r"\.fit\(",
)


def _hit(patterns, text: str) -> str:
    text = rules.normalize(text or "")
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return m.group(0)
    return ""


def check_requirements(
    reqs: RequirementSet,
    bundle: DatasetBundle,
    code: str,
    metrics_bundle: MetricsBundle,
) -> list[Check]:
    checks: list[Check] = []

    # 1) 题目可解析
    if not reqs.has_content:
        checks.append(
            Check(
                category=CAT_REQUIREMENT,
                name="题目可用",
                status=STATUS_FAILED,
                expected="有文本题目或题目文件正文",
                actual="两者都没有",
                message="没有题目就无法判断任务要求是否完成",
            )
        )
        return checks
    checks.append(
        Check(
            category=CAT_REQUIREMENT,
            name="题目可用",
            status=STATUS_PASSED,
            expected="有文本题目或题目文件正文",
            actual=f"题目来源：{'文本 + 文件' if reqs.text and reqs.doc else ('题目文件' if reqs.doc else '文本')}"
                   f"（{len(reqs.combined_text)} 字）",
            evidence=(reqs.combined_text[:120] + "…") if len(reqs.combined_text) > 120 else reqs.combined_text,
        )
    )

    # 2) 方法是否落地
    if reqs.families:
        for fam in reqs.families:
            hit = _hit(fam.code_evidence, code)
            if hit:
                checks.append(
                    Check(
                        category=CAT_REQUIREMENT,
                        name=f"方法落地：{fam.label}",
                        status=STATUS_PASSED,
                        expected=f"代码里有 {fam.label} 的实现痕迹",
                        actual=f"匹配到 `{hit}`",
                        evidence="按代码静态检查，不执行模型代码",
                    )
                )
            else:
                generic = _hit(GENERIC_REGRESSION, code)
                status = STATUS_PARTIAL if generic else STATUS_FAILED
                checks.append(
                    Check(
                        category=CAT_REQUIREMENT,
                        name=f"方法落地：{fam.label}",
                        status=status,
                        expected=f"代码里有 {fam.label} 的实现痕迹（{'、'.join(fam.code_evidence[:3])}…）",
                        actual=(
                            f"没有匹配到该模型的专用调用，但有通用估计调用 `{generic}`"
                            if generic
                            else "代码里找不到任何回归/模型估计调用"
                        ),
                        message="题目要求的方法没有明确的实现证据" if not generic else
                                "方法可能用了别的实现方式，需要人工确认",
                        fatal=not generic,
                    )
                )
    else:
        checks.append(
            Check(
                category=CAT_REQUIREMENT,
                name="方法识别",
                status=STATUS_UNVERIFIABLE,
                expected="题目里写明模型/方法（如 CAPM、Fama-French、面板、GARCH）",
                actual="题目没有点明具体方法，A12 不擅自假定",
                message="方法要求无法确认，只能检查数据与指标",
                fatal=False,
            )
        )

    # 3) 结论说明
    if reqs.wants_conclusion:
        conclusion = (metrics_bundle.conclusion or "").strip()
        text_out = (metrics_bundle.stdout_text or "").strip()
        long_text = len([ln for ln in text_out.splitlines() if len(ln.strip()) > 30])
        if conclusion:
            checks.append(
                Check(
                    category=CAT_REQUIREMENT,
                    name="结论说明",
                    status=STATUS_PASSED,
                    expected="对回归结果给出文字说明",
                    actual=f"RESULT_JSON.conclusion 有 {len(conclusion)} 字",
                    evidence=conclusion[:160],
                )
            )
        elif long_text >= 3:
            checks.append(
                Check(
                    category=CAT_REQUIREMENT,
                    name="结论说明",
                    status=STATUS_PASSED,
                    expected="对回归结果给出文字说明",
                    actual=f"stdout 里有 {long_text} 行说明性文字（RESULT_JSON 未给 conclusion）",
                    evidence="来自 stdout",
                )
            )
        else:
            checks.append(
                Check(
                    category=CAT_REQUIREMENT,
                    name="结论说明",
                    status=STATUS_PARTIAL,
                    expected="对回归结果给出文字说明",
                    actual="没有 conclusion 字段，stdout 里也没有成段说明",
                    message="只有数值没有解释，题目要求的“说明”未完全满足",
                    fatal=False,
                )
            )

    # 4) 题目歧义
    for note in reqs.notes:
        checks.append(
            Check(
                category=CAT_REQUIREMENT,
                name=f"题目歧义：{note[:24]}",
                status=STATUS_UNVERIFIABLE,
                expected="题目要求可以唯一确定",
                actual=note,
                message="按现有题目无法唯一判定，需要人工确认",
                fatal=False,
            )
        )

    return checks


def check_data(
    reqs: RequirementSet,
    bundle: DatasetBundle,
    code: str,
    metrics_bundle: MetricsBundle,
    *,
    exec_status: str,
    exec_files: list[str],
    exit_code: int | None,
) -> list[Check]:
    checks: list[Check] = []

    # 1) 最终执行结果
    if exec_status == "success" and exit_code in (0, None):
        checks.append(
            Check(
                category=CAT_DATA,
                name="最终执行成功",
                status=STATUS_PASSED,
                expected="最终一次执行 exit_code=0",
                actual=f"status={exec_status}，exit_code={exit_code}",
            )
        )
    else:
        checks.append(
            Check(
                category=CAT_DATA,
                name="最终执行成功",
                status=STATUS_FAILED,
                expected="最终一次执行 exit_code=0",
                actual=f"status={exec_status}，exit_code={exit_code}",
                message="最终执行没有成功，结果不能作为分析结论",
            )
        )

    if not bundle.any_ok:
        checks.append(
            Check(
                category=CAT_DATA,
                name="使用本次任务数据",
                status=STATUS_UNVERIFIABLE,
                expected="能读到本次上传的数据",
                actual="；".join(bundle.errors) or "没有数据文件",
                message="数据不可读，代码与数据的一致性无法验证",
                fatal=False,
            )
        )
        return checks

    # 2) 代码是否真的读了数据
    read_hit = re.search(
        r"(read_csv|read_excel|read_stata|read_json|read_parquet|np\.loadtxt|np\.genfromtxt)\s*\(",
        code or "",
    )
    used_cols = re.findall(r"\[\s*[\"']([^\"']{1,40})[\"']\s*\]", code or "")
    column_evidence = any(bundle.find(c)[1] is not None for c in used_cols)
    if read_hit or column_evidence:
        checks.append(
            Check(
                category=CAT_DATA,
                name="使用本次任务数据",
                status=STATUS_PASSED,
                expected="代码按文件名读取本次数据并用到真实列",
                actual=(
                    f"读取调用 `{read_hit.group(1) if read_hit else ''}`"
                    + ("，并引用了真实列名" if column_evidence else "")
                ),
                evidence="执行文件清单：" + ("、".join(exec_files) if exec_files else "（无）"),
            )
        )
    else:
        checks.append(
            Check(
                category=CAT_DATA,
                name="使用本次任务数据",
                status=STATUS_FAILED,
                expected="代码读取本次上传的数据文件",
                actual="代码里没有任何读文件调用，也没有引用数据里的真实列",
                message="无法确认结果来自用户数据（可能是硬编码或凭空计算）",
            )
        )

    # 3) 样本区间
    date_range = bundle.date_range()
    if reqs.samples:
        start, end = reqs.samples[0]
        if date_range is None:
            checks.append(
                Check(
                    category=CAT_DATA,
                    name="样本区间",
                    status=STATUS_UNVERIFIABLE,
                    expected=f"数据覆盖 {start}-{end} 年",
                    actual="数据里没有可识别的时间列",
                    message="无法核对样本区间",
                    fatal=False,
                )
            )
        else:
            lo = datetime.fromtimestamp(float(date_range[0])).year
            hi = datetime.fromtimestamp(float(date_range[1])).year
            if start >= lo and end <= hi:
                # 数据范围正好就是题目要求时不需要筛选；只有数据比要求更宽才要求代码过滤。
                needs_filter = start > lo or end < hi
                filtered = bool(
                    re.search(
                        r"query\(|between|\.dt\.year|"
                        r"(?:19|20)\d{2}\s*[<>=]|[<>=]\s*(?:19|20)\d{2}|"
                        r"[<>=]=?\s*['\"](?:19|20)\d{2}(?:-\d{2})?['\"]|"
                        r"['\"](?:19|20)\d{2}(?:-\d{2})?['\"]\s*[<>=]",
                        code or "",
                    )
                )
                checks.append(
                    Check(
                        category=CAT_DATA,
                        name="样本区间",
                        status=STATUS_PASSED if (filtered or not needs_filter) else STATUS_PARTIAL,
                        expected=f"只使用 {start}-{end} 年的样本",
                        actual=f"数据覆盖 {lo}-{hi} 年" + ("，代码里有区间筛选" if filtered else "，代码里没有明显的区间筛选"),
                        message="" if (filtered or not needs_filter) else "数据覆盖范围大于题目要求，代码未见区间筛选，结果可能包含额外样本",
                        fatal=False,
                    )
                )
            else:
                checks.append(
                    Check(
                        category=CAT_DATA,
                        name="样本区间",
                        status=STATUS_FAILED,
                        expected=f"数据覆盖 {start}-{end} 年",
                        actual=f"数据只覆盖 {lo}-{hi} 年",
                        message="数据时间范围覆盖不了题目要求的样本区间",
                    )
                )

    # 4) 伪造数据 / 缺失值填充
    fake = [(pat, msg) for pat, msg in rules.FAKE_DATA_HINTS if re.search(pat, code or "")]
    if fake:
        only_random = not read_hit and not column_evidence
        checks.append(
            Check(
                category=CAT_DATA,
                name="数据来源：没有伪造",
                status=STATUS_FAILED if only_random else STATUS_PARTIAL,
                expected="计算结果来自用户上传的数据",
                actual="；".join(msg for _, msg in fake),
                message="代码里出现随机/字面量造数" + ("，且没有读取数据" if only_random else "，但同时读了数据，需人工确认用途"),
                fatal=only_random,
            )
        )
    for pat, msg in rules.FILLNA_ZERO_HINTS:
        if re.search(pat, code or ""):
            checks.append(
                Check(
                    category=CAT_DATA,
                    name="缺失值处理",
                    status=STATUS_PARTIAL,
                    expected="缺失值处理有合理依据",
                    actual=msg,
                    message="把缺失值填 0 在金融收益里常见但不总是合理，标记为需要确认",
                    fatal=False,
                )
            )
            break

    # 5) 样本量
    n = metrics_bundle.sample_size
    if n is not None:
        rows = bundle.total_rows
        if rows and n > rows:
            checks.append(
                Check(
                    category=CAT_DATA,
                    name="样本量不超真实观测",
                    status=STATUS_FAILED,
                    expected=f"样本量 ≤ 数据行数 {rows}",
                    actual=f"上报样本量 {int(n)}",
                    message="上报的样本量超过数据文件总行数，结果不可能来自这份数据",
                )
            )
        else:
            checks.append(
                Check(
                    category=CAT_DATA,
                    name="样本量不超真实观测",
                    status=STATUS_PASSED,
                    expected=f"样本量 ≤ 数据行数 {rows}",
                    actual=f"上报样本量 {int(n)}（数据 {rows} 行）",
                )
            )

    return checks
