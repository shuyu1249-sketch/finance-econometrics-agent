"""规则 V2.0 · 第七章 7.4/7.5 + 第八章 8.3：代码规则核对与结果机器核对。

分两层，都在**真实执行之后**（代码层在生成后即可静态核对）：
1. `check_code`：第七章代码生成五规则 —— 库白名单、禁联网、禁硬编码结果、随机种子、
   matplotlib 后端、引用的文件名必须是本次真实提供的文件；
2. `check_result`：7.5 机器核对四类（量域 / 符号 / 内部一致性 / 量级明显越界）
   + 8.3 课程特定检查（GARCH α+β、面板聚类、PCA 累计贡献、事件研究 CAR=ΣAR 等）。

原则：只用数学上必然成立的条件，不臆造“beta 应该在 0.5~2”这类区间；
无法判断时返回 unverifiable，绝不冒充通过。
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

from app.services.rules_v2 import loader

STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_PARTIAL = "partial"
STATUS_UNVERIFIABLE = "unverifiable"

_NETWORK_LIBS = {"requests", "urllib", "urllib3", "httpx", "socket", "aiohttp", "ftplib", "telnetlib"}


def _check(
    key: str,
    name: str,
    status: str,
    *,
    expected: str = "",
    actual: str = "",
    message: str = "",
    rule: str = "7.5",
    severity: str = "soft",
) -> dict:
    return {
        "id": key,
        "name": name,
        "status": status,
        "expected": expected,
        "actual": actual,
        "message": message,
        "rule": rule,
        "severity": severity,
    }


# --------------------------------------------------------------------------
# 代码层（第七章）
# --------------------------------------------------------------------------
def _import_roots(tree: ast.AST) -> list[str]:
    roots: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                roots.append(node.module.split(".")[0])
    return sorted(set(r.lower() for r in roots if r))


def _hardcoded_result(tree: ast.AST) -> tuple[bool, str]:
    """检测 print("RESULT_JSON: " + json.dumps({字面量字典})) 这类硬编码结果。"""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_dumps = (isinstance(func, ast.Attribute) and func.attr == "dumps") or (
            isinstance(func, ast.Name) and func.id == "dumps"
        )
        if not is_dumps or not node.args:
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Dict) and arg.keys:
            values = [v for v in arg.values if v is not None]
            literal = all(
                isinstance(v, (ast.Constant, ast.Num, ast.Str)) or
                (isinstance(v, (ast.List, ast.Tuple)) and all(
                    isinstance(x, (ast.Constant, ast.Num, ast.Str)) for x in v.elts
                ))
                for v in values
            )
            if literal and values:
                return True, ast.unparse(arg)[:200]
    return False, ""


def check_code(code: str, data_names: list[str] | None = None) -> list[dict]:
    """静态核对生成的 Python 代码（不执行）。语法错时只返回一条 failed，避免噪音。"""
    code = code or ""
    checks: list[dict] = []
    if not code.strip():
        return [_check("code_empty", "代码非空", STATUS_FAILED, expected="有可执行代码", actual="空", severity="hard")]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [
            _check(
                "code_syntax", "代码可解析", STATUS_FAILED,
                expected="Python 语法正确", actual=f"第 {exc.lineno} 行：{exc.msg}",
                message="语法错误属于表8-1 第 1 类，必须修正后重跑", rule="8.1", severity="hard",
            )
        ]

    allowed = loader.allowed_imports()
    roots = _import_roots(tree)
    illegal = [r for r in roots if r not in allowed]
    network = [r for r in roots if r in _NETWORK_LIBS]
    if network:
        checks.append(
            _check(
                "code_network", "禁止联网", STATUS_FAILED,
                expected="不导入联网库", actual="、".join(network),
                message="执行环境禁止联网，联网代码一律不通过", rule="7.2", severity="hard",
            )
        )
    if illegal:
        checks.append(
            _check(
                "code_libs", "库白名单（表7-1）", STATUS_FAILED,
                expected="只用课程允许的库", actual="、".join(illegal),
                message="使用未允许的库会导致执行环境缺包或违反课程口径", rule="7.2", severity="hard",
            )
        )
    else:
        checks.append(
            _check("code_libs", "库白名单（表7-1）", STATUS_PASSED, expected="只用课程允许的库",
                   actual="、".join(roots) or "无 import", rule="7.2")
        )

    hard, snippet = _hardcoded_result(tree)
    checks.append(
        _check(
            "code_hardcoded", "禁止硬编码结果", STATUS_FAILED if hard else STATUS_PASSED,
            expected="RESULT_JSON 的数值来自变量（真实计算）",
            actual=snippet or "未发现字面量结果",
            message="把数字直接写进 RESULT_JSON 属于编造结果" if hard else "",
            rule="7.1", severity="hard" if hard else "soft",
        )
    )

    uses_random = bool(re.search(r"\brandom\.|\bnp\.random\.|\bnumpy\.random\.", code))
    has_seed = bool(re.search(r"seed\s*[\(=]", code))
    if uses_random:
        checks.append(
            _check(
                "code_seed", "可复现（随机种子）", STATUS_PASSED if has_seed else STATUS_PARTIAL,
                expected="抽样/模拟设置 seed", actual="已设置" if has_seed else "未发现 seed",
                message="" if has_seed else "涉及随机过程但未固定种子，结果不可复现", rule="7.2",
            )
        )

    if re.search(r"\bmatplotlib\b", code):
        agg = bool(re.search(r"matplotlib\.use\(\s*['\"]Agg['\"]\s*\)", code))
        checks.append(
            _check(
                "code_mpl", "matplotlib 后端", STATUS_PASSED if agg else STATUS_PARTIAL,
                expected="先 matplotlib.use(\"Agg\")", actual="已设置" if agg else "未设置",
                message="" if agg else "无显示环境下未设置 Agg 可能导致保存图片失败", rule="7.2",
            )
        )

    names = {str(n).lower() for n in (data_names or []) if str(n).strip()}
    if names:
        def _file_token(text: str) -> str:
            """从引号内文本提取文件名。

            模型常把文件名写进提示语：`print("已保存...: momentum.csv")`。
            旧正则把整段提示语当成文件名，误判成“读取了未提供的文件”。
            """
            text = re.split(r"[:：]", str(text))[-1].strip()
            text = text.replace("\\", "/").split("/")[-1]
            return text.lower()

        referenced = {
            _file_token(m.group(1))
            for m in re.finditer(r"[\"']([^\"']+\.(?:csv|xlsx|xls|dta|json|txt))[\"']", code)
        }
        # 代码自己写出的中间文件/图表再被读取，不算“读取了未提供的文件”。
        written = {
            _file_token(m.group(1))
            for m in re.finditer(
                r"(?:to_csv|to_excel|to_json|savefig|open)\(\s*[\"']([^\"']+\.(?:csv|xlsx|xls|dta|json|txt|png|pdf))[\"']",
                code,
            )
        }
        unknown = sorted(referenced - names - written)
        checks.append(
            _check(
                "code_files", "只读取本次提供的文件",
                STATUS_PARTIAL if unknown else STATUS_PASSED,
                expected="文件名必须与本次提供的一致", actual="、".join(unknown) or "一致",
                message=f"代码引用了未提供的文件：{'、'.join(unknown)}" if unknown else "", rule="7.2",
            )
        )
    return checks


# --------------------------------------------------------------------------
# 结果层（7.5 + 8.3）
# --------------------------------------------------------------------------
def _numbers(payload: Any) -> dict[str, float]:
    """把 RESULT_JSON 里的数值摊平（顶层 + metrics + results + statistics）。"""
    out: dict[str, float] = {}
    if not isinstance(payload, dict):
        return out

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                name = f"{prefix}{str(key).lower()}"
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    out[name] = float(value)
                elif isinstance(value, dict):
                    walk(value, f"{name}.")
        elif isinstance(obj, (list, tuple)):
            vals = [float(v) for v in obj if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if vals:
                out[f"{name}_sum"] = float(sum(vals))

    walk(payload)
    for key in ("metrics", "results", "statistics", "stats"):
        if isinstance(payload.get(key), dict):
            walk(payload[key])
    return out


def _get(nums: dict[str, float], *keys: str) -> float | None:
    for key in keys:
        for name, value in nums.items():
            if name == key or name.endswith("." + key):
                return value
    return None


def _is_key(name: str, prefixes: tuple[str, ...]) -> bool:
    low = name.split(".")[-1]
    return any(low == p or low.startswith(p) for p in prefixes)


def _rounding_rel(value: float) -> float:
    """上报数值的十进制舍入相对不确定度（0.0012 → 0.5e-4/0.0012 ≈ 4.2%）。"""
    if value == 0 or not math.isfinite(value):
        return 0.0
    text = repr(float(value))
    if "e" in text or "E" in text or "." not in text:
        return 0.0
    decimals = len(text.split(".")[1])
    return (0.5 * 10 ** (-decimals)) / abs(value) if decimals > 0 else 0.0


def _domain_checks(nums: dict[str, float]) -> list[dict]:
    checks: list[dict] = []
    bad: list[str] = []
    neg: list[str] = []
    for name, value in nums.items():
        if not math.isfinite(value):
            bad.append(f"{name}={value}")
            continue
        low = name.split(".")[-1]
        if low in {"alpha", "beta", "coef", "coefficient"} or low.startswith(("coef_", "beta_", "alpha_")):
            continue
        # 面板模型的 overall/within/between R² 可以为负（linearmodels 口径），
        # 题目明确允许；不能按“有截距 OLS 的 [0,1]”硬卡。
        r2_like = "r2" in low or "r_squared" in low or low in {"rsq", "adj_r2"}
        # 调整 R² 可以为负；它不受有截距 OLS 的 [0,1] 约束。
        adj_r2 = "adj" in low or "调整" in name
        panel_r2 = bool(re.search(r"overall|within|between|pooled|(?:^|_)fe(?:_|$)|(?:^|_)re(?:_|$)", low))
        if r2_like and not adj_r2 and not panel_r2 and not (0 <= value <= 1):
            bad.append(f"{name}={value}（R² 应在 [0,1]）")
        if (low.startswith("p_") or low.endswith("_p") or low in {"pvalue", "p_value", "pval"}) and not (
            0 <= value <= 1
        ) and not re.match(r"^(arima|ar|ma|arma|var|lag|diff|best|order)_[pdq]$", low) and not low.endswith("_order"):
            bad.append(f"{name}={value}（p 值应在 [0,1]）")
        if low in {"corr", "correlation", "rho"} or low.startswith("corr_") or low.endswith("_corr"):
            if not (-1 <= value <= 1):
                bad.append(f"{name}={value}（相关系数应在 [-1,1]）")
        if low in {"cum_var", "cumulative_variance", "explained_variance", "prop_var"} and not (0 <= value <= 1):
            bad.append(f"{name}={value}（累计方差贡献应在 [0,1]）")
        # AIC/BIC/对数似然可以为负（VAR/GARCH 很常见），不能套“方差必须为正”。
        if any(tag in low for tag in ("aic", "bic", "loglik", "log_lik", "llf")):
            continue
        # 偏度/峰度本来就可以为负（Q030 的 std_resid_skew=-0.377），
        # 不能因为键名以 std_ 开头就当成“标准差/方差为负”。
        # 变化率/差值/溢价/收益本身就是有符号量（std_change_pct、mean_diff），
        # 也不能因为含 std_/var_ 前缀就要求非负。
        if any(tag in low for tag in ("skew", "kurt", "kurtosis", "change", "diff",
                                      "growth", "pct", "return", "premium", "spread", "gap")):
            continue
        if _is_key(name, ("std", "se", "var", "variance", "sigma", "vol", "volatility")) and value < 0:
            neg.append(f"{name}={value}")
        if _is_key(name, ("sample_size", "nobs", "n_obs", "count")) and value <= 0:
            neg.append(f"{name}={value}（样本量必须为正）")

    if bad:
        checks.append(
            _check("result_domain", "量域核对（7.5）", STATUS_FAILED,
                   expected="R²/p/相关系数/贡献率落在数学允许区间", actual="；".join(bad[:4]),
                   message="存在超出数学允许范围的数值，属于表8-1『违反统计逻辑』", rule="7.5", severity="hard")
        )
    elif neg:
        checks.append(
            _check("result_domain", "量域核对（7.5）", STATUS_FAILED,
                   expected="方差/标准误/样本量为正", actual="；".join(neg[:4]),
                   message="方差类指标为负通常是公式实现错误", rule="7.5", severity="hard")
        )
    else:
        checks.append(
            _check("result_domain", "量域核对（7.5）", STATUS_PASSED,
                   expected="量域约束成立", actual=f"检查 {len(nums)} 个数值", rule="7.5")
        )
    return checks


def _consistency_checks(nums: dict[str, float], code: str) -> list[dict]:
    checks: list[dict] = []
    pairs = (("beta", "se_beta", "t_beta"), ("alpha", "se_alpha", "t_alpha"))
    problems: list[str] = []
    verified = 0
    for coef_key, se_key, t_key in pairs:
        coef, se, t = _get(nums, coef_key), _get(nums, se_key), _get(nums, t_key)
        if coef is None or se is None or t is None or se == 0:
            continue
        verified += 1
        expect = coef / se
        diff = abs(expect - t)
        # 上报值常只保留 4 位小数，舍入误差本身就可能到几个百分点（如 alpha=0.0012），
        # 容差按上报精度放宽，避免把正常的四舍五入误判成“t 与标准误不一致”。
        round_rel = _rounding_rel(coef) + _rounding_rel(se) + _rounding_rel(t)
        tol_rel = max(0.05, round_rel * 1.2)
        if diff > max(tol_rel * max(abs(expect), abs(t)), 0.02):
            problems.append(f"{coef_key}/se={expect:.4f} 与上报 t={t:.4f} 不一致")
    if problems:
        checks.append(
            _check("result_t", "内部一致性：t = 系数/标准误", STATUS_FAILED,
                   expected="t 与系数、标准误自洽", actual="；".join(problems),
                   message="t 值来源不明或标准误类型不一致，需回到中间结果核对", rule="7.5", severity="hard")
        )
    elif verified:
        checks.append(
            _check("result_t", "内部一致性：t = 系数/标准误", STATUS_PASSED,
                   expected="t 与系数、标准误自洽", actual=f"核对 {verified} 组", rule="7.5")
        )
    # 没有同时上报系数/标准误/t 时不产生该项：
    # 缺证据不等于校验不通过，避免把“没报标准误”误判成任务部分完成。
    lr = _get(nums, "lr_stat", "lr", "lr_test")
    if lr is not None and lr < 0:
        checks.append(
            _check(
                "result_lr", "似然比检验统计量非负（8.3）", STATUS_FAILED,
                expected="LR≥0", actual=f"LR={lr}",
                message="LR 为负通常是把无约束/约束模型的对数似然顺序写反，或删失似然实现错误",
                rule="8.3", severity="hard",
            )
        )
    return checks


def _method_checks(nums: dict[str, float], method_keys: set[str], code: str) -> list[dict]:
    checks: list[dict] = []

    if "volatility" in method_keys:
        a, b = _get(nums, "garch_alpha", "alpha_garch"), _get(nums, "garch_beta", "beta_garch")
        # 很多代码把 GARCH 的 α/β 直接写成 alpha/beta（同时报 omega）；
        # 在波动率模型里这组值就是 GARCH 参数，不能因为键名没写 garch_ 就判“未上报”。
        if a is None and "omega" in nums:
            a = _get(nums, "alpha")
        if b is None and "omega" in nums:
            b = _get(nums, "beta")
        omega = _get(nums, "omega", "garch_omega")
        if omega is not None and omega <= 0:
            checks.append(
                _check(
                    "garch_omega", "GARCH ω 为正（8.3）", STATUS_FAILED,
                    expected="ω>0", actual=f"ω={omega}",
                    message="ω 非正，条件方差可能为负或模型未收敛", rule="8.3", severity="hard",
                )
            )
        if a is not None and b is not None:
            ok = a >= 0 and b >= 0 and (a + b) < 1
            checks.append(
                _check(
                    "garch_stationary", "GARCH 平稳性与非负约束（8.3）",
                    STATUS_PASSED if ok else STATUS_FAILED,
                    expected="α≥0、β≥0、α+β<1", actual=f"α={a:.4f}、β={b:.4f}、α+β={a + b:.4f}",
                    message="" if ok else "α+β≥1 或参数为负，方差不平稳，波动率模型不可用",
                    rule="8.3", severity="hard" if not ok else "soft",
                )
            )
        else:
            checks.append(
                _check("garch_stationary", "GARCH 平稳性与非负约束（8.3）", STATUS_UNVERIFIABLE,
                       expected="α+β<1", actual="未上报 garch_alpha/garch_beta", rule="8.3")
            )
        v95, v99 = _get(nums, "var_95", "var_0.95"), _get(nums, "var_99", "var_0.99")
        if v95 is not None and v99 is not None:
            ok = abs(v99) >= abs(v95)
            checks.append(
                _check("var_monotonic", "VaR 置信水平单调性（8.3）", STATUS_PASSED if ok else STATUS_FAILED,
                       expected="99% VaR 的损失不小于 95% VaR", actual=f"VaR95={v95}、VaR99={v99}",
                       message="" if ok else "分位数方向颠倒，通常是分位点取反", rule="8.3",
                       severity="hard" if not ok else "soft")
            )

    if "pca" in method_keys:
        cum = _get(nums, "cum_var", "cumulative_variance", "explained_variance")
        if cum is not None:
            ok = cum >= 0.8
            checks.append(
                _check("pca_cum", "PCA 累计贡献（8.3）", STATUS_PASSED if ok else STATUS_PARTIAL,
                       expected="累计贡献≥80%（且特征值>1）", actual=f"{cum:.2%}",
                       message="" if ok else "累计贡献不足 80%，需说明保留主成分个数或改用其他降维方式",
                       rule="8.3")
            )
        kmo = _get(nums, "kmo")
        if kmo is not None and kmo < 0.5:
            checks.append(
                _check("pca_kmo", "KMO 适用性（8.3）", STATUS_FAILED,
                       expected="KMO≥0.5", actual=f"KMO={kmo:.3f}",
                       message="KMO<0.5 不得强行做因子分析/PCA", rule="8.3", severity="hard")
            )

    if "event" in method_keys:
        car = _get(nums, "car", "car_0_10", "cumulative_abnormal_return")
        ar_sum = _get(nums, "ar.sum", "ar_sum", "sum_ar")
        if car is not None and ar_sum is not None:
            tol = max(abs(car) * 0.01, 1e-6)
            ok = abs(car - ar_sum) <= tol
            checks.append(
                _check("car_sum", "CAR = ΣAR（8.3）", STATUS_PASSED if ok else STATUS_FAILED,
                       expected="累计异常收益等于窗口内 AR 之和", actual=f"CAR={car}、ΣAR={ar_sum}",
                       message="" if ok else "CAR 与 AR 之和不一致，需核对窗口是否对齐", rule="8.3",
                       severity="hard" if not ok else "soft")
            )

    if "panel" in method_keys:
        clustered = bool(re.search(r"cluster|聚类|entity_effects\s*=\s*True|cov_type", code or ""))
        checks.append(
            _check("panel_cluster", "面板标准误至少个体层聚类（8.3）",
                   STATUS_PASSED if clustered else STATUS_PARTIAL,
                   expected="代码中体现聚类标准误", actual="已体现" if clustered else "未在代码中找到聚类设置",
                   message="" if clustered else "面板模型未聚类会让标准误偏小、显著性被高估", rule="8.3")
        )

    # policy 同时覆盖 DID 和 PSM；PSM 不需要平行趋势，只有代码里真的用了 DID 才检查。
    if "policy" in method_keys and re.search(r"\bdid\b|双重差分|parallel|平行趋势|pre_trend", code or "", flags=re.IGNORECASE):
        has_parallel = bool(re.search(r"parallel|平行趋势|pre_trend", code or "", flags=re.IGNORECASE))
        checks.append(
            _check("did_parallel", "DID 平行趋势检验（8.3）", STATUS_PASSED if has_parallel else STATUS_PARTIAL,
                   expected="DID 前做平行趋势检验", actual="已做" if has_parallel else "未发现平行趋势检验",
                   message="" if has_parallel else "未检验平行趋势就不能把 DID 系数解释为政策效应", rule="8.3")
        )
    return checks


def check_result(
    payload: Any,
    *,
    stdout: str = "",
    code: str = "",
    method_keys: list[str] | None = None,
) -> list[dict]:
    """对一次真实执行的结果做机器核对（7.5 + 8.3）。"""
    methods = set(method_keys or [])
    if not isinstance(payload, dict):
        # 没有 RESULT_JSON 时，仍尝试从 stdout 里抓明显非有限值
        if re.search(r"\b(nan|inf)\b", (stdout or "").lower()):
            return [
                _check("result_nan", "结果非 NaN/Inf", STATUS_FAILED,
                       expected="结果均为有限数值", actual="stdout 中出现 nan/inf",
                       message="结果出现 NaN/Inf，需按表8-1 定位除零/对数取负/溢出", rule="7.5", severity="hard")
            ]
        return [
            _check("result_json", "机器可读结果", STATUS_UNVERIFIABLE,
                   expected="输出 RESULT_JSON 行", actual="没有 RESULT_JSON",
                   message="没有结构化结果，规则核对只能等下一次执行", rule="7.4")
        ]

    nums = _numbers(payload)
    inf_bad = [n for n, v in nums.items() if not math.isfinite(v)]
    checks: list[dict] = []
    if inf_bad:
        checks.append(
            _check("result_nan", "结果非 NaN/Inf", STATUS_FAILED,
                   expected="结果均为有限数值", actual="、".join(inf_bad[:5]),
                   message="结果出现 NaN/Inf，属于表8-1 第 8 类错误", rule="7.5", severity="hard")
        )
    else:
        checks.append(
            _check("result_nan", "结果非 NaN/Inf", STATUS_PASSED,
                   expected="结果均为有限数值", actual=f"{len(nums)} 个数值", rule="7.5")
        )

    checks.extend(_domain_checks(nums))
    checks.extend(_consistency_checks(nums, code))
    checks.extend(_method_checks(nums, methods, code))
    return checks


def check_all(
    code: str,
    payload: Any,
    *,
    stdout: str = "",
    method_keys: list[str] | None = None,
    data_names: list[str] | None = None,
) -> list[dict]:
    return check_code(code, data_names) + check_result(
        payload, stdout=stdout, code=code, method_keys=method_keys
    )


def parse_result_json(stdout: str) -> dict | None:
    """取最后一条 RESULT_JSON（与 A10/A12 同一口径）。"""
    for line in reversed((stdout or "").replace("\r\n", "\n").splitlines()):
        stripped = line.strip()
        if stripped.startswith("RESULT_JSON:"):
            try:
                return json.loads(stripped[len("RESULT_JSON:"):].strip())
            except json.JSONDecodeError:
                return None
    return None


def summarize(checks: list[dict]) -> dict:
    counts = {STATUS_PASSED: 0, STATUS_FAILED: 0, STATUS_PARTIAL: 0, STATUS_UNVERIFIABLE: 0}
    for item in checks or []:
        status = str(item.get("status") or "")
        counts[status] = counts.get(status, 0) + 1
    hard_failed = [c for c in checks or [] if c.get("status") == STATUS_FAILED and c.get("severity") == "hard"]
    return {
        "counts": counts,
        "hard_failed": [str(c.get("name") or c.get("id")) for c in hard_failed],
        "passed": counts[STATUS_PASSED],
        "failed": counts[STATUS_FAILED],
        "partial": counts[STATUS_PARTIAL],
        "unverifiable": counts[STATUS_UNVERIFIABLE],
        "ok": not hard_failed,
    }
