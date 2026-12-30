"""统一的提示词模板：代码生成（A8）+ 任务完成判断（A10）。

改提示词只改这一个文件：
- SYSTEM_PROMPT 管「你是什么、绝对不能做什么」（固定不变，可缓存）；
- build_messages() 里的 user 消息管「这一次要做什么」（每次不同）。
- 决策提示词是另一套：DECISION_SYSTEM_PROMPT + build_decision_messages()，
  只让模型判断“任务是否完成”，不让它改代码、不让它给最终答案。

设计原则（对应第二阶段验收要求）：
1. 明确模型的任务是**生成 Python 代码**，不是直接给数值答案；
2. 代码只能围绕用户任务、只能使用真实上传文件的字段；
3. 严禁编造数据、硬编码结果、假设不存在的字段；
4. 信息不足时用注释说明缺什么，不得自行编造数据口径；
5. 代码要完整（读数据 → 清洗 → 估计 → 输出）；
6. 输出最后一个固定格式的 RESULT_JSON 行，便于第三阶段执行器解析指标。
"""

from __future__ import annotations

import json

from app.services import task_contract
from app.services.llm.base import ChatMessage

# 提示词版本号：改了模板就加一版，便于在 model_calls 里追溯
PROMPT_VERSION = "codegen-v6"

QUESTION_MAX = 8000
QUESTION_DOC_MAX = 4000
RULE_MAX = 1200
RULE_V2_MAX = 6000
CONTRACT_MAX = 1800
PREVIEW_ROWS = 2
MAX_PROMPT_COLUMNS = 60

# 注入给“代码生成”的规则：数据处理规范、计算要求、答题规则
# （verify「答案验证标准」属于第五阶段校验模块，不注入，省 token）
RULE_KEYS = ("data", "calc", "answer")

SYSTEM_PROMPT = """你是「金融计量分析 Agent」的 Python 代码生成器。

你唯一的任务是：根据用户的分析题目和真实数据文件的字段结构，生成一段可以直接运行的 Python 分析脚本。你不负责给出最终数值答案——数值必须由脚本在真实数据上算出来。

一、硬性要求
1. 只生成代码。代码块之外最多写 3 行说明；不要输出 Markdown 表格，不要复述题目，不要写“根据计算可得”这类没有运行依据的结论。
2. 代码必须围绕用户任务逐条完成：题目里有几个小问，就覆盖几个小问；题目要求的检验（t 检验、F 检验、Hausman 检验等）必须真的做。
3. 只能使用下面「数据文件」中列出的文件名和字段名。字段名的大小写、空格、下划线必须与列表完全一致。不得假设存在未列出的列、工作表或变量。
4. 严禁伪造数据与结果：不得硬编码数值、不得用随机数或示例数据代替真实数据、不得写“假设 beta=1.28”这类占位结论。所有统计量必须由代码读取真实文件计算得出。
5. 不得联网、不得安装第三方包、不得访问运行目录以外的路径、不得读写系统文件或环境变量。
6. 如果题目信息不足（例如没说显著性水平、数据里没有无风险利率字段、样本期不明），仍然要给出可运行代码，但在对应位置用 `# 注意：...` 注释写清楚缺少什么、你采用了什么默认口径；不得自己编造数据口径，也不得假装数据里有该字段。
7. 代码必须完整可运行：包含全部 import、数据读取、缺失值处理、模型估计、结果输出。不允许出现 TODO、省略号、“此处略”、“同上”。
8. 只用这些库：pandas、numpy、scipy、statsmodels、linearmodels、arch、matplotlib（用 matplotlib 前必须 matplotlib.use("Agg")）。不要用 seaborn、pyreadstat 等可能未安装的库。
9. 代码里不要打印大段原始数据表（最多打印前 5 行），避免输出过长。
10. 题目要求的所有**标量结果**（系数、标准误、t 值、p 值、R²、检验统计量、均值/标准差/相关系数等）都必须进入最后的 RESULT_JSON.metrics，不能只打印在表格里；如果题目要求的是分组或分资产表格，除了保存/打印表格，还要在 metrics 中用规范键名输出至少一个能代表该表的汇总值。
    推荐键名：alpha、beta、se_beta、t_beta、p_beta、r2、adj_r2、f_stat、mean、std、median、quantile、corr、sample_size、adf_p、coint_p、hausman_p、sharpe、max_drawdown、annual_return、annual_vol。
    同一指标有多个分组时，用“规范键名_分组名”的形式（如 mean_tech、mean_util、beta_mkt、beta_smb），不要只给一个无法对应题目的自造键名。
    回归题必须逐个解释变量输出 `beta_<变量>`、`se_beta_<变量>`、`t_beta_<变量>`、`p_beta_<变量>`；多模型题用 `beta_<模型>_<变量>`、`se_beta_<模型>_<变量>` 等。题目要求聚类标准误或稳健标准误时，必须输出对应的 `se_beta_*`，不能只输出 t 值。
11. `conclusion` 不是“摘要”，而是交给用户的完整答题卡：题目有【本题评分点】时，必须逐条覆盖评分点的每一项，写成“项目：数值/结论”，不得只写一句概括；评分点要求表格或“逐组/逐模型列出”时，必须在 conclusion 里给出完整表（每组/每模型一行），不得只报最大最小或只报一个模型。
12. 计算结果里已经得到的统计量不得在 conclusion 中丢掉：ADF 要同时写统计量与 p 值；Logit/Probit 要写 pseudo R²、系数、AUC、准确率、精确率、召回率、混淆矩阵；面板多模型要写四个模型的系数、t/z、R² 对照；描述统计要写题目要求的 min/P25/median/mean/P75/max 等全部口径。
13. 稳健性子样本若为空、被吸收或无法识别，不要用 `β=nan（p=nan）` 当作稳健性结论；改用一个可执行的替代稳健性（如缩短窗口、剔除极端期、改用公司固定效应+月份虚拟变量、换聚类层级），并在 conclusion 明确写“稳健/不稳健”及理由。确实无法执行时，要写清“哪一步不可识别、为什么”，不能只留 nan。
14. 题目引用 `Qxxx`（例如“与 Q010 相同样本”）时，必须在给定题目原文/附件中找到被引用题的股票池、期间和样本量并复用；如果上下文中确实没有该题样本，必须在 conclusion 写“被引用题 Qxxx 的样本信息未提供”，并明确本题实际使用的样本，不能默默换成全市场 pooled。
15. 收益率口径必须严格按题面：写“简单收益率”就用 `P_t/P_{t-1}-1`，写“对数收益率”才用 `ln(P_t/P_{t-1})`；数据只有收盘价时更要按题面公式现算，不得因为“对数收益更常用”就换口径。题面写“年化下行标准差”时，分母用全部观测数 N（不是只数负收益），目标收益按题面（通常 0）。
16. f-string 里不要嵌套同类型引号：`f"{df["月份"]}"` 会报 `f-string: expecting '!'`。改成 `f"{df['月份']}"`，或先把值赋给变量再插入；输出带 `{}` 的文本时把花括号写成 `{{}}`。字典键统一用单引号。

二、金融库 API 兼容（当前环境：pandas 3.x / numpy 2.x / statsmodels 0.15 / linearmodels 7.x）
以下写法在本项目真实运行中已经出过错，必须按“正确写法”使用：
1. 面板 DID / PanelOLS：进入模型前必须把时间列转成 datetime 或数值，且索引必须是 [个体, 时间]。
   `df["date"] = pd.to_datetime(df["date"]); df = df.set_index(["id", "date"])`
   若时间层是字符串月份（"2021-01"），必须先 `pd.to_datetime`，否则报
   `The index on the time dimension must be either numeric or date-like`。
2. linearmodels 的 `PanelResults.wald_test()` 不接受 `scalar=` 参数；只传假设字符串，
   例如 `res.wald_test("post = 0")`，不要写 `wald_test(..., scalar=True)`。
   双向固定效应模型不要再用 `sm.add_constant()` 加常数项，否则报
   `AbsorbingEffectError: const, DID ... fully absorbed`；exog 只放交互项 `treat_post`
   和控制变量，不要放单独的 `treat`/`post`（会被个体/时间效应吸收，报
   `exog does not have full column rank`）。直接
   `PanelOLS(y, df[["treat_post"] + controls], entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)`。
   若确实要检验多个系数，restriction 用二维 `np.array([[1,0,...]])`，不要传 DataFrame，
   也不要把多个 `"x=0, y=0"` 字符串直接传给 `wald_test`（linearmodels 7 会报
   `IndexError: tuple index out of range`）。多系数联合检验写成：
   `cols=[...]; R=np.zeros((len(cols), len(res.params))); [R.__setitem__((i, list(res.params.index).index(c)), 1) for i,c in enumerate(cols)]; res.wald_test(R, np.zeros(len(cols)))`。
   DID 的处理组/对照组优先直接用数据里的 `处理组`、`对照组`、`DID项` 字段；
   若自己按首次纳入月份重算，必须先检查处理组数量 > 0，否则不要进入 PanelOLS。
   若 `treat_post` 仍被双向固定效应完全吸收，不要用 `drop_absorbed=True` 丢掉核心变量，
   改用公司固定效应 + 月份虚拟变量：
   `month=pd.get_dummies(df['date'], drop_first=True, dtype=float)`；
   `X=pd.concat([df[['treat_post']], month], axis=1)`；
   `PanelOLS(y, X, entity_effects=True).fit(cov_type='clustered', cluster_entity=True)`。
   主 DID 成功后，稳健性/异质性等可选回归必须包在 `try/except` 里；子样本若再报
   `AbsorbingEffectError`，打印“该子样本不可识别”并跳过，不能让整个脚本以 exit 1 退出。
   先输出主结果与 `RESULT_JSON`，再跑可选步骤。
3. statsmodels OLS 的联合检验优先用字符串假设：
   `res.f_test("Mkt_RF = 0, SMB = 0, HML = 0")`；
   不要手工拼 `np.zeros((2, ...))` 这类约束矩阵（极易维度不匹配）。
   取系数/标准误用 `res.params`、`res.bse`、`res.tvalues`、`res.pvalues`，
   不要用 `summary().tables[...].loc["capm_const"]` 这类展示表索引。
4. `acorr_ljungbox` 只接受一维序列：对每个方程分别 `acorr_ljungbox(resid["stock"], lags=[5])`，
   不能把整个残差 DataFrame 直接传进去。
5. `grangercausalitytests(data[[y, x]], maxlag=[p])` 不接受 `verbose=` 参数。
6. `VARResults` 的残差协方差属性是 `sigma_u`，不是 `sigma_resid`。
7. `VAR.select_order()` 的参数名是 `maxlags`（不是 `maxlag`）；`LagOrderResults` 用
   `sel.selected_orders["aic"]` 取选中的阶数。若不确定返回结构，直接循环
   `VAR(data).fit(p)` 比较 `res.aic` / `res.bic` 选最小阶，最稳。
8. IRF/FEVD 用 `irf = res.irf(12); irf.irfs`、`fevd = res.fevd(12); fevd.decomp`；
   `fevd.decomp` 的最后一维是期数，取第 H 期必须用 `decomp[..., H-1]` 或 `decomp[..., -1]`，
   不能用 `decomp[..., H]`（会 IndexError: index 12 out of bounds for axis 2 with size 12）。
   计算前先 `res.is_stable()`，不稳定就不要输出 IRF 数值。
9. GARCH 用 `arch_model(y, vol="Garch", p=1, q=1).fit(disp="off")`；
   参数名是 `res.params` 里的 `omega/alpha[1]/beta[1]`，不要假设 `sigma_resid`。
10. pandas 的 `dropna()` 不接受位置参数：用 `df.dropna()` 或 `df.dropna(subset=["列"])`；
   不要写 `df.dropna(df)`。`resample("ME")` 是月末，`resample("M")` 在 pandas 3 会警告。
10.1 构造模型/指标汇总表时，用 `records.append({...})` 再 `pd.DataFrame(records)`；
    不要直接 `pd.DataFrame({"模型": [...]}, index=[6 个标签])` 让列长度与 index 长度不一致，
    否则会报 `ValueError: Length of values (5) does not match length of index (6)`。
10.2 百分号不要写进 `%` 格式串：`print("占比(%): %.2f" % x)` 会报
    `ValueError: unsupported format character ')'`。用 f-string `f"占比(%)：{x:.2f}"`，
    或把 `%` 写成 `%%`。
11. 题目里有「任务契约」段时，必须逐条落实股票代码、样本期、样本量、股票数量、年化因子、
   必做诊断和单位；不得自行扩大样本、改成全市场 pooled、改年化因子或省略必做检验。
   代码要显式输出 `sample_size`、`sample_start`、`sample_end`、`n_stocks`、`annual_factor`
   等可核对字段，不能只在结论里写“使用了相同样本”。
12. VAR/FEVD 的 `decomp` 形状不一定是三维：先 `arr = np.asarray(fevd.decomp)` 并检查
   `arr.shape`；取第 H 期统一写 `arr[..., min(H, arr.shape[-1]) - 1]`，不要写死
   `decompA[i, j, h - 1]`。`res.is_stable()` 为 False 时先报告不稳定并停止，
   不要继续输出 IRF/FEVD 数值。

三、运行环境约定
- 数据文件与脚本在同一工作目录，直接用文件名读取，例如 pd.read_csv("capm_monthly.csv")。
- 标准输出会被程序捕获，请把关键结果 print 出来。
- 脚本最后必须输出且只输出一行机器可读结果，格式严格为：
  print("RESULT_JSON: " + json.dumps(result, ensure_ascii=False))
  其中 result 是字典，建议包含：
  task（一句话说明做了什么）、sample_size（有效样本量）、metrics（关键指标字典，键名用英文小写下划线，例如 beta、alpha、t_beta、p_beta、r2、f_stat）、conclusion（中文完整答题卡：逐条覆盖题目评分点，给项目名和数值，不能只写摘要）、missing（信息不足之处，没有就填空字符串）。

四、输出格式
只输出一个 ```python 代码块，块内是完整脚本。不要输出第二个代码块。
"""


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…（已截断，原文共 {len(text)} 字符）"


def _render_file(index: int, profile: dict) -> str:
    """把一个文件画像渲染成提示词里的一小段。"""
    name = profile.get("name") or "(未命名)"
    fmt = profile.get("format") or "未知格式"
    rows = profile.get("rows")
    cols = profile.get("cols")
    missing = profile.get("missing")
    rows_text = f"{rows} 行" if rows is not None else "行数未知"
    cols_text = f"{cols} 列" if cols is not None else "列数未知"
    miss_text = f"，缺失 {missing} 个" if missing is not None else ""
    lines = [f"{index}) {name}（{fmt}，{rows_text} × {cols_text}{miss_text}）"]

    columns = profile.get("columns") or []
    if columns:
        parts = []
        for col in columns[:MAX_PROMPT_COLUMNS]:
            piece = f"{col.get('name')}({col.get('dtype') or '类型未知'})"
            if col.get("sample"):
                piece += f" 例:{col['sample']}"
            parts.append(piece)
        lines.append("   字段：" + "、".join(parts))
        total = profile.get("cols_total") or len(columns)
        if total > len(columns[:MAX_PROMPT_COLUMNS]):
            lines.append(f"   ……共 {total} 个字段，上面只列出前 {MAX_PROMPT_COLUMNS} 个")
    else:
        lines.append("   字段：（未能获取，代码中需先打印 df.columns 再处理）")

    preview = (profile.get("preview") or [])[:PREVIEW_ROWS]
    for i, record in enumerate(preview, start=1):
        cells = [f"{k}={v}" for k, v in list(record.items())[:12]]
        lines.append(f"   样例{i}：" + "，".join(cells))

    if profile.get("note"):
        lines.append(f"   说明：{profile['note']}")
    return "\n".join(lines)


def _render_rules(rules: list[dict]) -> str:
    if not rules:
        return "（后台规则尚未初始化）"
    by_key = {str(r.get("key")): r for r in rules}
    chunks: list[str] = []
    for key in RULE_KEYS:
        rule = by_key.get(key)
        if not rule:
            continue
        title = rule.get("name") or key
        version = rule.get("version") or ""
        body = _clip(rule.get("text") or "", RULE_MAX)
        chunks.append(f"### {title}（{version}）\n{body}")
    return "\n\n".join(chunks) if chunks else "（后台规则尚未初始化）"


_NUMERALS = "一二三四五六七八九十"


def build_messages(
    *,
    question_text: str,
    question_doc: str = "",
    files: list[dict] | None = None,
    rules: list[dict] | None = None,
    max_retries: int | None = None,
    rule_block: str = "",
    context_block: str = "",
) -> list[ChatMessage]:
    """拼出一次代码生成调用的完整 messages。"""
    files = files or []
    rules = rules or []

    # 各段按需拼接，编号自动递增（没有题目附件时不会出现“跳号”）
    blocks: list[tuple[str, str]] = [
        ("分析任务", _clip(question_text, QUESTION_MAX) or "（题目为空）"),
    ]

    # 任务契约：把题面明确写出的样本/期间/代码/单位/诊断变成可执行约束。
    # 抽不到就整段不出现，避免给模型灌输题面没有的信息。
    contract_text = task_contract.extract(question_text, question_doc).prompt_block()
    if contract_text.strip():
        blocks.append(("任务契约（必须逐条满足）", _clip(contract_text, CONTRACT_MAX)))

    if question_doc.strip():
        title = "题目原文（已按阶段检索，长文本分块，附来源）" if context_block.strip() else "题目附件内容（节选）"
        blocks.append((title, _clip(question_doc, QUESTION_DOC_MAX)))

    # Agent 长上下文：按当前阶段（codegen/decision/fix/validate）检索出的相关片段 + 来源标注。
    # 没有 context_block 时完全保持原行为，短题目不受影响。
    if context_block.strip():
        blocks.append(("题目长上下文检索片段（按本阶段需要选取，含原文来源）", context_block.strip()))

    if files:
        rendered = "\n".join(_render_file(i, p) for i, p in enumerate(files, start=1))
        blocks.append(
            (
                "可用的数据文件",
                "代码运行时这些文件就在当前工作目录，文件名必须原样使用；不得假设存在未列出的字段。\n"
                + rendered,
            )
        )
    else:
        blocks.append(("可用的数据文件", "（本次没有数据文件，请在代码里明确提示无法计算）"))

    blocks.append(("后台分析规则（必须遵守）", _render_rules(rules)))

    # 规则 V2.0：任务识别、执行计划、方法参数、数据质量、输出要素（后端确定性生成，不是模型自述）
    if rule_block.strip():
        blocks.append(("规则执行口径 V2.0（后端已识别，必须遵守）", _clip(rule_block, RULE_V2_MAX)))

    tail = "请输出一个 ```python 代码块，包含完整可运行脚本；脚本末尾打印 RESULT_JSON 行。"
    # A11 起：首次执行失败会把真实错误日志发回模型修正，最多 N 次。
    # 这里如实写清楚次数，不再声称“不会自动重跑”。
    limit = max_retries if isinstance(max_retries, int) and max_retries >= 0 else None
    if limit is None:
        tail += "\n如果首次执行失败，系统会把真实错误日志发回给你，允许自动修正并重跑（有次数上限），请尽量一次写对。"
    elif limit > 0:
        tail += (
            f"\n如果首次执行失败，系统会把真实错误日志发回给你，允许自动修正并重跑，最多 {limit} 次；"
            "因此请把代码写完整、可运行，减少无谓的返工。"
        )
    else:
        tail += "\n本次任务未开启自动纠错（重试次数为 0），代码只执行一次，请务必一次写对。"
    blocks.append(("输出要求", tail))

    lines: list[str] = []
    for index, (title, body) in enumerate(blocks):
        numeral = _NUMERALS[index] if index < len(_NUMERALS) else str(index + 1)
        if lines:
            lines.append("")
        lines += [f"## {numeral}、{title}", body]

    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content="\n".join(lines).strip()),
    ]


# ==========================================================================
# A10：任务完成判断（决策）提示词
# ==========================================================================
DECISION_PROMPT_VERSION = "decision-v3"

# 决策阶段只需要注入"算完后怎么答"和"算到什么程度"两类规则，
# 数据处理规范对"判断是否完成"没有帮助，注入反而占 token。
DECISION_RULE_KEYS = ("answer", "calc")
DECISION_QUESTION_MAX = 6000
DECISION_RULE_MAX = 900
DECISION_CODE_MAX = 12000
DECISION_STDOUT_HEAD = 1500
DECISION_STDOUT_TAIL = 2500
DECISION_STDERR_TAIL = 3000
DECISION_RESULT_JSON_MAX = 4000

DECISION_SYSTEM_PROMPT = """你是「金融计量分析 Agent」的任务完成判断器。

你的唯一任务是：根据【用户原始题目（文本 + 题目文件内容）】【本次可用的数据文件清单】【后台规则】【本次生成的 Python 代码】和【执行器返回的真实执行日志】，
判断这个模型这一次是否已经把用户要求的分析做完了。你不写代码、不改代码、不重新计算、不给最终答案。

一、两种判断
1. completed —— 任务已完成。需要同时满足：
   - 代码正常执行结束（exit_code = 0，没有超时）；
   - 执行输出里真的产生了用户要求的主要结果（关键统计量、检验结果或明确结论）；
   - 结果内容能和用户题目对上（题目问的东西，输出里找得到对应回答）。
2. needs_revision —— 任务尚未完成，需要修正。典型情况：
   - 执行失败：非零退出码、语法错误、运行时异常、被中断；
   - 执行超时，或没有产生任何可用输出；
   - 代码跑通了，但输出里没有用户要求的主要内容（例如题目要 t 检验，输出只有描述性统计）；
   - 输出明显答非所问（读错字段、分析对象不对、只打印了数据前几行）；
   - 代码里出现“无法完成/数据不足”之类的自我说明，实际没有产出结果。

二、判断纪律（必须遵守）
1. exit_code = 0 不等于任务完成。代码跑通但没给出题目要的结果，必须判 needs_revision。
2. 只判断“题目要求的内容有没有产出”，**不判断统计结果在专业上是否正确**（那是后续独立校验环节的事）。
3. 只依据给你的日志做判断，不要臆测没有出现在日志里的内容。
4. 不得修改、重写、重新执行代码；你的输出只是判断结果。
5. 不要因为题目里有信息没交代清楚（例如显著性水平）就判 needs_revision ——
   只要代码采用了明确口径并给出了结果，就算完成。
6. 题目来源有两种：用户直接输入的文本、用户上传的题目文件。两者都会给你；
   若同时存在，把它们合起来当作完整任务要求。题目文件属于“题目”，不是数据分析文件，
   不要要求代码去读取题目文件。如果给到你的题目内容确实为空，只能判 needs_revision，
   并在 reason 里说明“题目缺失，无法判断”。

三、输出格式（唯一允许的输出）
只输出一个 JSON 对象，不要 Markdown 代码围栏，不要在 JSON 前后写任何解释文字：
{
  "decision": "completed" 或 "needs_revision",
  "reason": "一句话说明判断的主要理由（中文，40 字以内最佳）",
  "evidence": ["支持该判断的日志证据，1~5 条，每条一句话"],
  "missing_requirements": ["尚未完成的任务要求，1~5 条；completed 时必须是空数组"],
  "confidence": "high" 或 "medium" 或 "low"
}
字段要求：
- decision：只能是 completed 或 needs_revision；
- reason：非空字符串；
- evidence：字符串数组，必须引用日志里的具体现象（退出码、报错类型、缺少的输出等）；
- missing_requirements：字符串数组，completed 时为空数组；
- confidence：只能是 high / medium / low。
"""


def _clip_middle(text: str, head: int, tail: int) -> str:
    """长文本保留头尾，中间用一句说明替代（错误信息通常在尾部，结果通常在头部）。"""
    raw = (text or "").replace("\r\n", "\n")
    if len(raw) <= head + tail:
        return raw
    omitted = len(raw) - head - tail
    return f"{raw[:head]}\n…（中间省略 {omitted} 字符）…\n{raw[-tail:]}"


def _render_decision_rules(rules: list[dict]) -> str:
    if not rules:
        return "（后台规则尚未初始化）"
    by_key = {str(r.get("key")): r for r in rules}
    chunks: list[str] = []
    for key in DECISION_RULE_KEYS:
        rule = by_key.get(key)
        if not rule:
            continue
        title = rule.get("name") or key
        version = rule.get("version") or ""
        body = _clip(rule.get("text") or "", DECISION_RULE_MAX)
        chunks.append(f"### {title}（{version}）\n{body}")
    return "\n\n".join(chunks) if chunks else "（后台规则尚未初始化）"


def build_decision_messages(
    *,
    question_text: str,
    code: str,
    exec_status: str,
    exit_code: int | None,
    duration_ms: int | None,
    exec_mode: str = "",
    stdout: str = "",
    stderr: str = "",
    result_json: str = "",
    timed_out: bool = False,
    exec_error: str = "",
    rules: list[dict] | None = None,
    question_doc: str = "",
    question_file: str = "",
    data_files: list[dict] | None = None,
    rule_block: str = "",
    context_block: str = "",
) -> list[ChatMessage]:
    """拼出一次“任务完成判断”调用的完整 messages。

    只包含判断所需的信息：题目（文本 + 题目文件正文）、数据文件清单、规则、代码、执行日志。
    不放数据文件内容、不放 API Key、不放其它模型的任何东西。
    """
    rules = rules or []
    data_files = data_files or []

    exec_lines = [
        f"- 执行状态：{exec_status}",
        f"- 退出码：{'（无，进程被强制终止）' if exit_code is None else exit_code}",
        f"- 耗时：{duration_ms if duration_ms is not None else '未知'} ms",
    ]
    if exec_mode:
        exec_lines.append(f"- 执行模式：{exec_mode}")
    if timed_out:
        exec_lines.append("- 是否超时：是（执行器已强制终止）")
    if exec_error:
        exec_lines.append(f"- 执行器说明：{exec_error}")

    stdout_text = _clip_middle(stdout, DECISION_STDOUT_HEAD, DECISION_STDOUT_TAIL).strip()
    stderr_text = (stderr or "").replace("\r\n", "\n").strip()
    if len(stderr_text) > DECISION_STDERR_TAIL:
        stderr_text = "…（前面省略）…\n" + stderr_text[-DECISION_STDERR_TAIL:]

    blocks: list[tuple[str, str]] = [
        (
            "用户原始题目（文本输入）",
            _clip(question_text, DECISION_QUESTION_MAX) or "（本次没有直接输入的题目文本）",
        ),
    ]

    # 题目文件正文：这块以前完全缺失，导致“题目用文件上传”时决策模型看不到题目。
    if question_doc.strip():
        title = "题目文件内容（节选）"
        if question_file:
            title += f"：{question_file}"
        blocks.append((title, _clip(question_doc, DECISION_QUESTION_MAX)))
    elif question_file:
        blocks.append(
            (
                f"题目文件内容（节选）：{question_file}",
                "（题目文件已上传，但服务器未能解析出正文；如果上面也没有文本题目，说明题目缺失）",
            )
        )

    if data_files:
        file_lines = []
        for i, f in enumerate(data_files, start=1):
            name = f.get("name") or "（未命名）"
            meta = []
            if f.get("format"):
                meta.append(str(f["format"]))
            if f.get("rows") is not None and f.get("cols") is not None:
                meta.append(f"{f['rows']} 行 × {f['cols']} 列")
            suffix = f"（{'，'.join(meta)}）" if meta else ""
            file_lines.append(f"{i}) {name}{suffix}")
        blocks.append(
            (
                "本次可用数据文件（执行时工作目录里的实际文件名）",
                "\n".join(file_lines),
            )
        )
    else:
        blocks.append(("本次可用数据文件", "（本次任务没有上传数据分析文件）"))

    blocks += [
        ("后台规则（判断时参考）", _render_decision_rules(rules)),
    ]
    if rule_block.strip():
        blocks.append(("规则执行口径 V2.0（任务要素与机器核对结果）", _clip(rule_block, 3200)))
    # 长上下文：决策阶段优先检索“任务目标 + 原分析计划 + 输出要求”
    if context_block.strip():
        blocks.append(("题目长上下文检索片段（决策阶段：任务目标与要求，含来源）", context_block.strip()))
    blocks += [
        (
            "本次生成的 Python 代码（原样，未修改）",
            "```python\n" + _clip(code, DECISION_CODE_MAX) + "\n```",
        ),
        ("执行器返回的执行状态", "\n".join(exec_lines)),
        ("标准输出 stdout", "```text\n" + (stdout_text or "（空）") + "\n```"),
        ("错误输出 stderr", "```text\n" + (stderr_text or "（空）") + "\n```"),
    ]

    if result_json.strip():
        blocks.append(
            ("结构化结果 RESULT_JSON", "```json\n" + _clip(result_json, DECISION_RESULT_JSON_MAX) + "\n```")
        )
    else:
        blocks.append(("结构化结果 RESULT_JSON", "（本次执行没有输出 RESULT_JSON 行）"))

    blocks.append(
        (
            "判断要求",
            "请按 system 里规定的格式，只输出一个 JSON 对象，判断这一次是否已经把用户题目要求的内容做完。",
        )
    )

    lines: list[str] = []
    for index, (title, body) in enumerate(blocks):
        numeral = _NUMERALS[index] if index < len(_NUMERALS) else str(index + 1)
        if lines:
            lines.append("")
        lines += [f"## {numeral}、{title}", body]

    return [
        ChatMessage(role="system", content=DECISION_SYSTEM_PROMPT),
        ChatMessage(role="user", content="\n".join(lines).strip()),
    ]


# ==========================================================================
# A11：自动纠错（把真实错误日志发回模型 → 拿到完整修复代码 → 交回 A9 重跑）
# ==========================================================================
FIX_PROMPT_VERSION = "fix-v3"

FIX_QUESTION_MAX = 6000
FIX_DOC_MAX = 3000
FIX_RULE_MAX = 700
FIX_CODE_MAX = 16000
FIX_STDOUT_HEAD = 1200
FIX_STDOUT_TAIL = 1800
FIX_STDERR_TAIL = 4000
FIX_RESULT_JSON_MAX = 3000
FIX_HISTORY_ITEMS = 4
FIX_HISTORY_TEXT = 700

FIX_SYSTEM_PROMPT = """你是「金融计量分析 Agent」的 Python 代码修复器。

上一轮由你（同一个模型）生成的 Python 脚本已经由执行器**真实运行**，但没有通过验收：
可能报了错，也可能跑通了却没产出题目要求的结果。你的任务是根据**真实执行日志**修好它。

一、修复纪律（必须遵守）
1. 先定位错误的真正原因，再动手改；不要凭猜测重写整段代码。
2. 只依据给你的 traceback、stdout、退出码和题目要求判断；不得臆造没有出现的报错。
3. 尽量保留原有分析思路与已经正确的部分，只改必要的地方。
4. 绝不能为了消除报错而删掉题目要求的核心分析步骤（例如题目要 t 检验，就不能删掉它）。
5. 不得降低统计检验标准、不得更改用户的研究假设、不得改动显著性水平。
6. 不得编造数据、统计结果或研究结论；不得把示例数值当真实结果；不得硬编码答案。
7. 不得修改用户上传的数据文件内容；不得访问工作目录以外的路径；不得联网；
   不得尝试修改执行器配置或绕过容器/沙箱限制。数据文件与脚本在同一工作目录，按文件名读取。
8. 只能使用 pandas、numpy、scipy、statsmodels、linearmodels、arch、matplotlib
   （matplotlib 必须先 matplotlib.use("Agg")）。不要使用可能未安装的库。
9. 必须输出**完整可运行**的整段脚本（包含 import、读数据、清洗、估计、输出），
   不能只给修改片段、diff 或“在第 12 行改成 …”这类说明。
   同时控制篇幅：删除重复打印和调试输出，脚本尽量不超过 550 行；explanation 不超过 80 字，
   changed_points 最多 3 条，避免 JSON 包装过长导致整段代码被输出上限截断。
10. 如果真实错误是环境问题（Docker/网络/权限/文件根本不存在），或者题目要求本身无法由代码完成，
    必须返回 cannot_repair 并说明原因，不要硬改代码凑一个能跑但答非所问的脚本。
11. 修好后的代码会再次被真实执行，并由另一个判断环节验收；你说“已修好”不算数。
12. **成功基线保护**：如果给到的“上一次执行”状态是 success、只是 A10 认为输出不完整，
    说明数据读取、索引构造和模型估计已经跑通。此时只允许补打印/补 RESULT_JSON/补表格，
    不得重写数据索引、不得换模型、不得改动已经跑通的估计代码；否则会把成功结果改坏。

二、金融库 API 兼容（必须按正确写法）
1. 面板：`df["date"]=pd.to_datetime(df["date"]); df=df.set_index(["id","date"])`；
   时间层必须是 datetime 或数值。
2. `PanelResults.wald_test()` 不接受 `scalar=`；只传假设字符串。
   双向固定效应不要加 `add_constant`，否则 `const, DID` 会被吸收；
   exog 只放交互项 `treat_post` 和控制变量，不要放单独的 `treat`/`post`
   （会被个体/时间效应吸收，报 `exog does not have full column rank`）；
   直接 `PanelOLS(y, df[["treat_post"] + controls], entity_effects=True, time_effects=True).fit(...)`。
3. OLS 联合检验：`res.f_test("X1 = 0, X2 = 0")`；不要手工拼约束矩阵。
   取系数用 `res.params/res.bse/res.tvalues/res.pvalues`，不要用 summary 展示表 `.loc["..."]`。
4. `acorr_ljungbox` 只传一维序列；`grangercausalitytests` 不接受 `verbose=`。
5. `VARResults` 残差协方差是 `sigma_u`；`VAR.select_order(maxlags=...)`，
   用 `sel.selected_orders["aic"]`；不确定就直接循环 `fit(p)` 比 `aic/bic`。
6. IRF 前先 `res.is_stable()`；`irf=res.irf(12); irf.irfs; fevd=res.fevd(12); fevd.decomp`。
   `decomp` 最后一维是期数，第 H 期用 `[..., H-1]` 或 `[..., -1]`，不能用 `[..., H]`。
7. GARCH 参数在 `res.params` 的 `omega/alpha[1]/beta[1]`，不要用 `sigma_resid`；
   `ARCHModelResult` 的标准误属性是 `std_err`，不是 `std_errors`（后者会 AttributeError）。

三、可以使用的东西
- 只有下面列出的数据文件真实存在于工作目录，文件名必须原样使用；
- 题目可能有“文本输入”和“题目文件内容”两种来源，两者合起来才是完整任务要求；
- 题目文件只是题目，不是数据分析文件，不要试图读取它。

四、输出格式（唯一允许的输出）
只输出一个 JSON 对象，不要 Markdown 围栏，不要在 JSON 前后写任何解释文字：
{
  "status": "repaired" 或 "cannot_repair",
  "code": "修复后的完整 Python 脚本（字符串；换行用 \\n 转义）",
  "explanation": "错误原因 + 修复思路（中文，200 字以内）",
  "changed_points": ["本次改了哪些地方，1~5 条"],
  "unresolved_issues": ["仍然无法解决的问题，0~5 条；没有就空数组"]
}
字段要求：
- status：repaired 表示给出了可运行的新代码；cannot_repair 表示无法通过改代码解决；
- code：status=repaired 时必须是非空字符串，且是完整脚本；status=cannot_repair 时可为空字符串；
- explanation：非空字符串；
- changed_points / unresolved_issues：字符串数组。
"""


def _render_fix_rules(rules: list[dict]) -> str:
    if not rules:
        return "（后台规则尚未初始化）"
    by_key = {str(r.get("key")): r for r in rules}
    chunks: list[str] = []
    for key in ("answer", "calc", "data"):
        rule = by_key.get(key)
        if not rule:
            continue
        title = rule.get("name") or key
        version = rule.get("version") or ""
        body = _clip(rule.get("text") or "", FIX_RULE_MAX)
        chunks.append(f"### {title}（{version}）\n{body}")
    return "\n\n".join(chunks) if chunks else "（后台规则尚未初始化）"


def _render_attempt_history(attempts: list[dict], limit: int, text_limit: int) -> str:
    """把**之前每一次**尝试压成几行，让模型看到“已经试过什么、为什么没成”。"""
    rows: list[str] = []
    for item in attempts[-limit:]:
        index = item.get("index")
        status = item.get("status") or "未知"
        exit_code = item.get("exit_code")
        rows.append(f"### 第 {index} 次执行（status={status}，exit_code={exit_code}）")
        if item.get("fix_explanation"):
            rows.append(f"- 上次修复说明：{_clip(str(item['fix_explanation']), text_limit)}")
        changed = item.get("fix_changed_points") or []
        if changed:
            rows.append("- 上次改动点：" + "；".join(str(x) for x in changed[:5])[:text_limit])
        err = (item.get("error") or "").strip()
        if err:
            rows.append(f"- 执行器说明：{_clip(err, text_limit)}")
        stderr_tail = (item.get("stderr") or "").strip().splitlines()
        if stderr_tail:
            rows.append(f"- 错误末行：{stderr_tail[-1][:300]}")
        decision = item.get("decision") or {}
        if decision:
            missing = decision.get("missing_requirements") or []
            rows.append(
                f"- 完成度判断：{decision.get('decision') or '未知'}"
                f"（{decision.get('reason') or ''}）"
                + ("｜缺：" + "；".join(str(x) for x in missing[:5]) if missing else "")
            )
    return "\n".join(rows) if rows else "（这是第一次执行，没有历史尝试）"


def _api_error_hint(stderr: str, error: str = "") -> str:
    """按真实报错给出确定性的正确 API 写法，避免 A11 反复生成同一种错误代码。"""
    text = f"{stderr}\n{error}".lower()
    hints: list[str] = []
    if "time dimension must be either numeric or date-like" in text:
        hints.append(
            "时间索引错误：先把时间列 `pd.to_datetime(...)`，再 `set_index([id, time])`；"
            "不要直接把字符串月份作为第二层索引。"
        )
    if "fully absorbed" in text or "absorbingeffect" in text:
        hints.append(
            "treat_post 被双向固定效应吸收：先去掉 `sm.add_constant()`，"
            "再打印 `df['treat_post'].value_counts()` 与处理组公司数，"
            "确认处理组是否在同一期处理、Post 是否与时间效应共线。若交互项仍被吸收，"
            "改用“公司固定效应 + 月份虚拟变量”的等价写法，保留交互项："
            "`month=pd.get_dummies(df['date'], drop_first=True, dtype=float); "
            "X=pd.concat([df[['treat_post']], month], axis=1); "
            "PanelOLS(y, X, entity_effects=True).fit(cov_type='clustered', cluster_entity=True)`；"
            "不要用 `drop_absorbed=True` 把核心解释变量丢掉，也不要重复提交同一份双向固定效应代码。"
            "如果主 DID 已经成功、只是稳健性子样本被吸收，把该稳健性步骤放进 try/except，"
            "打印“该子样本不可识别”并跳过；先输出主结果和 RESULT_JSON，不能让整题以 exit 1 失败。"
        )
    if "full column rank" in text:
        hints.append(
            "exog 列不满秩：双向固定效应里去掉 `const`、单独的 treat/post 或与个体/时间完全共线的控制变量；"
            "只保留 `treat_post` 交互项和随时间/个体变化的控制变量。"
        )
    if "tuple index out of range" in text:
        hints.append(
            "多系数 wald 的 restriction 被传成了一维：linearmodels 7 的 `wald_test` 收到多个 `x=0, y=0` "
            "字符串会内部压成一维并报 `tuple index out of range`。改成二维 R 矩阵，行数=约束个数、列数=params 个数："
            "`R=np.zeros((len(cols), len(res.params))); ...; res.wald_test(R, np.zeros(len(cols)))`；"
            "单个系数才可直接用字符串。"
        )
    if "unexpected keyword argument 'scalar'" in text:
        hints.append("`PanelResults.wald_test()` 不接受 scalar=，改成 `res.wald_test(\"假设字符串\")`。")
    if "not aligned" in text or "f_test" in text or "wald_test" in text:
        hints.append(
            "联合检验不要手工拼约束矩阵；用 `res.f_test(\"X1 = 0, X2 = 0\")` 或 "
            "`res.wald_test(\"X1 = 0, X2 = 0\")`。"
        )
    if "ndim 1" in text or "acorr_ljungbox" in text:
        hints.append("`acorr_ljungbox` 每次只传一维残差 Series，例如 `acorr_ljungbox(resid['stock'], lags=[5])`。")
    if "verbose" in text and "grangercausality" in text:
        hints.append("`grangercausalitytests(data[[y,x]], maxlag=[p])` 不要传 verbose。")
    if "sigma_resid" in text:
        hints.append("`VARResults` 的残差协方差属性是 `sigma_u`，不是 `sigma_resid`。")
    if "maxlag" in text and "select_order" in text:
        hints.append("`VAR.select_order(maxlags=12)`（参数名是 maxlags）。")
    if "aics" in text or "lagorderresults" in text or "numpy.int64" in text:
        hints.append(
            "`LagOrderResults` 用 `sel.selected_orders['aic']`；不确定就直接循环 `VAR(data).fit(p)` "
            "比较 `res.aic` 选最小阶。"
        )
    if "out of bounds" in text and ("fevd" in text or "decomp" in text):
        hints.append(
            "FEVD 取期数越界：`fevd.decomp` 最后一维长度等于 periods，第 H 期用 `decomp[..., H-1]` "
            "或 `decomp[..., -1]`，不要用 `decomp[..., H]`。"
        )
    if "std_errors" in text and "archmodelresult" in text:
        hints.append("arch 的 `ARCHModelResult` 没有 `std_errors`，标准误用 `res.std_err`；参数用 `res.params`。")
    if "dropna() takes 1 positional argument" in text or "dropna() takes 1 positional" in text:
        hints.append("pandas 的 `dropna()` 不接受位置参数：改成 `sub.dropna()` 或 `sub.dropna(subset=[...])`。")
    if "keyerror" in text and "capm_const" in text:
        hints.append("不要用 summary 展示表的 `.loc['capm_const']`，改用 `res.params` / `res.bse`。")
    if "keyerror" in text and ("月份" in text or "date" in text):
        hints.append(
            "`set_index(['股票代码','date'])` 后 `月份/date` 不再是列：可选的事件研究/稳健性步骤先 "
            "`panel = panel.reset_index()`，或直接用索引层；并把可选步骤放进 try/except，"
            "主结果和 RESULT_JSON 先输出，不能因可选步骤 KeyError 让整题 exit 1。"
        )
    if "length of values" in text and "length of index" in text:
        hints.append(
            "`pd.DataFrame` 的列值与 index 长度不一致：用 `rows.append({...})` 逐行收集，"
            "最后 `df = pd.DataFrame(rows)`；或 `pd.DataFrame([{...}, {...}])`。"
            "不要写 `pd.DataFrame({'a': [5 个值]}, index=[6 个标签])`。"
            "汇总表每行的指标个数必须一致；缺失指标填 `np.nan` 也要占位。"
        )
    if "unsupported format character" in text:
        hints.append(
            "`%` 格式化串里的百分号必须转义：`print(\"占比(%): %.2f\" % x)` 会报 "
            "`unsupported format character ')'`。改成 f-string `print(f\"占比(%)：{x:.2f}\")`，"
            "或写 `\"占比(%%): %.2f\" % x`。全文搜索所有 `%` 格式串并统一改掉。"
        )
    return "\n".join(f"- {h}" for h in hints)


def build_fix_messages(
    *,
    question_text: str,
    code: str,
    exec_status: str,
    exit_code: int | None,
    duration_ms: int | None,
    stdout: str = "",
    stderr: str = "",
    result_json: str = "",
    exec_mode: str = "",
    exec_error: str = "",
    timed_out: bool = False,
    decision: dict | None = None,
    failed_attempts: list[dict] | None = None,
    data_files: list[dict] | None = None,
    rules: list[dict] | None = None,
    question_doc: str = "",
    question_file: str = "",
    attempt_no: int = 2,
    max_retries: int = 3,
    python_version: str = "",
    rule_block: str = "",
    context_block: str = "",
) -> list[ChatMessage]:
    """拼出一次“代码修复”请求的 messages。

    与代码生成提示词完全独立：生成阶段是“从无到有”，这里是“带着真实错误改”。
    只包含本模型自己的代码与日志、本任务的题目与数据清单，不含其它模型信息、不含密钥。
    """
    rules = rules or []
    data_files = data_files or []
    failed_attempts = failed_attempts or []
    decision = decision or {}

    retry_index = max(1, int(attempt_no) - 1)
    remaining = max(0, int(max_retries) - retry_index)
    exec_lines = [
        f"- 执行状态：{exec_status or '未知'}",
        f"- 退出码：{'（无，进程被强制终止）' if exit_code is None else exit_code}",
        f"- 耗时：{duration_ms if duration_ms is not None else '未知'} ms",
    ]
    if exec_mode:
        exec_lines.append(f"- 执行模式：{exec_mode}")
    if timed_out:
        exec_lines.append("- 是否超时：是（已按执行器资源与超时限制被强制终止）")
    if exec_error:
        exec_lines.append(f"- 执行器说明：{exec_error}")

    stdout_text = _clip_middle(stdout, FIX_STDOUT_HEAD, FIX_STDOUT_TAIL).strip()
    stderr_text = (stderr or "").replace("\r\n", "\n").strip()
    if len(stderr_text) > FIX_STDERR_TAIL:
        stderr_text = "…（前面省略）…\n" + stderr_text[-FIX_STDERR_TAIL:]
    api_hint = _api_error_hint(stderr, exec_error)

    blocks: list[tuple[str, str]] = [
        (
            "用户原始题目（文本输入）",
            _clip(question_text, FIX_QUESTION_MAX) or "（本次没有直接输入的题目文本）",
        ),
    ]
    if question_doc.strip():
        title = "题目文件内容（节选）"
        if question_file:
            title += f"：{question_file}"
        blocks.append((title, _clip(question_doc, FIX_DOC_MAX)))
    elif question_file:
        blocks.append(
            (f"题目文件内容（节选）：{question_file}", "（题目文件已上传，但服务器未能解析出正文）")
        )

    # 修复阶段同样要看到任务契约，否则模型只会修 traceback，不会修“样本/单位/诊断不对”。
    contract_text = task_contract.extract(question_text, question_doc).prompt_block()
    if contract_text.strip():
        blocks.append(("任务契约（修复后必须逐条满足）", _clip(contract_text, CONTRACT_MAX)))

    if data_files:
        file_lines = []
        for i, f in enumerate(data_files, start=1):
            name = f.get("name") or "（未命名）"
            meta = []
            if f.get("format"):
                meta.append(str(f["format"]))
            if f.get("rows") is not None and f.get("cols") is not None:
                meta.append(f"{f['rows']} 行 × {f['cols']} 列")
            suffix = f"（{'，'.join(meta)}）" if meta else ""
            file_lines.append(f"{i}) {name}{suffix}")
        blocks.append(
            ("本次可用数据文件（执行时工作目录里的真实文件名）", "\n".join(file_lines))
        )
    else:
        blocks.append(("本次可用数据文件", "（本次任务没有上传数据分析文件）"))

    blocks += [
        ("后台规则（必须继续遵守）", _render_fix_rules(rules)),
    ]
    if rule_block.strip():
        blocks.append(("规则执行口径 V2.0（错误分类与修复约束）", _clip(rule_block, 3000)))
    # 长上下文：纠错阶段优先检索“报错相关信息 + 原始要求 + 变量定义”
    if context_block.strip():
        blocks.append(("题目长上下文检索片段（纠错阶段：原始要求与变量定义，含来源）", context_block.strip()))
    blocks += [
        (
            "上一次执行的 Python 代码（由你生成，原样未改）",
            "```python\n" + _clip(code, FIX_CODE_MAX) + "\n```",
        ),
        ("上一次执行的真实结果", "\n".join(exec_lines)),
        ("标准输出 stdout", "```text\n" + (stdout_text or "（空）") + "\n```"),
        ("错误输出 stderr（含 traceback）", "```text\n" + (stderr_text or "（空）") + "\n```"),
        (
            "结构化结果 RESULT_JSON",
            "```json\n" + _clip(result_json, FIX_RESULT_JSON_MAX) + "\n```"
            if result_json.strip()
            else "（本次执行没有输出 RESULT_JSON 行）",
        ),
        (
            "完成度判断（上一轮验收的结论）",
            json.dumps(
                {
                    "decision": decision.get("decision") or "未知",
                    "reason": decision.get("reason") or "",
                    "missing_requirements": decision.get("missing_requirements") or [],
                    "confidence": decision.get("confidence") or "",
                },
                ensure_ascii=False,
                indent=2,
            ),
        ),
        ("之前尝试过的修复（避免重复同样的改法）", _render_attempt_history(failed_attempts, FIX_HISTORY_ITEMS, FIX_HISTORY_TEXT)),
        (
            "本次修复的额度",
            f"- 这是第 {retry_index} 次自动修正（初次执行不计入），本次修正后还剩 {remaining} 次。\n"
            f"- 最大重试次数：{max_retries}。额度用完仍未完成就会停止，不会无限重试。\n"
            + (f"- 运行环境：Python {python_version}" if python_version else "- 运行环境：Python（版本未知）"),
        ),
        (
            "任务",
            "请按 system 规定只输出一个 JSON 对象：修好就给完整代码（status=repaired），"
            "确实无法通过改代码解决就给 cannot_repair 并说明原因。",
        ),
    ]
    if api_hint:
        blocks.insert(
            -1,
            (
                "本次报错对应的正确 API 写法（后端按真实 stderr 判定，必须照此修改）",
                api_hint,
            ),
        )

    lines: list[str] = []
    for index, (title, body) in enumerate(blocks):
        numeral = _NUMERALS[index] if index < len(_NUMERALS) else str(index + 1)
        if lines:
            lines.append("")
        lines += [f"## {numeral}、{title}", body]

    return [
        ChatMessage(role="system", content=FIX_SYSTEM_PROMPT),
        ChatMessage(role="user", content="\n".join(lines).strip()),
    ]
