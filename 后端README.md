# 金融计量分析多模型 Agent · 后端（FastAPI）

这是给 `index.html` 配套的**真实可运行**后端：能启动、能接收前端上传的文件、能接收任务并落库、能通过 SSE 推送状态、能区分普通用户与管理员。
所有接口路径、字段名都按现有前端代码来，**没有改动前端一行代码**。

> 一句话定位：服务 + 存储 + 权限 + 实时通信 + 模型生成代码 + 执行器 + 决策循环 + 自动纠错 + 独立校验 + 结果页 + 运行记录（A6—A14）都已接通；
> 任务在结果页里如实标出 `outcome`（成功 / 部分完成 / 失败 / 环境错误 / 校验未通过 / 无法验证），每次实验的题目、数据文件、模型、提示词/规则版本、代码、每次执行、决策、纠错、校验报告与最终输出都持久化在库里，**绝不会伪造结果**。

---

## 零、最简单的打开方式（给第一次用的人）

只要三步，不用敲任何命令：

1. 打开文件夹 `D:\大三\金融计量学\金融计量学多模型Agent\houduan`
2. **双击 `一键启动-local.bat`**。第一次在新电脑上用，脚本会自动创建 `.venv` 并安装 `requirements.txt` 和 `requirements-executor.txt`，需要联网，耗时几分钟；也可以先双击 `install.bat` 装环境。
3. 等启动完成，浏览器会自动打开 `http://127.0.0.1:8000/`，看到页面就是成功了。

会弹出**一个黑色命令行窗口**，那是后端在运行，**不要关它**；关了服务就停了。
想停止服务：在这个黑窗口里按 `Ctrl+C`，或直接关掉窗口。

判断成功的方法（任选一个）：
- 黑窗口里出现 `INFO: Application startup complete.` 和 `Uvicorn running on http://127.0.0.1:8000`
- 浏览器打开 `http://127.0.0.1:8000/api/health`，看到 `"status": "ok"`、`"database": true`、`"upload": true`

用完后想再启动，还是双击 `一键启动-local.bat`，之前上传的文件和历史任务都还在。

> 小提示：`一键启动-local.bat` 使用 local 模式，不是沙箱，只适合在本机运行可信代码。脚本已改为 UTF-8，编辑时保持 UTF-8 即可。

---

## 一、先看清楚：哪些能用，哪些还没接

| 能力 | 状态 | 说明 |
| --- | --- | --- |
| 后端启动 / 健康检查 `/api/health` | ✅ 已实现并实测 | 数据库、上传目录、Python 执行器都是真实检测 |
| 文件上传（CSV/Excel/DTA/TXT/JSON/PDF/DOCX/MD） | ✅ 已实现并实测 | 真实落盘、真实解析行数列数缺失值、返回数据预览 |
| 任务接收 `/api/experiment` | ✅ 已实现并实测 | 校验题目/文件/模型，生成 `EXP20261219-0001`，写 SQLite 并建立文件关联 |
| 任务查询 / 历史列表 / 取消 | ✅ 已实现并实测 | 支持 `queued/running/succeeded/partial/failed/error/cancelled/timeout` |
| SSE 实时推送 + 一次性票据 | ✅ 已实现并实测 | 事件 id 稳定、断线重连有快照、票据 60 秒一次性 |
| 普通用户 / 管理员鉴权 | ✅ 已实现并实测 | 逐接口校验归属，越权返回 403，未登录 401 |
| 模型目录 / 规则管理 / 后台概览 | ✅ 已实现并实测 | 全部持久化，密钥只在 `.env` |
| 评测题增删改查 / 导入 | ✅ 已实现并实测 | 支持题库模板的 `title/text/cat/metrics/base` 字段 |
| **大模型生成 Python 代码（第二阶段）** | ✅ 已实现并实测 | 四家 OpenAI 兼容适配器 + 统一提示词 + 代码抽取 + 调用留痕，含超时/限流/鉴权/格式异常处理；详见 `docs/第二阶段-模型调用模块.md` |
| **沙箱执行分析代码并产出指标（A9）** | ✅ 已实现并实测 | `app/services/executor.py`，默认 docker 隔离执行；Docker 不可用直接 `infra_error` 不降级；详见 `docs/A9-Python执行器.md` |
| **决策循环：模型看执行日志判断是否完成（A10）** | ✅ 已实现并实测 | `app/services/decision.py`，题目文本 + 题目文件 + 数据清单 + 执行日志一起给模型，只输出 completed / needs_revision；详见 `docs/A10-决策循环模块.md` |
| **Agent 自动纠错（A11）** | ✅ 已实现并实测 | `app/services/repair.py`，报错/未完成时让同一模型改代码并重跑，最多 3 次；详见 `docs/A11-自动纠错.md` |
| **独立结果校验（A12）** | ✅ 已实现并实测 | `app/services/validation/`，A11 结束后用**确定性规则**查题目要求/变量/统计指标/独立重算/数据一致性；不调模型、不改代码、不重跑；详见 `docs/A12-独立校验.md` |
| **结果输出 / 完整结果页（A13）** | ✅ 已实现并实测 | 后端 `app/services/result_view.py` 只读派生 `outcome / final_answer / result_metrics / decision / correction`；前端 `#/result/<实验编号>` 结果页整合最终结论、指标、代码、日志、A11 纠错、A10 决策、A12 校验；**不改原有接口契约、不改 status 语义**；详见 `docs/A13-结果输出.md`（测试与真实截图见 `docs/A13-测试报告.md`） |
| **运行记录 / 实验追溯（A14）** | ✅ 已实现并实测 | `app/services/record_service.py` 逐步持久化：实验基本信息 + 原始题目、数据文件（SHA-256、存储位置、可校验）、环境快照（Python/依赖/执行参数）、模型与调用参数、提示词快照与规则版本、初始代码、每次执行（代码/stdout/stderr/exit_code）、A10 决策、A11 每次修复、A12 每版校验报告、最终输出与汇总；前端 `#/history` 列表（搜索/状态/结论/模型筛选/分页）+ 结果页 A14 追溯面板 + 单次导出 JSON；非破坏迁移 `app/migrations.py`；详见 `docs/A14-运行记录.md`（测试见 `docs/A14-测试报告.md`） |
| **评测自动评分 / 准确率** | ❌ 未接入 | 评测任务会真实创建，然后 `failed` 并写明「尚未接入」，`accuracy` 保持空 |

**为什么提交任务后状态是 `failed` / `error` / `partial`？**

当前（A9 + A10 已接通）有三种典型情况：

1. `.env` 里没有配置对应模型的 API Key —— 在「生成代码」这一步如实报错，例如
   > 模型 豆包 未配置 API Key（请在 .env 中设置 DOUBAO_API_KEY），无法生成分析代码
2. **配了 Key、代码也生成了，但执行环境不可用** —— 默认 `EXECUTOR_MODE=docker`，本机没装 Docker 时任务会停成 `error`：
   > 执行器配置为 docker 模式，但当前环境没有可用的 Docker……为避免用不安全的本地模式顶替，本次执行已中止
   同时 `inspect` 步骤显示「执行环境故障（docker_unavailable），不进入完成度判断」，**不会把环境问题误判成代码要改**。
3. **代码跑完了**：数据库里的 `status` 仍是 `partial`，但结果页的 `outcome` 会给出真实结论
   （全部执行成功 + A10 completed + A12 passed 才算「任务成功完成」）；
   如果模型判断 `needs_revision` 且 A11 修不好（达到上限），`outcome` 会如实标成「达到最大纠错次数」，
   A12 会把这些失败原因逐条列出，**不会因为 exit_code=0 就判通过**。

`answer` / `metrics` 两张表字段仍未写入（历史上就没有写入点），结果页改用只读派生字段
`final_answer` / `result_metrics`（来源可追溯：取最后一次实际执行 stdout 里模型自己打印的 `RESULT_JSON`）。

---

## 二、目录结构

```
houduan/
├── app/
│   ├── main.py              # FastAPI 入口、CORS、静态页面托管
│   ├── config.py            # 读取 .env（所有可配置项，含第二阶段 LLM 参数）
│   ├── database.py          # SQLite 连接、建表、会话
│   ├── models.py            # 17 张表的 ORM 定义（含 model_calls）
│   ├── schemas.py           # Pydantic 请求校验
│   ├── deps.py              # Bearer 鉴权、权限依赖
│   ├── errors.py            # 统一错误返回 {"detail": "..."}
│   ├── seed.py              # 首次启动写入管理员/模型/四类规则
│   ├── routers/
│   │   ├── health.py        # GET /api/health
│   │   ├── auth.py          # session / login / me / logout
│   │   ├── files.py         # POST/GET/DELETE /api/files
│   │   ├── experiments.py   # 任务创建/查询/列表/取消/删除/SSE
│   │   ├── models.py        # 模型目录
│   │   ├── rules.py         # 四类规则与版本历史
│   │   ├── admin.py         # 后台概览
│   │   └── evaluations.py   # 评测题 / 评测任务 / 评测结果
│   └── services/
│       ├── file_service.py       # 保存、解析、删除、路径安全
│       ├── experiment_service.py # 编号、快照、事件、取消
│       ├── sse_service.py        # SSE 格式化、票据、长连接
│       ├── runner.py             # 后台任务状态机（第二阶段接入真实模型调用）
│       ├── executor.py           # Python 子进程执行器 + 自检（第三阶段才执行生成的代码）
│       ├── model_service.py      # 模型目录、状态探测、调用结果回写
│       ├── codegen_service.py    # 代码生成编排：提示词 → 适配器 → 抽取 → 落库
│       ├── code_extract.py       # 从模型输出里抽 Python 代码 + 语法校验
│       ├── data_profile.py       # 数据画像（字段名/类型/缺失/样例）
│       ├── decision.py           # A10 决策：拿执行日志让模型判完成度
│       ├── repair.py             # A11 自动纠错：同一模型改代码 → 重跑（最多 3 次）
│       ├── question_context.py   # 题目文本 + 题目文件解析（A10/A11/A12 共用）
│       └── validation/           # A12 独立校验（确定性规则，不调模型）
│           ├── validator.py      # 统一入口 validate_run / validate_many
│           ├── models.py         # 校验状态、Check、ValidationReport
│           ├── rules.py          # 容差、指标目录、任务族、比较函数
│           ├── dataset.py        # 数据文件只读装载与列画像
│           ├── requirements.py   # 题目 → 检查清单（指标/变量/方法/样本）
│           ├── variables.py      # 变量存在性/等价命名/派生/有效性
│           ├── metrics.py        # RESULT_JSON 与 stdout 指标提取与有效性
│           ├── calculations.py   # 独立重算 + 内部一致性
│           └── datacheck.py      # 任务要求落地 + 代码/数据一致性
│       └── llm/                  # 模型适配层（不碰数据库，可单独单测）
│           ├── base.py           # 统一结构 LLMRequest / LLMResult / 错误码
│           ├── openai_compat.py  # /chat/completions 客户端 + 超时 + 重试 + 错误映射
│           ├── registry.py       # 四家厂商注册表（新增模型只改这里）
│           └── prompts.py        # 代码生成提示词模板（改提示词只改这里）
├── static/index.html        # 你的前端（原样复制，未修改）
├── uploads/                 # 真实文件存放处（按用户分子目录）
├── data/app.db              # SQLite 数据库（任务/文件/规则/评测/模型调用…）
├── tests/
│   ├── test_api.py          # 99 项真实 HTTP 接口测试
│   ├── test_persistence.py  # 重启后持久化验证（12 项）
│   ├── test_llm_unit.py     # 模型调用模块离线单元测试（54 项，不联网）
│   ├── test_llm_e2e.py      # 模型调用链路端到端测试（35 项，假适配器）
│   ├── test_decision.py     # A10 决策单测（128 项）
│   ├── test_decision_e2e.py # A10 端到端（64 项，桩模型 + 真实执行）
│   ├── test_repair.py       # A11 纠错单测（99 项）
│   ├── test_fix_e2e.py      # A11 端到端 10 场景（90 项）
│   ├── test_validation.py   # A12 独立校验单测（115 项，含 11 个需求场景）
│   ├── test_validation_e2e.py # A12 端到端 7 组（53 项，真实执行）
│   └── prepare_restart_test.py
├── tools/
│   ├── real_llm_check.py    # 真实模型调用验收（消耗 token，需要 Key）
│   ├── real_llm_probe.py    # 真实网络连通性/鉴权分支探测（用无效 Key，不花额度）
│   ├── real_fix_check.py    # A11 真实纠错联调
│   ├── real_validation_check.py # A12 真实校验联调（真实 API + 真实执行 + 独立重算）
│   └── acceptance_phase2.py # 独立验收：功能10项+异常13类+双模型隔离（自带本地协议桩）
├── docs/                    # 测试结果日志、SSE 原始报文、第二阶段接入说明
├── 测试记录.md               # 逐项测试结果（已测 / 未测 / 无法测）
├── install.bat              # 一键安装（Windows）
├── start.bat                # 一键启动（Windows）
├── .env / .env.example
├── requirements.txt
└── README.md
```

---

## 三、3 分钟跑起来（Windows）

### 方式 A：双击脚本（最省事）

1. 双击 **`一键启动-local.bat`** —— 自动检查/创建 `.venv`，安装 `requirements.txt` 与 `requirements-executor.txt`，生成 `.env`，然后启动。
2. 浏览器打开 **<http://127.0.0.1:8000/>** —— 直接就是你的前端页面。
3. 也可以先双击 **`install.bat`** 单独装环境，再双击 **`一键启动-local.bat`**。

### 方式 B：命令行（推荐理解每一步）

在 `houduan` 目录下打开 PowerShell：

```powershell
# 1) 创建虚拟环境
python -m venv .venv

# 2) 激活（每次新开窗口都要执行）
.\.venv\Scripts\Activate.ps1
#    如果提示“禁止运行脚本”，先执行：
#    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3) 安装依赖
pip install -r requirements.txt
#    下载慢可以用国内源：
#    pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4) 复制配置文件（只需一次）
copy .env.example .env

# 5) 启动
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

> `--reload` 是开发模式：改代码自动重启。正式跑可以去掉。

### 怎么判断“真的启动成功”？

三个信号，任意一个都行：

1. 控制台出现：
   ```
   INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
   2026-12-19 ... app | 金融计量分析多模型 Agent 后端 v0.9.2 已启动
   ```
2. 浏览器打开 <http://127.0.0.1:8000/api/health>，看到：
   ```json
   {"status":"ok","database":true,"upload":true,"executor":true,"models_online":0,...}
   ```
   `status: ok` 表示 API、数据库、上传目录、Python 执行器都正常。
3. 浏览器打开 <http://127.0.0.1:8000/docs>，能看到全部接口（Swagger 页面，可以直接点“Try it out”调试）。

---

## 四、连接你现有的前端

你的前端已经是**同源相对路径**（`/api/...`），所以只要用后端托管就能直接连通：

- 前端文件放在 `houduan/static/index.html`（已经放好了，和你给的 `index(5).html` 逐字节一致）；
- 访问 <http://127.0.0.1:8000/> 即可。

**不要**直接双击 `index.html` 用 `file://` 打开：
浏览器会把它当作跨域，`POST /api/files` 等请求会被拦，页面顶部会提示这一点。

如果你想把前端放到别的端口（例如 VS Code Live Server），有两种做法：

1. 在前端里设置 `window.FMA_API_BASE = "http://127.0.0.1:8000"`（在 `index.html` 的最前面加一行脚本）；
2. 或者浏览器控制台执行 `localStorage.setItem("fma.api_base","http://127.0.0.1:8000")` 后刷新。

后端默认允许跨域（`.env` 的 `CORS_ORIGINS=*`），这两种方式都能通。

---

## 五、走一遍完整流程（上传 → 提交 → 看结果）

1. 打开 <http://127.0.0.1:8000/>。
2. 在“题目”区域输入例如：`请使用 CAPM 模型分析该数据，估计 beta 并检验显著性。`
3. 上传一个数据文件（`数据样例/capm_monthly.csv` 就可以）。上传成功后应立刻看到**表头与前面几行数据**——这就是后端解析出来的预览。
4. 勾选模型（豆包 / Kimi / DeepSeek / 通义千问）。
5. 点“开始分析”。
6. 页面会出现任务编号 `EXP20261219-0001`，状态先 `queued` 再 `running`，随后变成 `failed`，并给出原因（未配置 API Key）。**这是预期行为，代表后端真的跑到了那一步。**
7. 左侧“历史记录”里能看到这条任务；刷新页面、重启后端都还在。

管理员后台：

1. 点右上角 **“管理后台”**；
2. 账号 `admin`，密码 `admin123456`（来自 `.env` 的 `ADMIN_USERNAME / ADMIN_PASSWORD`，**请尽快改掉**）；
3. 可以看概览、规则版本、模型目录、评测集。

---

## 六、配置项（`.env`）

改完 `.env` 必须**重启后端**才生效。

| 配置 | 默认 | 说明 |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | 只用 `python -m uvicorn ... --port` 时以命令行为准 |
| `DATABASE_URL` | 空 | 空 = `data/app.db`；也可填 `sqlite:///D:/xxx/app.db` |
| `UPLOAD_DIR` | 空 | 空 = `uploads/` |
| `MAX_UPLOAD_SIZE_MB` | `50` | 单文件上限，超过直接 413 |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | `admin` / `admin123456` | **只在第一次启动时创建管理员**；之后改这里不会改密码 |
| `USER_TOKEN_TTL_DAYS` | `30` | 普通用户会话有效期（会自动滑动续期） |
| `ADMIN_TOKEN_TTL_HOURS` | `12` | 管理员凭证有效期 |
| `STREAM_TICKET_TTL_SECONDS` | `60` | SSE 一次性票据有效期（规范要求 ≤60） |
| `CORS_ORIGINS` | `*` | 多个来源用英文逗号分隔 |
| `EXECUTOR_ENABLED` / `EXECUTOR_TIMEOUT_SECONDS` | `true` / `60` | Python 执行器开关与超时 |
| `WORKER_THREADS` / `WORKER_POLL_SECONDS` | `2` / `1` | 后台任务并发与轮询间隔 |
| `DOUBAO_API_KEY` 等 | 空 | **密钥只放这里**，数据库和前端都拿不到 |
| `DOUBAO_MODEL` / `KIMI_MODEL` / `DEEPSEEK_MODEL` / `QWEN_MODEL` | 见 `.env.example` | **第二阶段新增**：真正发给 API 的 `model` 参数。豆包必须填 Ark 推理接入点 ID（`ep-xxxx`）或具体模型名，填 `Doubao-pro` 会 400 |
| `LLM_TIMEOUT_SECONDS` | `90` | 单次调用读超时。代码生成输出长，不建议小于 60 |
| `LLM_MAX_RETRIES` | `2` | **仅传输层**重试（429 / 5xx / 超时 / 断网），不是"代码报错重写" |
| `LLM_RETRY_BACKOFF_SECONDS` | `1.5` | 退避基数，实际等待指数增长 + 抖动，上限 15 秒 |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.2` / `4096` | 代码生成建议低温；`max_tokens` 太小会截断代码（会写进调用记录） |
| `LLM_FAKE` / `LLM_FAKE_MODE` | `false` / `ok` | **仅测试用**假适配器，生产/演示必须 `false`，否则拿到的不是真实模型生成的代码 |

换了管理员密码怎么办？两种办法：

- 简单粗暴：停服务 → 删除 `data/app.db` → 改 `.env` → 重启（会清空所有任务，慎用）；
- 或者在 `.env` 里改 `ADMIN_PASSWORD` 后，用 Python 重置（后续版本可加“修改密码”接口，本阶段未提供）。

---

## 七、数据存在哪、怎么备份

| 内容 | 位置 |
| --- | --- |
| 数据库（任务、文件元数据、规则、评测、账号） | `data/app.db`（另有 `-wal` / `-shm` 是 SQLite 正常文件） |
| 用户上传的原始文件 | `uploads/u<用户ID>/file_xxxxxxxx.csv` |
| 日志 | 控制台输出（用 `start.bat` 时在窗口里） |

- **备份**：停服务 → 复制整个 `data/` 与 `uploads/` 两个文件夹。
- **清空重来**：停服务 → 删除 `data/app.db*` 和 `uploads/` 下的内容 → 重启（会自动重建表与初始数据）。
- 数据库里存的是**相对路径**（如 `u1/file_ab12cd34.csv`），所以整个目录搬家不会断。

---

## 八、API 接口说明

所有接口前缀 `/api`。带 🔒 表示需要 `Authorization: Bearer <token>`。

### 1. 健康检查
`GET /api/health`（无需凭证）

```json
{
  "status": "ok", "ok": true, "api": "ok", "version": "0.9.2",
  "database": true, "upload": true, "executor": true,
  "executor_info": {"python": "3.13.16", "detail": "自检通过", "duration_ms": 466, "enabled": true},
  "models_online": 0, "models_total": 4,
  "storage": {"upload_dir": "...\\uploads", "max_upload_mb": 50}
}
```
`status` 只有数据库、上传目录、执行器三项都正常才是 `ok`，否则 `degraded`。

### 2. 身份
| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/auth/session` | 签发普通用户会话，body `{}` → `{token, expires_in, user}` |
| POST | `/api/auth/login` | 管理员登录 `{username,password}` → `{token, user}`；错误 401 |
| GET 🔒 | `/api/auth/me` | 返回 `{user:{id,name,role,roles}}` |
| POST 🔒 | `/api/auth/logout` | 注销当前令牌 |

普通用户令牌以 `usr_` 开头，管理员以 `adm_` 开头，二者不能互相替代。

### 3. 文件
| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST 🔒 | `/api/files` | `multipart/form-data`：`file` + `kind`(question/data/eval) |
| GET 🔒 | `/api/files/{file_id}` | 元数据（仅本人或管理员） |
| DELETE 🔒 | `/api/files/{file_id}` | 被任务/评测引用时返回 409 |

上传成功返回：

```json
{
  "file_id": "file_ab12cd34", "name": "capm_monthly.csv", "size": 1070, "format": "csv",
  "kind": "data", "rows": 30, "cols": 4, "missing": 0,
  "columns": ["date","ret","mkt_ret","rf"],
  "preview": {"headers": [...], "rows": [[...],[...]]},
  "sheet": "", "encoding": "utf-8", "sha256": "...", "note": "已解析 CSV"
}
```

错误码：`400` 格式/文件名不合法、`413` 超过大小上限、`401` 无凭证、`403` 无权访问、`404` 文件不存在。

### 4. 实验任务
| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST 🔒 | `/api/experiment` | 创建任务（普通用户凭证） |
| GET 🔒 | `/api/experiment/{id}` | 任务快照（本人或管理员） |
| GET 🔒 | `/api/experiments?page=&size=&admin=1` | 历史列表；`admin=1` 需管理员。A14 起新增可选筛选 `&q=&status=&model=&outcome=`，响应追加 `filters` 与 items 的 `title/outcome/record_state/validation_status/retries/model_ids/record_available`（旧字段不变） |
| POST 🔒 | `/api/experiment/{id}/cancel` | 取消（仅未结束的任务） |
| DELETE 🔒 | `/api/experiment/{id}` | 删除（仅管理员） |
| GET 🔒 | `/api/experiment/{id}/stream` | SSE（Bearer 头） |
| POST 🔒 | `/api/experiment/{id}/stream-ticket` | 生成 60 秒一次性票据 |
| GET | `/api/experiment/{id}/stream?ticket=xxx` | EventSource 降级路径 |
| GET 🔒 | `/api/experiment/{id}/record` | **A14 新增**：完整实验记录（12 区块，仅本人或管理员） |
| POST 🔒 | `/api/experiment/{id}/record/verify-files` | **A14 新增**：重算该实验数据文件 SHA-256，返回 `{ok,items,checked,mismatch,missing}` |
| GET 🔒 | `/api/experiment/{id}/export` | **A14 新增**：导出单次实验记录 JSON（`<id>-record.json`，`Cache-Control: no-store`，不含任何密钥） |

创建请求（与前端一致）：

```json
{
  "question": {"text": "请使用 CAPM 模型分析数据", "file_id": ""},
  "data_files": [{"file_id": "file_ab12cd34", "name": "capm_monthly.csv", "format": "csv", "size": 1070}],
  "models": ["doubao", "kimi"],
  "options": {"max_retries": 3}
}
```

返回：

```json
{"experiment_id": "EXP20261219-0001", "status": "queued", "created_at": "2026-12-19T16:31:20+08:00"}
```

任务快照（截取关键字段）：

```json
{
  "experiment_id": "EXP20261219-0001", "status": "failed",
  "question": {"text": "...", "file": null},
  "data_files": [{"file_id": "file_ab12cd34", "name": "capm_monthly.csv", "format": "csv",
                  "rows": 30, "cols": 4, "columns": ["date","ret","mkt_ret","rf"]}],
  "models": [{
    "model_id": "doubao", "model_name": "豆包", "status": "failed",
    "steps": [{"key":"accept","label":"接收用户任务","status":"done","message":"...","duration_ms":null},
              {"key":"generate_code","label":"大模型生成 Python 代码","status":"err","message":"未配置 API Key"},
              {"key":"execute_code","status":"skipped"}],
    "attempts": [], "answer": "", "metrics": [], "error": "模型 豆包 未配置 API Key（...）"
  }],
  "error": "模型 豆包 未配置 API Key ..."
}
```

步骤 `key` 与前端 `STEPS` 完全一致：`accept / read_data / load_rules / generate_code / execute_code / inspect / fix_code / validate / finalize`。

### 5. SSE 事件

```
id: EXP20261219-0001-000004
event: step
data: {"step":{"key":"load_rules","label":"加载后台规则","status":"done","message":"已加载：答题规则 v1…"}}
```

- 事件类型：`snapshot`、`step`、`attempt`、`model`、`progress`、`validation`、`done`、`error`
- `id` 形如 `EXP...-000004`，**存库后生成**，重连不会变、不会重复执行
- 连接时先收到一条 `snapshot`；任务终止后收到 `done` 并自动结束响应
- 每 15 秒发一次 `: keep-alive` 注释防超时；单连接最长 30 分钟
- 只允许**普通用户凭证（本人）/ 管理员**连接；URL 里的票据 60 秒、一次性、绑定任务与身份

### 6. 模型 / 规则 / 后台 / 评测

| 方法 | 路径 | 权限 | 说明 |
| --- | --- | --- | --- |
| GET | `/api/models` | 公开 | 列表；`?admin=1` 需管理员并额外返回 `key_configured` |
| POST/PATCH/DELETE | `/api/models[/{id}]` | 管理员 | 模型增改删 |
| POST | `/api/models/{id}/check` | 管理员 | 真实探测（无密钥返回 `unconfigured`） |
| GET | `/api/rules` | 管理员 | 四类规则 + 版本历史 |
| PUT | `/api/rules/{key}` | 管理员 | 更新并自动升版本（v1→v2），记录历史 |
| GET | `/api/admin/overview` | 管理员 | 模型/服务/任务/规则/评测统计 |
| GET | `/api/eval/items` | 管理员 | 分页 + 搜索 + 统计 |
| POST | `/api/eval/items` | 管理员 | 新增/覆盖 |
| POST | `/api/eval/items/import` | 管理员 | 批量导入（兼容题库模板字段） |
| DELETE | `/api/eval/items/{id}` | 管理员 | 删除 |
| POST | `/api/eval/run` | 管理员 | 创建评测任务，202 + `task_id`，随后 `failed` 并说明未接入 |
| GET | `/api/eval/tasks` `?system=&limit=1` | 管理员 | 最近任务 |
| GET | `/api/eval/tasks/{task_id}` | 管理员 | 任务详情 |
| GET | `/api/eval/results?system=` | 管理员 | 结果列表（当前为空，`accuracy: null`） |

---

## 九、安全设计要点（为什么这样写）

1. **密钥只在后端**：`DOUBAO_API_KEY` 等只从环境变量读取，数据库里没有密钥字段，接口也不会返回。
2. **文件名不参与路径**：服务器上的文件名固定是 `file_id + 扩展名`；用户提交的 `../../x.csv` 只会变成展示名 `x.csv`，落盘仍在自己目录里。
3. **逐接口鉴权**：任务/文件都校验 `owner_user_id`；管理员接口返回 403 而不是 401（401 会让前端误以为登录态失效）。
4. **上传三重校验**：扩展名白名单 → 边写边计数（超 50MB 立刻中断并删临时文件）→ 落盘后校验最终路径确实在 `uploads/` 内。
5. **有引用的文件不许删**：任务或评测题引用了该文件就返回 409，避免历史记录断链。
6. **重启不丢数据**：SQLite 文件持久化；重启时把上次没跑完的 `queued/running` 任务标成 `error` 并写明「服务重启，任务已中断」，不伪装成功。
7. **SSE 不用长期 Token 放 URL**：EventSource 走 60 秒一次性票据，用完即废。

---

## 十、测试

后端**已经真实运行并测试**，不是静态检查。

```powershell
# 终端 1：启动（用 8011 端口避免和你自己开的 8000 冲突）
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8011

# 终端 2：跑接口测试（99 项）
.\.venv\Scripts\python.exe tests\test_api.py

# 重启服务后，跑持久化测试（12 项）
.\.venv\Scripts\python.exe tests\test_persistence.py

# 第二阶段：模型调用模块离线单测（54 项，不联网、不花钱）
.\.venv\Scripts\python.exe tests\test_llm_unit.py

# 第二阶段：调用链路端到端测试（35 项，自己拉起临时后端 + 假适配器）
.\.venv\Scripts\python.exe tests\test_llm_e2e.py

# 第二阶段：真实网络连通性/鉴权分支探测（用无效 Key，不消耗额度）
.\.venv\Scripts\python.exe tools\real_llm_probe.py

# 第二阶段：独立验收（81 项，自带本地协议桩，不需要 Key、不花钱）
.\.venv\Scripts\python.exe tools\acceptance_phase2.py

# 第二阶段：真实模型调用验收（会真实消耗 token，需要先在 .env 填 Key）
.\.venv\Scripts\python.exe tools\real_llm_check.py --model kimi

# A11 自动纠错：单测（99 项）+ 端到端 10 场景（90 项，真实执行 + 桩模型）
.\.venv\Scripts\python.exe tests\test_repair.py
.\.venv\Scripts\python.exe tests\test_fix_e2e.py

# A12 独立校验：单测（115 项，含 11 个需求场景）+ 端到端 7 组（53 项，真实执行）
.\.venv\Scripts\python.exe tests\test_validation.py
.\.venv\Scripts\python.exe tests\test_validation_e2e.py

# A12 真实联调（真实 API + 真实执行 + 真实独立重算，会消耗 token）
.\.venv\Scripts\python.exe tools\real_validation_check.py --model deepseek --scenario all
```

当前结果：**99 / 99**、**12 / 12**、**54 / 54**、**35 / 35**、**81 / 81** 全部通过；
A11 **99 / 99**、**90 / 90**，A12 **115 / 115**、**53 / 53**，A11/A10 回归 **90 / 90**、**64 / 64**、**104 / 104**、**128 / 128**、**12 / 12**、**82 / 82** 全部通过。
真实在线调用：**四家全部跑通**（DeepSeek 123 行 / Kimi 107 行 / 通义 86 行 / 豆包 180 行，
均为 HTTP 200，见 `docs/第二阶段-真实调用结果.md` 第五节）。
逐项验收结论见 `docs/第二阶段-验收报告.md`，实现细节见 `docs/第二阶段-模型调用模块.md`，
原始记录见 `测试记录.md`。

---

## 十一、常见报错怎么排查

| 现象 | 原因 / 解决 |
| --- | --- |
| `'uvicorn' 不是内部或外部命令` | 没激活虚拟环境，或没用 `.venv\Scripts\python.exe -m uvicorn` |
| `Error: [Errno 10048] address already in use` | 8000 被占用：换 `--port 8011`，或 `netstat -ano \| findstr :8000` 找到 PID 后结束进程 |
| 页面能开，但上传报“Failed to fetch” | 前端不是从后端端口打开的（`file://` 或别的端口）。用 <http://127.0.0.1:8000/> |
| 上传返回 413 | 文件超过 `MAX_UPLOAD_SIZE_MB`，改 `.env` 后重启 |
| 上传返回 400「不支持的文件格式」 | 扩展名不在白名单；数据文件支持 csv/xlsx/xls/dta/txt/json，题目支持 pdf/docx/doc/txt/md |
| 上传返回 400「文件缺少扩展名」 | 文件名没有后缀，重命名后再传 |
| 提交任务返回 400 | 题目少于 8 字且没传题目文件、没选模型、数据文件不属于你、模型被停用，看 `detail` 即可 |
| 提交任务返回 403「无权使用文件」 | 文件是另一个用户/另一个浏览器会话上传的。刷新页面重新上传，或清掉 localStorage 里的 `fma.user_token` 再试 |
| 任务一直是 `queued` | 后台线程没起来（极少见）。看控制台有无 `任务执行器已启动`；重启服务，历史 `queued` 会被标成 `error` 并提示重新提交 |
| 任务 `failed` 提示未配置 API Key | 在 `.env` 填 `DOUBAO_API_KEY` 等并重启。注意：第二阶段之后这里会**真的去调模型**，不会再出现"调用尚未实现" |
| 任务 `failed` 提示「鉴权失败」 | Key 无效/过期/无权访问该模型。模型状态会被置为 `offline`（前端禁用），改完 `.env` 重启后调一次 `POST /api/models/{id}/check` 恢复 |
| 任务 `failed` 提示「拒绝请求 400/404」 | 多半是 `*_MODEL` 填错：豆包必须是 `ep-` 开头的接入点 ID 或具体模型名，填 `Doubao-pro` 必 400 |
| 任务 `failed` 提示「被限流」 | 触发厂商限流。`LLM_MAX_RETRIES` 已含退避重试，稍后再提交，或换模型 |
| 任务 `failed` 提示「返回格式异常 / 未返回可执行代码」 | 模型没按约定给代码。原文存在 `model_calls` 表（`raw_text`），日志里也有节选 |
| 任务 `failed` 但提示「已生成 N 行代码…执行器将在第三阶段接入」 | **正常**：代码真的生成了，`attempts[0].code` 可以直接看；本阶段按要求不执行 |
| SSE 页面不更新 | 看浏览器 Network 里 `/stream` 是否 200；若 401 说明票据过期/已用过，刷新页面重试。后端每 15 秒会发 keep-alive |
| `ModuleNotFoundError: No module named 'app'` | 必须在 `houduan` 目录下启动（`app` 是相对包） |
| Excel 报 `Missing optional dependency 'openpyxl'` | `pip install openpyxl xlrd` |
| 数据库 `database is locked` | 同时开了很多写操作；关掉多余进程重启即可（已启用 WAL，正常不会出现） |
| 中文乱码 | 用 PowerShell 时先 `$env:PYTHONIOENCODING='utf-8'`；`.env` 请用 UTF-8 保存 |

---

## 十二、下一步接什么（给你留的接口）

第二阶段已完成「模型 → 代码」，第三阶段要接的是「代码 → 真实结果」：

1. `app/services/runner.py` 里 `generate_code` 全部成功之后的位置：把 `attempts[0].code` 交给
   `app/services/executor.py` 的 `run_python(...)` 执行（它已支持超时、输出捕获、临时工作目录）；
2. 解析 stdout 里的 `RESULT_JSON: {...}`（提示词已经约定好这个格式），把指标写入
   `ModelRun.metrics_json`、答案写入 `answer`，`attempts[0]` 原地补齐 `stdout/stderr/exit_code`；
3. 任务状态按结果改 `succeeded / partial / failed`，把 `execute_code` 及其后步骤置为真实状态；
4. 第四阶段再做「执行报错 → 带着 stderr 让模型改代码，最多 3 次」的决策循环
   （`model_calls` 的 `attempt_no` 与 `ModelRun.attempts_json` 已经按这个用法设计）；
5. 第五阶段做独立校验与多模型对比，评测部分新增评分器写 `EvalResult`，`accuracy` 自然就有了。

这些都属于「执行/决策/校验」层，**不影响已经跑通的接口契约**。


---

## A9：Python 代码执行器

任务跑到第 5 步时，会真正执行模型生成的代码，并把真实的 stdout / stderr / 退出码 / 耗时写回数据库。

- 主入口：`app/services/executor.py` 的 `run_code(code, files=[DataFile(...)], experiment_id=..., timeout=...)`
- 返回：`status`（success / failed / timeout / infra_error / disabled）、`stdout`、`stderr`、`exit_code`、`duration_ms`、`error`
- 数据文件：按「计划文件名」复制进 `data/exec_work/{实验号}_{随机}` 工作目录；同名文件会在**生成代码之前**就确定成 `data.csv` / `data__2.csv`，并把这个真实清单写进代码生成与决策提示词（不再出现「静默改名、模型仍按原名读」）；只读原始文件；结束即清理
- 三种取值（`EXECUTOR_MODE`）：
  - `docker`（**默认**，`.env` 当前取值）：容器隔离（`--network none`、`--read-only`、只挂任务工作目录、`--cap-drop ALL`、no-new-privileges、非 root 10001、内存/CPU/进程数/输出上限）。演示与交付用它
  - `local`：本机子进程 + Python 审计钩子。**不是沙箱**——实测 `os.stat`/`os.path.getsize` 这类元信息读取拦不住、`ctypes` 只在 Python 层被拦（C 层可绕过），因此必须同时设 `EXECUTOR_ALLOW_INSECURE_LOCAL=true` 才允许运行，否则直接 `infra_error / insecure_local_disabled`
  - 硬规则：选 docker 但 Docker 不可用 → 直接 `infra_error`，**不会自动降级到 local**；其它任何取值一律按 docker 处理
- 执行环境依赖：`requirements-executor.txt`（pandas / numpy / scipy / statsmodels / linearmodels / arch / matplotlib），Docker 镜像见 `docker/`

```powershell
# 0) 默认就是 docker：先装好 Docker Desktop 并构建镜像
docker\build-executor.bat
#    没有 Docker 时任务会在 execute_code 停成 infra_error（不会降级到 local）

# 1) 本机开发调试（不是沙箱，明确放行才跑）：装执行环境依赖 + 打开放行开关
.\.venv\Scripts\python.exe -m pip install -r requirements-executor.txt
#    .env: EXECUTOR_MODE=local 且 EXECUTOR_ALLOW_INSECURE_LOCAL=true，然后重启后端

# 2) 执行器单测（104 项，真实子进程执行）
.\.venv\Scripts\python.exe tests\test_executor.py

# 3) 真实联调：真实模型生成代码 + 执行器运行
.\.venv\Scripts\python.exe tools\real_exec_check.py --model deepseek
```

文档：`docs/A9-Python执行器.md`（接口与安全边界）、`docs/A9-测试报告.md`（全部测试结果）、`docker/README.md`（Docker 全流程）。

本阶段不做：A10 决策循环、A11 自动纠错、A12 独立校验、A13 结果输出、A14 运行记录。
因此任务终态最多是 `partial`：代码跑了、输出是真的，但没有最终答案与校验。


---

## A10：决策循环模块（执行完 → 让模型判断任务是否完成）

第 5 步执行完，会把「原始题目（用户输入的文本 **+** 上传的题目文件正文）+ 本次可用数据文件清单 + 本次代码 + 真实执行日志」发回**生成这段代码的同一个模型**，
让它只输出一个 JSON：`completed`（做完了）或 `needs_revision`（需要修正）。

- 主入口：`app/services/decision.py` 的 `decide_for_run(db, run=..., experiment=..., rules=..., attempt=..., data_files=...)`
- 题目来源：统一由 `app/services/question_context.py` 解析（代码生成与决策共用同一份结果），只输入文本、只上传题目文件、两者同时提供都支持；题目为空/文件读不出/文件为空时**不让模型猜**，直接给出 `question_missing` / `question_file_missing` / `question_file_empty` 并判决策失败
- 返回 `DecisionResult`：`ok`、`decision`、`reason`、`evidence`、`missing_requirements`、`confidence`、`warnings`、
  `call_status`（ok/error）、`parse_status`（ok/invalid）、`error_code`、`raw_text`、`usage`、`latency_ms`
- 提示词：`prompts.py` 的 `DECISION_SYSTEM_PROMPT` + `build_decision_messages()`，版本 `decision-v2`
- 落库：写进 `ModelRun.attempts_json[-1]["decision"]`（**不改表结构**），另在 `model_calls` 留一条 `purpose=decide`
- 步骤：`inspect` 就是决策步骤 → `done`（判断成功）/ `err`（判断失败）/ `skipped`（没有可判断的日志，**含 infra_error：执行环境故障不进入完成度判断**）
- 解析纪律：不是合法 JSON、字段缺失、取值非法 → 一律判「决策失败」，**绝不默认 completed**
- 请求纪律：`strict_params=True`，`DECISION_TEMPERATURE` / `DECISION_MAX_TOKENS` 优先于厂商默认值（Kimi 只接受 `temperature=1`，此时用厂商值并写 warning 留痕）；`DECISION_MAX_RETRIES` 默认 0，避免单次决策长时间等待

```powershell
# 决策模块单测（128 项，固定响应桩，不联网；含题目文件/空题目/infra_error 不进决策）
.\.venv\Scripts\python.exe tests\test_decision.py

# 端到端（64 项，本地桩模型服务，真实执行 + 真实 HTTP 决策）
.\.venv\Scripts\python.exe tests\test_decision_e2e.py

# 同名数据文件与耗时拆分（12 项）
.\.venv\Scripts\python.exe tests\test_runner_files.py

# 真实模型联调（需要 .env 里的真实 Key + 后端在跑）
.\.venv\Scripts\python.exe tools\real_decision_check.py --model deepseek
```

文档：`docs/A10-决策循环模块.md`（设计、JSON 契约、接口说明）、`docs/A10-测试报告.md`（全部测试结果与真实联调记录）。

本阶段（A10 交付时）不做：A11 自动纠错——已在下一节实现，判 `needs_revision` 后会自动改代码并重跑；A12 独立校验、A13 结果输出、A14 运行记录仍未实现。
任务终态仍是 `partial`：执行日志是真的、判断也是真的，但还没有最终答案与独立校验。


---

## A11：自动纠错（代码报错 / 任务没完成 → 模型改代码 → A9 重跑 → A10 再判）

初次执行失败（代码报错、超时）或 A10 判 `needs_revision` 且属于"改代码能解决"的缺项时，
把**这次执行的真实错误与上下文**发回**生成这段代码的同一个模型**，让它输出一份完整可执行的新代码，
再交给 A9 真实执行、再让 A10 重新判断，最多重试 3 次。

- 入口：`app/services/repair_service.py`（额度钳制、解析、闸门、调用）+ `app/services/runner.py` 的 `_run_corrections()`
- 修复提示词：`prompts.py` 的 `FIX_SYSTEM_PROMPT` / `build_fix_messages()`，版本 `fix-v1`，与首轮生成提示词完全独立
- 返回契约：`{"status":"repaired|cannot_repair","code","explanation","changed_points","unresolved_issues"}`
  空响应 / 非 JSON / 只给解释没给代码 / 代码语法不过 / 输出被 token 上限截断 → 一律拒绝，**绝不把无效响应交给执行器**
- 额度：`HARD_MAX_RETRIES=3`（代码硬上限）、`FIX_MAX_RETRIES`、请求里的 `options.max_retries` 三者取最小；初次不算重试，故最多 4 次执行、3 次修复请求
- 不修：Docker 不可用、执行器系统错误、API Key 无效、限流、网络故障、数据文件真的缺失、决策失败的场景
- 记录：每次执行新增一条 `attempts_json` 记录（代码、stdout/stderr、exit_code、修复说明与改动点、A10 决策、耗时、时间），首次代码不覆盖；`model_calls.purpose=fix_code` 可查修复请求原文与响应
- 前端：复用 `fix_code` 步骤与已有 `attempts[]` 渲染，未改接口契约

```powershell
.\.venv\Scripts\python.exe tests\test_repair.py      # 99 项：额度/解析/闸门/提示词/调用分支/多模型隔离
.\.venv\Scripts\python.exe tests\test_fix_e2e.py     # 90 项：本地桩服务 + 真实执行，覆盖需求书 10 场景
.\.venv\Scripts\python.exe tools\real_fix_check.py --model deepseek --scenario 10 --save docs\evidence\x.json
```

文档：`docs/A11-自动纠错.md`、`docs/A11-测试报告.md`。
本阶段不做：A12 独立校验、A13 结果输出、A14 运行记录。

