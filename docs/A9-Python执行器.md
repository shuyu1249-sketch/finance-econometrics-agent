# A9：Python 代码执行器

> **验收后修复（最新状态请先读 `docs/A9-A10-修复报告.md`）**：默认执行模式已改为 `docker`；`local` 必须显式 `EXECUTOR_ALLOW_INSECURE_LOCAL=true` 才允许运行且明确标注「不是沙箱」；数据文件名改为「先生成计划名、再落盘」，同名不再静默改名；删除死代码 `run_python`；`stdout_bytes` / `stderr_bytes` 已写入 attempts。本文档 1.1 节提到的 `run_python(code)` 是历史形态，现已移除。

> 一句话：**给一段模型生成的代码 + 本次实验的数据文件，在独立环境里真跑，把真实 stdout / stderr / 退出码 / 耗时原样返回。**
> 不做纠错、不做重试、不判断结果对不对——那些是 A10~A12。

## 一、先看现状：原来有什么、缺什么

### 1.1 原项目已有的（本阶段保留，未重写）

| 模块 | 原有能力 |
| --- | --- |
| `app/services/executor.py` | 一个约 100 行的基础版：`run_python(code)` 写临时脚本 → `subprocess` 跑 → 捕获 stdout/stderr/退出码/耗时 → 超时杀掉；`self_test()` 供健康检查用 |
| `app/services/file_service.py` | 上传落盘（`uploads/u{id}/{file_id}.{ext}`）、解析元数据（行/列/字段/预览）、`absolute_path()` 带路径穿越校验 |
| `app/services/data_profile.py` | 把上传文件的字段与类型整理成"数据画像"，供提示词使用 |
| `app/services/runner.py` | 后台任务状态机：接收 → 读数据 → 加载规则 → 生成代码；`execute_code` 之前是 **skipped** |
| `app/config.py` | `executor_enabled` / `executor_timeout_seconds` 两个配置项 |

### 1.2 原来缺的（本阶段补上）

1. **执行器不认数据文件**：原来只能跑"裸代码"，模型写的 `pd.read_csv("capm_monthly.csv")` 一定 `FileNotFoundError`。
2. **没有工作目录隔离**：临时目录里只有脚本，没有"每个实验一个独立目录"的概念。
3. **没有 Docker 模式**：只有本机子进程，没有断网、内存/CPU 限制、只读根文件系统。
4. **没有防越界读写/联网**：模型生成的代码可以直接读 `C:\Users\...`、可以联网。
5. **返回值不带状态语义**：只有一个 `ok/timed_out`，区分不出 success / failed / timeout / infra_error。
6. **没有输出截断**：`print` 十万行会把日志和数据库撑爆。
7. **主流程没接**：`execute_code` 永远 skipped，任务终态固定 `failed`。
8. **没有执行环境依赖文件**：scipy / statsmodels / linearmodels / arch / matplotlib 原本一个都没装。

### 1.3 本阶段改动的文件

| 文件 | 类型 | 改了什么 |
| --- | --- | --- |
| `app/services/executor.py` | **重写**（仍是同一个模块） | 数据暂存、工作目录、local/docker 双模式、审计钩子守卫、统一 `ExecResult`、超时强杀、输出截断 |
| `app/services/runner.py` | 修改 | 新增 `_execute_generated()`，把 `execute_code` 从 skipped 变成真实执行；attempt 落真实 stdout/stderr/exit_code；终态按真实结果判定 |
| `app/config.py` | 修改 | 新增 `executor_mode / executor_docker_image / executor_work_dir / executor_local_guard / executor_max_output_kb / executor_keep_artifacts / executor_memory_mb / executor_cpus / executor_pids_limit` + `executor_work_path` |
| `requirements-executor.txt` | 新增 | 执行环境专用依赖（只含分析库） |
| `docker/executor.Dockerfile` | 新增 | 执行器镜像 |
| `docker/build-executor.bat` | 新增 | Windows 一键构建 + 自检 |
| `docker/README.md` | 新增 | Docker Desktop 安装、构建、切换、常见问题 |
| `tools/make_test_data.py` | 新增 | 生成真实 CSV / XLSX / DTA 测试数据 |
| `tests/test_executor.py` | 新增 | 77 项执行器测试（真实执行） |
| `tools/real_exec_check.py` | 新增 | 真实模型 + 真实执行联调脚本 |
| `tests/test_llm_e2e.py`、`tools/acceptance_phase2.py` | 修改断言 | 旧断言写的是"不执行代码"，改成断言真实执行结果（不是放宽标准，是目标变了） |
| `.env`、`.env.example` | 修改 | 新增 `EXECUTOR_*` 配置项 |

**未改动**：数据库结构、任何 API 路径与字段、前端页面、`app/services/llm/*`（A8 模型调用）、`file_service`、认证与 SSE。

## 二、执行器怎么用（A10 直接调用这个函数）

```python
from app.services.executor import run_code, DataFile

result = run_code(
    code,                                        # 模型生成的完整源码，原样执行
    files=[DataFile("capm_monthly.csv", path)],  # 本次实验的数据文件（原始名 + 服务器路径）
    experiment_id="EXP20261220-0016",            # 只用于给工作目录命名，便于排查
    timeout=120,                                 # 秒；默认取 EXECUTOR_TIMEOUT_SECONDS
    mode="local",                                # local / docker；默认取 EXECUTOR_MODE
)
```

也可以传元组：`files=[("capm_monthly.csv", path)]`。

### 2.1 返回结构 `ExecResult`

| 字段 | 含义 |
| --- | --- |
| `status` | `success` / `failed` / `timeout` / `infra_error` / `disabled` |
| `exit_code` | 真实退出码；超时或启动失败为 `None` |
| `stdout` / `stderr` | 真实输出（各自按 `EXECUTOR_MAX_OUTPUT_KB` 截断） |
| `duration_ms` | 真实耗时 |
| `error` | 失败原因（人话）；成功时为空 |
| `error_code` | 机器可读：`timeout` / `nonzero_exit` / `file_missing` / `file_type` / `file_copy` / `empty_code` / `docker_unavailable` / `docker_run_failed` / `spawn_failed` / `prepare_failed` / `disabled` |
| `mode` | 本次实际使用的模式 |
| `files` | 真正被放进工作目录的文件名（代码里就按这些名字读） |
| `stdout_bytes` / `stderr_bytes` / `truncated` | 原始字节数与是否截断 |
| `workdir` | 仅在 `EXECUTOR_KEEP_ARTIFACTS=true` 时非空 |
| `as_dict()` | 落库 / 回前端用的字典 |

### 2.2 在 runner 里怎么接的

```
generate_code（A8）→ 代码写进 attempts[0].code
        ↓
execute_code（A9）→ run_code(code, files=[...], experiment_id=...)
        ↓
attempts[0] 补齐：stdout / stderr / exit_code / status / exec_mode / exec_duration_ms
run.status：succeeded / failed / timeout / error
        ↓
inspect / fix_code / validate / finalize → 一律 skipped（A10~A13 未实现）
任务终态：全部模型跑通 = partial（不是 succeeded，因为还没有最终答案与校验）
```

## 三、数据文件是怎么给到模型代码的

1. 从数据库取本次实验 `role="data"` 的上传记录 → `file_service.absolute_path()` 拿到真实路径；
2. 新建工作目录 `data/exec_work/{实验号}_{8位随机}`；
3. **复制**（不是移动）数据文件进去，保持原始文件名；
4. 同名文件自动改名 `name__2.csv`，不会互相覆盖；
5. 文件名先过 `sanitize_filename()`：`../../etc/passwd.csv` → `passwd.csv`，路径穿越写不出去；
6. 只接受 `csv/xlsx/xls/dta/txt/json`，其它后缀直接拒绝（`error_code=file_type`）；
7. 执行结束 `rmtree` 整个工作目录；原始文件全程只读，sha256 不变（有测试）。

## 四、两种执行模式与安全边界

| | `local` | `docker` |
| --- | --- | --- |
| 隔离 | 子进程 + Python 审计钩子 | 容器 |
| 断网 | 钩子拦 `socket.*` / `urllib.Request` | `--network none` |
| 越界读写 | 钩子按白名单拦（工作目录 + Python 自身目录 + TEMP） | 只挂载工作目录 |
| 资源限制 | 无（只能靠超时） | `--memory` / `--cpus` / `--pids-limit` |
| 提权 | — | `--cap-drop ALL` + `no-new-privileges` + 非 root |
| 结论 | **开发测试可用，不是真沙箱** | 演示 / 交付 / 跑不可信代码用它 |

**硬规则**：`EXECUTOR_MODE=docker` 但 Docker 不可用 → 直接 `infra_error`，**绝不自动降级到 local**（有专门测试）。
反之，`local` 模式下 Docker 装不装都不影响。

local 模式的钩子做了什么（`_GUARD_SOURCE`）：

- `open` 事件：写操作只允许落在工作目录；读操作只允许工作目录 + `sys.prefix` / `sys.base_prefix` / `TEMP`（否则 pandas 都 import 不了）；
- `socket.connect` / `socket.getaddrinfo` / `urllib.Request` → `PermissionError`；
- `subprocess.Popen` / `os.system` / `os.exec*` / `os.spawn*` / `os.startfile` → `PermissionError`；
- 诚实说明：这是 Python 层钩子，挡不住 `ctypes` 之类刻意绕过的手法，所以生产请用 docker。

## 五、配置项（`.env`）

```ini
EXECUTOR_ENABLED=true
EXECUTOR_TIMEOUT_SECONDS=120
EXECUTOR_MODE=local              # local / docker
EXECUTOR_DOCKER_IMAGE=fma-executor:py313
EXECUTOR_LOCAL_GUARD=true
EXECUTOR_MAX_OUTPUT_KB=64
EXECUTOR_KEEP_ARTIFACTS=false
EXECUTOR_MEMORY_MB=1024
EXECUTOR_CPUS=1.0
EXECUTOR_PIDS_LIMIT=128
```

Docker 模式的安装与构建见 `docker/README.md`（Windows + Docker Desktop 全流程 + 常见问题）。

## 六、本阶段刻意没做的事

| 编号 | 功能 | 状态 |
| --- | --- | --- |
| A10 | 决策循环（执行日志回喂模型、判断是否完成） | 未做，`inspect` 步骤如实 skipped |
| A11 | 自动纠错（失败后让模型改代码、最多 3 次） | 未做，`retries=0`，`fix_code` skipped |
| A12 | 独立校验（变量/指标/结果正确性） | 未做，`validate` skipped |
| A13 | 结果输出与前端展示改造 | 未做，前端未改一行 |
| A14 | 运行历史/版本管理 | 未做，未改数据库结构 |

执行器只保证"**跑过、输出是真的**"，不保证"**算得对**"。
