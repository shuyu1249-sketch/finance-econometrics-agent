# A9 执行环境：Docker 模式启动说明（Windows + Docker Desktop）

执行器有两种模式，由 `.env` 的 `EXECUTOR_MODE` 决定，**不会自动切换**：

| 模式 | 隔离强度 | 适用场景 |
| --- | --- | --- |
| `local`（默认） | 同一台机器上的子进程 + 审计钩子（挡越界读写 / 联网 / 起子进程） | 本机开发、自动化测试。**不是内核级沙箱** |
| `docker` | 容器隔离：断网、只挂载工作目录、内存/CPU/进程数受限、`--read-only`、非 root | 演示、交给别人用、跑不可信代码 |

> 硬规则：`EXECUTOR_MODE=docker` 但 Docker 不可用时，执行器返回 `infra_error` 并中止，
> **不会偷偷退回 local 模式**。

## 一、装 Docker Desktop

1. 下载：https://www.docker.com/products/docker-desktop/
2. 安装时勾选 **Use WSL 2 based engine**（推荐），装完重启电脑。
3. 启动 Docker Desktop，等右下角托盘图标变成 **Running**（绿色）。
4. 验证：在 PowerShell 里执行

   ```powershell
   docker version
   docker run --rm hello-world
   ```

   两条都能正常输出，说明守护进程在跑。

> 如果 `docker version` 报 `cannot connect to the Docker daemon`，就是 Docker Desktop 没启动。

## 二、构建执行器镜像

在 `houduan` 目录下：

```powershell
docker build -f docker/executor.Dockerfile -t fma-executor:py313 .
```

或直接双击 `docker\build-executor.bat`（会自动检查 Docker、构建、自检）。

镜像里只有 pandas / numpy / scipy / statsmodels / linearmodels / arch / matplotlib
和一套中文字体，**没有任何后端依赖，也没有 .env 和密钥**。

## 三、切换后端到 docker 模式

编辑 `houduan\.env`：

```ini
EXECUTOR_MODE=docker
EXECUTOR_DOCKER_IMAGE=fma-executor:py313
EXECUTOR_TIMEOUT_SECONDS=120
EXECUTOR_MEMORY_MB=1024
EXECUTOR_CPUS=1.0
EXECUTOR_PIDS_LIMIT=128
```

重启后端，然后打开前端或访问 `GET /api/health`，
`executor_info.mode` 应该显示 `docker`，`executor: true`。

## 四、容器是怎么起的（执行器内部拼的命令）

```bash
docker run --rm --name fma-exec-xxxx \
  --network none \
  --memory 1024m --memory-swap 1024m \
  --cpus 1.0 \
  --pids-limit 128 \
  --cap-drop ALL --security-opt no-new-privileges \
  --read-only --tmpfs /tmp:rw,size=64m \
  -e PYTHONIOENCODING=utf-8 -e MPLBACKEND=Agg -e HOME=/tmp \
  -v "<本次实验工作目录>:/work" \
  -w /work \
  fma-executor:py313 \
  python -X utf8 -I -B /work/main.py
```

逐条对应本阶段的安全要求：

- `--network none`：断网，模型代码无法外传数据、无法下载东西；
- `-v 工作目录:/work`：**只**挂载本次实验的目录，看不到别的用户/实验，也看不到宿主机其它路径；
- `--read-only` + `--tmpfs /tmp`：根文件系统只读，只有 `/tmp` 可写（matplotlib 缓存放这儿）；
- `--memory / --cpus / --pids-limit`：内存、CPU、进程数受限，防止死循环吃满机器；
- `--cap-drop ALL` + `no-new-privileges`：去掉所有 Linux capability，禁止提权；
- 非 root 用户（uid 10001）+ `python -I`：不读用户 site-packages、不读环境变量里的 PYTHON* 配置；
- 超时由宿主机计时，到点 `docker kill`，不会留下僵尸容器（`--rm`）。

## 五、常见问题

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `docker: command not found` | 没装 Docker Desktop 或没加进 PATH | 重装并重启终端 |
| `error during connect` | Docker Desktop 没启动 | 启动后等 Running |
| 执行返回 `infra_error / docker_run_failed`（exit 125） | 镜像还没构建 | 跑 `docker\build-executor.bat` |
| 镜像构建时 pip 超时 | 网络访问 PyPI 慢 | 配置 Docker 代理或国内镜像源后重试 |
| 容器里中文画图是方块 | 字体缺失 | 镜像已装 `fonts-wqy-zenhei`，自定义镜像请保留该包 |
