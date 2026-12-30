"""Python 代码执行器（A9）：真实运行模型生成的代码，并把真实结果原样返回。

本模块只做一件事：**给一段代码 + 本次实验的数据文件，执行，返回真实结果**。
不做纠错、不做重试、不判断结果对不对（那是 A10~A12 的事）。

三条硬约束：
1. 绝不 exec()：模型生成的代码是不可信输入，一律起独立进程（local）或容器（docker）跑。
2. 绝不编造：stdout / stderr / exit_code / duration 全部来自真实子进程；失败就是失败。
3. 绝不降级：配置成 docker 而 Docker 不可用时返回 infra_error，不会偷偷改成 local。

公开接口（A10 直接调用）：
    from app.services.executor import run_code, DataFile

    result = run_code(
        code,                                  # 模型生成的完整 Python 源码
        files=[DataFile("capm_monthly.csv", path)],   # 本次实验的数据文件
        experiment_id="EXP20260701-0001",
        timeout=60,
    )
    result.status      # success / failed / timeout / infra_error / disabled
    result.stdout      # 真实标准输出
    result.stderr      # 真实错误输出
    result.exit_code   # 真实退出码（超时 / 启动失败时为 None）
    result.duration_ms # 真实耗时
    result.error       # 失败原因（人话）
    result.as_dict()   # 落库 / 回给前端用的字典

隔离能力说明（诚实版）：
- docker 模式：容器内只挂载本次实验的工作目录，`--network none` 断网，
  内存 / CPU / 进程数受限，是真正的隔离；
- local 模式：同一台机器上的子进程，靠审计钩子（audit hook）尽力阻断
  “越界读写 + 联网 + 起子进程”，但**不是内核级沙箱**，
  只用于本机开发与自动化测试。生产/演示请用 docker 模式。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from app.config import settings
from app.utils.text import sanitize_filename

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# 状态常量（与前端/数据库约定）
# --------------------------------------------------------------------------
STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"
STATUS_TIMEOUT = "timeout"
STATUS_INFRA_ERROR = "infra_error"
STATUS_DISABLED = "disabled"

MODE_LOCAL = "local"
MODE_DOCKER = "docker"

# 两种模式的安全差异（启动预检、/api/health 与文档共用同一份措辞，避免各处说法不一致）
SECURITY_NOTES = {
    MODE_DOCKER: (
        "docker 模式（默认，安全边界）：每次执行新建一次性容器，只挂载本次任务的工作目录到 /work，"
        "--network none 断网，非 root 用户（10001），--read-only 只读根文件系统，cap-drop ALL、"
        "no-new-privileges，并限制内存/CPU/进程数/文件大小；容器结束 --rm 删除。"
    ),
    MODE_LOCAL: (
        "local 模式（不是沙箱）：代码以普通子进程在宿主机上执行，"
        "隔离仅靠 Python 审计钩子（拦危险模块与越界路径）+ 超时 + 输出上限，"
        "无法阻止恶意代码读写/删除本机文件，也没有网络隔离。仅允许在本机开发/自动化测试中"
        "显式打开 EXECUTOR_ALLOW_INSECURE_LOCAL=true 后使用。"
    ),
}

# 只允许写进执行环境的文件格式（与上传白名单一致的数据格式）
DATA_EXTS = {"csv", "xlsx", "xls", "dta", "txt", "json"}

# 明确不传给执行环境的环境变量（防止密钥泄漏）
_SECRET_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "DATABASE_URL", "COOKIE")


class ExecutorError(Exception):
    """执行器自身的错误（参数不合法、文件缺失等），会被 run_code 转成 ExecResult。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class DataFile:
    """一个要放进执行工作目录的数据文件：原始文件名 + 服务器上的真实路径。

    target_name：本次执行里**实际使用**的文件名。同名冲突时由 plan_data_names()
    提前算出（例如 name.csv / name__2.csv），代码生成与决策阶段拿到的就是这个名字，
    避免“执行器悄悄改名、模型还按原名读”的问题。
    """

    name: str
    path: str | Path
    target_name: str = ""

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.target_name = (self.target_name or "").strip()


@dataclass
class ExecResult:
    """一次执行的完整结果。字段名与 A10/前端约定一致。"""

    status: str
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    error: str = ""
    error_code: str = ""
    mode: str = ""
    experiment_id: str = ""
    python: str = ""
    # 本次真正放进工作目录的文件名（代码里就是按这些名字读数据）
    files: list[str] = field(default_factory=list)
    # 工作目录（默认执行后清理，置空；仅 keep_artifacts=true 时保留路径）
    workdir: str = ""
    stdout_bytes: int = 0
    stderr_bytes: int = 0
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.status == STATUS_SUCCESS and self.exit_code == 0

    @property
    def timed_out(self) -> bool:
        return self.status == STATUS_TIMEOUT

    def as_dict(self) -> dict:
        """落库 / 回前端用的字典（不含任何服务器绝对路径残留）。"""
        return {
            "status": self.status,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "error_code": self.error_code,
            "mode": self.mode,
            "files": list(self.files),
            "stdout_bytes": self.stdout_bytes,
            "stderr_bytes": self.stderr_bytes,
            "truncated": self.truncated,
        }


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _limit_bytes() -> int:
    return max(1, int(settings.executor_max_output_kb)) * 1024


def _decode(raw: bytes | None) -> str:
    """把子进程输出解码成 str。

    优先按 UTF-8（执行进程用 `-X utf8` 启动，正常就是 UTF-8）；
    模型代码若自己往 stdout 写 GBK 字节，再按本机默认编码兜底，最后才 replace，
    绝不因为编码问题把真实输出丢掉。
    """
    data = raw or b""
    if not data:
        return ""
    for enc in ("utf-8", sys.getfilesystemencoding() or "utf-8", "gb18030"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _clip(text: str | None) -> tuple[str, int, bool]:
    """按字节上限截断输出，返回 (文本, 原始字节数, 是否截断)。

    按字符数近似：先用 utf-8 编码长度判断，超限时二分找到不超过上限的位置。
    """
    raw = text or ""
    if not raw:
        return "", 0, False
    data = raw.encode("utf-8", errors="replace")
    size = len(data)
    limit = _limit_bytes()
    if size <= limit:
        return raw, size, False
    # 结果 JSON 固定在脚本最后一行输出，只保留头部会把 RESULT_JSON 整个丢掉
    # （Q013 实测 60,224 字符输出被截断后 A12 解析不到任何指标）。
    # 头尾都保留：头部放执行过程/表格，尾部专门保住 RESULT_JSON 与 traceback。
    head_bytes = max(1024, int(limit * 0.55))
    tail_bytes = max(1024, limit - head_bytes)
    head = data[:head_bytes].decode("utf-8", errors="ignore")
    tail = data[-tail_bytes:].decode("utf-8", errors="ignore")
    omitted = max(0, size - head_bytes - tail_bytes)
    return (
        head
        + f"\n…（中间省略 {omitted} 字节；输出共 {size} 字节，超过 {settings.executor_max_output_kb} KB 上限）…\n"
        + tail,
        size,
        True,
    )


def _sandbox_env(workdir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """构造给执行进程的环境变量：只给运行必需的，绝不带密钥。"""
    env = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        # matplotlib 必须非交互式后端，否则无显示环境会直接崩
        "MPLBACKEND": "Agg",
        # 让 matplotlib 的字体缓存放进工作目录，避免写用户目录
        "MPLCONFIGDIR": str(workdir / ".mplconfig"),
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "TEMP": str(workdir),
        "TMP": str(workdir),
    }
    for key, value in (extra or {}).items():
        if any(hint in key.upper() for hint in _SECRET_HINTS):
            # 即使调用方误传，也绝不把密钥送进执行环境
            continue
        env[str(key)] = str(value)
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    """强杀执行进程及其子进程（Windows 用 taskkill /T，POSIX 用进程组）。"""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=15,
            )
        else:
            import signal

            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _python_version() -> str:
    return sys.version.split()[0]


# --------------------------------------------------------------------------
# 工作目录与数据文件暂存
# --------------------------------------------------------------------------
def new_workdir(experiment_id: str = "") -> Path:
    """在配置的根目录下建一个本次执行专用的空目录。"""
    root = settings.executor_work_path
    sub = sanitize_filename(experiment_id, fallback="adhoc") if experiment_id else "adhoc"
    workdir = root / f"{sub}_{uuid.uuid4().hex[:8]}"
    workdir.mkdir(parents=True, exist_ok=False)
    return workdir


def _unique_name(name: str, used: set[str]) -> str:
    """同名文件不覆盖：第二个变成 name__2.ext。"""
    if name not in used:
        used.add(name)
        return name
    stem, dot, suffix = name.rpartition(".")
    if not dot:
        stem, suffix = name, ""
    index = 2
    while True:
        candidate = f"{stem}__{index}.{suffix}" if suffix else f"{stem}__{index}"
        if candidate not in used:
            used.add(candidate)
            return candidate
        index += 1


def plan_data_names(names: Sequence[str]) -> list[str]:
    """预先算出每个数据文件在执行工作目录里的真实文件名。

    与 stage_data_files 用**同一套规则**（sanitize_filename + _unique_name），
    所以调用方可以先把这份清单交给代码生成 / 决策阶段，再由执行器按同一份清单落盘，
    不会出现“模型看到 name.csv、实际存成 name__2.csv”的错位。
    """
    used: set[str] = set()
    return [_unique_name(sanitize_filename(n, fallback="data.csv"), used) for n in names]


def stage_data_files(
    files: Iterable[DataFile], workdir: Path, targets: Sequence[str] | None = None
) -> list[str]:
    """把数据文件复制进工作目录。

    - 只读复制：绝不移动/修改用户上传的原始文件；
    - 优先使用调用方给定的 target_name（plan_data_names 的结果），保证文件名与提示词一致；
    - 未给 target_name 时退回自动改名（name__2.csv），仍然不会有静默覆盖；
    - 只允许数据格式，且必须真的存在，否则抛 ExecutorError。
    """
    staged: list[str] = []
    used: set[str] = set()
    planned = list(targets or [])
    for index, item in enumerate(files or []):
        safe = sanitize_filename(item.target_name or item.name, fallback="data.csv")
        ext = safe.rsplit(".", 1)[-1].lower() if "." in safe else ""
        if ext not in DATA_EXTS:
            raise ExecutorError(
                "file_type", f"不支持放进执行环境的文件类型：{safe}（仅支持 {', '.join(sorted(DATA_EXTS))}）"
            )
        src = Path(item.path)
        if not src.exists() or not src.is_file():
            raise ExecutorError("file_missing", f"数据文件不存在或不是文件：{item.name}")
        if index < len(planned) and planned[index]:
            target_name = sanitize_filename(planned[index], fallback="data.csv")
            if target_name in used:  # 计划本身重复 = 调用方 bug，直接报错，不静默改名
                raise ExecutorError("file_name", f"执行文件清单出现重复文件名：{target_name}")
        else:
            target_name = _unique_name(safe, used)
        used.add(target_name)
        target = workdir / target_name
        try:
            shutil.copyfile(src, target)
        except OSError as exc:
            raise ExecutorError("file_copy", f"复制数据文件失败：{item.name}（{exc}）") from exc
        staged.append(target_name)
    return staged


# --------------------------------------------------------------------------
# local 模式的审计钩子守卫
# --------------------------------------------------------------------------
_GUARD_SOURCE = r'''
"""执行器守卫（自动生成，勿修改）：阻断越界读写、联网、起子进程与 ctypes 绕过。

说明：这是 Python 层审计钩子，只是 local 开发模式下的一层额外防护，
**不是内核级沙箱，不能作为安全边界**。真正需要隔离时必须用 docker 模式。
"""
import os
import sys

_WORKDIR = os.path.realpath(sys.argv[1])
_ALLOW = [_WORKDIR]
for _p in (sys.base_prefix, sys.prefix, os.environ.get("TEMP") or ""):
    if _p:
        try:
            _ALLOW.append(os.path.realpath(_p))
        except OSError:
            pass
_ALLOW = tuple(dict.fromkeys(_ALLOW))

# 完全不看路径、直接禁止的事件
_BLOCKED_EVENTS = {
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.gethostbyaddr",
    "socket.sethostname",
    "urllib.Request",
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.startfile",
    "os.fork",
    "os.forkpty",
    "pty.spawn",
    "os.kill",
    "os.killpg",
    # ctypes 可以在 Python 层绕过所有文件检查，直接拒绝加载动态库
    # （numpy / pandas / statsmodels 的正常计算不依赖 ctypes.dlopen）
    "ctypes.dlopen",
    "ctypes.dlsym",
    "ctypes.dlsym/handle",
    "ctypes.call_function",
}

# 带一个或多个路径参数的事件：每个路径都必须落在允许目录内
_PATH_EVENTS = {
    "os.remove": (0,),
    "os.rmdir": (0,),
    "os.mkdir": (0,),
    "os.chdir": (0,),
    "os.chmod": (0,),
    "os.chown": (0,),
    "os.truncate": (0,),
    "os.utime": (0,),
    "os.listdir": (0,),
    "os.scandir": (0,),
    # 只读元信息也算越界：os.path.getsize / exists 走的就是 os.stat
    "os.stat": (0,),
    "os.lstat": (0,),
    "os.access": (0,),
    "os.readlink": (0,),
    "os.statvfs": (0,),
    "os.link": (0, 1),
    "os.symlink": (0, 1),
    "os.rename": (0, 1),
}


def _allowed(path) -> bool:
    if path is None:
        return True
    if isinstance(path, int):
        return True
    try:
        raw = os.fsdecode(path)
    except Exception:
        return True
    if not raw:
        return True
    try:
        real = os.path.realpath(raw)
    except Exception:
        return False
    return any(real == root or real.startswith(root + os.sep) for root in _ALLOW)


def _hook(event, args):
    if event in _BLOCKED_EVENTS:
        raise PermissionError(
            f"执行环境禁止的操作：{event}（模型生成的代码不允许联网、启动外部进程或加载动态库）"
        )
    indexes = _PATH_EVENTS.get(event)
    if indexes:
        seq = list(args or ())
        for index in indexes:
            if index >= len(seq):
                continue
            if not _allowed(seq[index]):
                raise PermissionError(
                    f"执行环境禁止在工作目录之外执行 {event}：{seq[index]}"
                )
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        writing = False
        if isinstance(mode, str) and any(ch in mode for ch in "wax+"):
            writing = True
        if not writing and isinstance(flags, int):
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and not _allowed(path):
            raise PermissionError(
                f"执行环境禁止写工作目录之外的文件：{path}"
            )
        if not _allowed(path):
            raise PermissionError(
                f"执行环境禁止读取工作目录之外的文件：{path}"
            )


# 先把 ctypes 载入（numpy / pandas 导入时会用到 ctypes 的 kernel32 初始化），
# 再装审计钩子；否则守卫会把这个初始化误当成模型代码行为而整段拒绝。
try:
    import ctypes  # noqa: F401
except Exception:
    pass

sys.addaudithook(_hook)

_script = sys.argv[2]
sys.argv = [_script]
with open(_script, "rb") as _fh:
    _code = compile(_fh.read(), _script, "exec")
exec(_code, {"__name__": "__main__", "__file__": _script, "__builtins__": __builtins__})
'''


# --------------------------------------------------------------------------
# 执行：local
# --------------------------------------------------------------------------
def _run_local(
    script: Path,
    workdir: Path,
    timeout: int,
    *,
    guard: bool,
    env_extra: dict[str, str] | None = None,
) -> ExecResult:
    started = time.time()
    env = _sandbox_env(workdir, env_extra)
    if guard:
        guard_file = workdir / "_fma_guard.py"
        guard_file.write_text(_GUARD_SOURCE, encoding="utf-8")
        cmd = [sys.executable, "-X", "utf8", "-I", "-B", str(guard_file), str(workdir), str(script)]
    else:
        cmd = [sys.executable, "-X", "utf8", "-I", "-B", str(script)]

    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    else:
        kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **kwargs,
        )
    except OSError as exc:
        return ExecResult(
            status=STATUS_INFRA_ERROR,
            duration_ms=int((time.time() - started) * 1000),
            error=f"无法启动 Python 解释器：{exc}",
            error_code="spawn_failed",
            mode=MODE_LOCAL,
            python=_python_version(),
        )

    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            out, err = proc.communicate(timeout=10)
        except Exception:
            out, err = b"", b""
        timed_out = True

    duration = int((time.time() - started) * 1000)
    stdout, out_bytes, t1 = _clip(_decode(out))
    stderr, err_bytes, t2 = _clip(_decode(err))

    if timed_out:
        return ExecResult(
            status=STATUS_TIMEOUT,
            exit_code=None,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration,
            error=f"执行超时（超过 {timeout} 秒，已强制终止进程）",
            error_code="timeout",
            mode=MODE_LOCAL,
            python=_python_version(),
            stdout_bytes=out_bytes,
            stderr_bytes=err_bytes,
            truncated=t1 or t2,
        )

    code = proc.returncode
    status = STATUS_SUCCESS if code == 0 else STATUS_FAILED
    return ExecResult(
        status=status,
        exit_code=code,
        stdout=stdout,
        stderr=stderr,
        duration_ms=duration,
        error="" if code == 0 else f"进程以非零状态退出（exit_code={code}）",
        error_code="" if code == 0 else "nonzero_exit",
        mode=MODE_LOCAL,
        python=_python_version(),
        stdout_bytes=out_bytes,
        stderr_bytes=err_bytes,
        truncated=t1 or t2,
    )


# --------------------------------------------------------------------------
# 执行：docker
# --------------------------------------------------------------------------
def docker_available() -> tuple[bool, str]:
    """探测 Docker 是否真的可用（要连得上 daemon，不只是装了 CLI）。"""
    exe = shutil.which("docker")
    if not exe:
        return False, "未找到 docker 命令（未安装 Docker Desktop 或未加入 PATH）"
    try:
        proc = subprocess.run(
            [exe, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception as exc:
        return False, f"调用 docker 失败：{exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, f"Docker 守护进程不可用：{detail[-1] if detail else '未知原因'}"
    return True, (proc.stdout or "").strip()


def docker_args(mount: str, work: str, name: str, timeout: int) -> list[str]:
    """docker run 的隔离参数（单独抽出来，方便测试逐条断言，不需要真的装 Docker）。

    隔离要点：
    - 只挂载本次任务的工作目录到 /work（不挂项目目录、不挂用户目录、不挂 docker.sock）；
    - --network none：容器内无网络（也拿不到宿主网络的 DNS）；
    - --read-only + 仅 /work 与 /tmp(tmpfs) 可写；
    - 非 root（镜像内置 uid 10001），--cap-drop ALL、no-new-privileges、禁止提权；
    - 内存 / CPU / 进程数 / 文件大小限制，避免把宿主机资源吃光。
    """
    image = settings.executor_docker_image
    return [
        shutil.which("docker") or "docker",
        "run",
        "--rm",
        "--init",
        "--name",
        name,
        "--network",
        "none",
        "--user",
        settings.executor_docker_user or "10001:10001",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        str(max(16, int(settings.executor_pids_limit))),
        "--memory",
        f"{max(128, int(settings.executor_memory_mb))}m",
        "--memory-swap",
        f"{max(128, int(settings.executor_memory_mb))}m",
        "--cpus",
        str(max(0.1, float(settings.executor_cpus))),
        "--ulimit",
        "nofile=256:256",
        "--stop-timeout",
        str(max(1, min(10, timeout))),
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "-e",
        "PYTHONIOENCODING=utf-8",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "MPLBACKEND=Agg",
        "-e",
        "MPLCONFIGDIR=/tmp/.mplconfig",
        "-e",
        "HOME=/tmp",
        "-v",
        mount,
        "-w",
        work,
        image,
        "python",
        "-X",
        "utf8",
        "-I",
        "-B",
        f"{work}/main.py",
    ]


def _docker_rm(name: str) -> None:
    """清理临时容器（--rm 正常退出时会自己删；超时/异常时兜底）。"""
    try:
        subprocess.run(
            [shutil.which("docker") or "docker", "rm", "-f", name],
            capture_output=True,
            timeout=30,
        )
    except Exception:  # pragma: no cover - 清理失败不影响结果判定
        pass


def _run_docker(script: Path, workdir: Path, timeout: int) -> ExecResult:
    started = time.time()
    ok, detail = docker_available()
    if not ok:
        return ExecResult(
            status=STATUS_INFRA_ERROR,
            duration_ms=int((time.time() - started) * 1000),
            error=(
                "执行器配置为 docker 模式，但当前环境没有可用的 Docker："
                f"{detail}。为避免用不安全的本地模式顶替，本次执行已中止。"
                "请启动 Docker Desktop 并构建执行镜像（docker\\build-executor.bat）。"
                "只有在确认接受风险时，才可显式设置 EXECUTOR_MODE=local 且 "
                "EXECUTOR_ALLOW_INSECURE_LOCAL=true 做开发调试。"
            ),
            error_code="docker_unavailable",
            mode=MODE_DOCKER,
            python=_python_version(),
        )

    name = f"fma-exec-{uuid.uuid4().hex[:12]}"
    mount, work = _docker_mount(workdir)
    cmd = docker_args(mount, work, name, timeout)

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **(dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else {}),
        )
    except OSError as exc:
        return ExecResult(
            status=STATUS_INFRA_ERROR,
            duration_ms=int((time.time() - started) * 1000),
            error=f"无法启动 docker 容器：{exc}",
            error_code="spawn_failed",
            mode=MODE_DOCKER,
        )

    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        _docker_rm(name)
        try:
            out, err = proc.communicate(timeout=15)
        except Exception:
            out, err = b"", b""
        timed_out = True
    finally:
        # 正常退出也兜底清理一次，防止容器残留（--rm 已删时该命令只是无害的 no-op）
        _docker_rm(name)

    duration = int((time.time() - started) * 1000)
    stdout, out_bytes, t1 = _clip(_decode(out))
    stderr, err_bytes, t2 = _clip(_decode(err))

    if timed_out:
        return ExecResult(
            status=STATUS_TIMEOUT,
            exit_code=None,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration,
            error=f"容器执行超时（超过 {timeout} 秒，已 kill 容器）",
            error_code="timeout",
            mode=MODE_DOCKER,
            stdout_bytes=out_bytes,
            stderr_bytes=err_bytes,
            truncated=t1 or t2,
        )

    code = proc.returncode
    # 125 = docker 自身报错（镜像不存在、参数错误等），不是用户代码的问题
    if code == 125:
        return ExecResult(
            status=STATUS_INFRA_ERROR,
            exit_code=code,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration,
            error=(
                f"Docker 无法启动容器（exit_code=125），通常是镜像 {settings.executor_docker_image} "
                "还没构建。请先运行 docker\\build-executor.bat。"
            ),
            error_code="docker_run_failed",
            mode=MODE_DOCKER,
            stdout_bytes=out_bytes,
            stderr_bytes=err_bytes,
            truncated=t1 or t2,
        )

    return ExecResult(
        status=STATUS_SUCCESS if code == 0 else STATUS_FAILED,
        exit_code=code,
        stdout=stdout,
        stderr=stderr,
        duration_ms=duration,
        error="" if code == 0 else f"容器内进程以非零状态退出（exit_code={code}）",
        error_code="" if code == 0 else "nonzero_exit",
        mode=MODE_DOCKER,
        stdout_bytes=out_bytes,
        stderr_bytes=err_bytes,
        truncated=t1 or t2,
    )


def _docker_mount(workdir: Path) -> tuple[str, str]:
    """Windows 的 Docker Desktop 需要 C:\\a\\b 形式的挂载串，Linux 用绝对路径。"""
    resolved = workdir.resolve()
    if os.name == "nt":
        return f"{resolved}:/work", "/work"
    return f"{resolved}:/work", "/work"


# --------------------------------------------------------------------------
# 统一入口
# --------------------------------------------------------------------------
def resolve_mode(mode: str | None = None) -> str:
    """解析执行模式。只有明确写 local 才是 local，其它任何取值都按 docker 处理。"""
    raw = (mode or settings.executor_mode or MODE_DOCKER).strip().lower()
    return MODE_LOCAL if raw == MODE_LOCAL else MODE_DOCKER


def run_code(
    code: str,
    *,
    files: Sequence[DataFile | tuple[str, str | Path]] | None = None,
    experiment_id: str = "",
    timeout: int | None = None,
    mode: str | None = None,
    keep_artifacts: bool | None = None,
    env_extra: dict[str, str] | None = None,
) -> ExecResult:
    """执行一段 Python 代码，返回真实执行结果。

    参数：
        code           模型生成的完整源码（原样执行，不改一个字符）
        files          [(原始文件名, 服务器路径), ...] 或 [DataFile(...)]；会被复制进工作目录
        experiment_id  本次实验号（只用于给工作目录命名，便于排查）
        timeout        秒；默认取 EXECUTOR_TIMEOUT_SECONDS
        mode           "local" / "docker"；默认取 EXECUTOR_MODE
        keep_artifacts 执行完是否保留工作目录（默认按配置清理）
    """
    if not settings.executor_enabled:
        return ExecResult(
            status=STATUS_DISABLED,
            error="执行器已在配置中禁用（EXECUTOR_ENABLED=false）",
            error_code="disabled",
            mode=resolve_mode(mode),
        )
    if not isinstance(code, str) or not code.strip():
        return ExecResult(
            status=STATUS_FAILED,
            error="没有可执行的代码（代码为空）",
            error_code="empty_code",
            mode=resolve_mode(mode),
        )

    timeout = int(timeout or settings.executor_timeout_seconds)
    keep = settings.executor_keep_artifacts if keep_artifacts is None else bool(keep_artifacts)
    run_mode = resolve_mode(mode)

    # 安全闸门：local 模式不是沙箱，必须显式承认风险才允许运行，绝不作为 docker 的自动降级
    if run_mode == MODE_LOCAL and not settings.executor_allow_insecure_local:
        return ExecResult(
            status=STATUS_INFRA_ERROR,
            error=(
                "已拒绝在 local 模式执行模型生成的代码：local 是普通子进程，"
                "文件访问限制只靠 Python 审计钩子，无法作为安全沙箱。"
                "请使用 docker 模式（EXECUTOR_MODE=docker，默认）；"
                "如确需在开发机上临时调试，请同时设置 EXECUTOR_ALLOW_INSECURE_LOCAL=true，"
                "并理解模型代码可能读写/删除本机文件的风险。"
            ),
            error_code="insecure_local_disabled",
            mode=run_mode,
            experiment_id=experiment_id,
            python=_python_version(),
        )

    normalised: list[DataFile] = []
    for item in files or []:
        if isinstance(item, DataFile):
            normalised.append(item)
        else:
            name, path = item
            normalised.append(DataFile(str(name), path))

    workdir = new_workdir(experiment_id)
    started = time.time()
    result: ExecResult | None = None
    try:
        staged = stage_data_files(
            normalised, workdir, targets=[item.target_name for item in normalised] or None
        )
        script = workdir / "main.py"
        # 原样写入，不做任何“美化”或改写；换行/缩进/中文都由 utf-8 保证
        script.write_text(code, encoding="utf-8")

        if run_mode == MODE_DOCKER:
            result = _run_docker(script, workdir, timeout)
        else:
            # 只有显式允许（EXECUTOR_ALLOW_INSECURE_LOCAL=true）才可能走到这里
            logger.warning(
                "以 local 模式执行模型生成的代码（非沙箱，仅开发调试）：experiment=%s workdir=%s",
                experiment_id,
                workdir,
            )
            result = _run_local(
                script,
                workdir,
                timeout,
                guard=bool(settings.executor_local_guard),
                env_extra=env_extra,
            )

        result.files = staged
        result.experiment_id = experiment_id
        if not result.python:
            result.python = _python_version()
        # 兜底：极少数分支忘了记耗时
        if not result.duration_ms:
            result.duration_ms = int((time.time() - started) * 1000)
        return result
    except ExecutorError as exc:
        return ExecResult(
            status=STATUS_FAILED,
            duration_ms=int((time.time() - started) * 1000),
            error=exc.message,
            error_code=exc.code,
            mode=run_mode,
            experiment_id=experiment_id,
            python=_python_version(),
        )
    except OSError as exc:
        return ExecResult(
            status=STATUS_INFRA_ERROR,
            duration_ms=int((time.time() - started) * 1000),
            error=f"执行环境准备失败：{exc}",
            error_code="prepare_failed",
            mode=run_mode,
            experiment_id=experiment_id,
        )
    finally:
        if keep:
            # 需要排查时保留目录，并把路径带回去
            if result is not None:
                result.workdir = str(workdir)
        else:
            shutil.rmtree(workdir, ignore_errors=True)


# --------------------------------------------------------------------------
# 自检（健康检查用，结果缓存 30 秒，避免每次请求都起进程）
# --------------------------------------------------------------------------
_self_test_lock = threading.Lock()
_self_test_cache: dict = {
    "at": 0.0,
    "ok": False,
    "detail": "",
    "python": _python_version(),
    "mode": "",
}

# 启动预检缓存（60 秒）：/api/health 会调用，不能每刷一次页面就跑一遍 docker info
_precheck_lock = threading.Lock()
_precheck_cache: dict = {"at": 0.0, "payload": None}


def startup_precheck(force: bool = False) -> dict:
    """启动时的执行器预检（验收修复 P2-2）。

    只做**检查与提示**，绝不自动改配置、绝不自动降级：
    - docker 模式但 Docker 不可用：服务照常启动，但所有执行都会返回 infra_error，
      明确提示用户装 Docker / 构建镜像，或者由用户自己显式改 local；
    - local 模式但没打开 EXECUTOR_ALLOW_INSECURE_LOCAL：执行会被拒绝，同样提示；
    - local 模式且已显式授权：正常运行，但每次启动都打印"不是沙箱"的安全差异说明。

    探测结果缓存 60 秒（`force=True` 强制重探），避免 /api/health 每次都跑 docker info。
    返回结构给 main.py 打日志、给 /api/health 展示，字段只增不改。
    """
    with _precheck_lock:
        age = time.time() - _precheck_cache.get("at", 0)
        if not force and _precheck_cache.get("payload") and age < 60:
            return dict(_precheck_cache["payload"])
    payload = _startup_precheck_uncached()
    with _precheck_lock:
        _precheck_cache["payload"] = dict(payload)
        _precheck_cache["at"] = time.time()
    return payload


def _startup_precheck_uncached() -> dict:
    mode = resolve_mode()
    payload: dict = {
        "enabled": bool(settings.executor_enabled),
        "mode": mode,
        "docker_available": None,
        "docker_detail": "",
        "insecure_local_ack": bool(settings.executor_allow_insecure_local),
        "blocking": False,
        "level": "info",
        "message": "",
        "security": SECURITY_NOTES[mode],
    }
    if not payload["enabled"]:
        payload.update(
            blocking=True,
            level="error",
            message="执行器已在配置中禁用（EXECUTOR_ENABLED=false）：任务可以提交，但不会执行任何代码。",
        )
        return payload

    if mode == MODE_DOCKER:
        ok, detail = docker_available()
        payload["docker_available"] = ok
        payload["docker_detail"] = detail
        if not ok:
            payload.update(
                blocking=True,
                level="error",
                message=(
                    f"执行器配置为 docker 模式（EXECUTOR_MODE=docker，默认且最安全），"
                    f"但当前机器检测不到可用 Docker：{detail}。"
                    "服务已启动，但任何代码执行都会返回 infra_error（docker_unavailable），任务无法完成。"
                    "修复方式：启动 Docker Desktop 并执行 docker\\build-executor.bat 构建执行镜像；"
                    "或者在你明确接受风险后，自己显式设置 EXECUTOR_MODE=local 且 "
                    "EXECUTOR_ALLOW_INSECURE_LOCAL=true。系统不会自动降级到 local。"
                ),
            )
        else:
            payload["message"] = f"执行器预检通过：docker 可用（daemon {detail}）"
        return payload

    # local 模式
    if not settings.executor_allow_insecure_local:
        payload.update(
            blocking=True,
            level="error",
            message=(
                "执行器配置为 local 模式，但没有设置 EXECUTOR_ALLOW_INSECURE_LOCAL=true，"
                "所有执行都会被安全闸门拒绝（insecure_local_disabled）。"
                "建议改回 docker 模式；如确需本机调试，请显式打开该开关并理解风险。"
            ),
        )
        return payload

    payload.update(
        level="warning",
        message=(
            "执行器运行在 local 模式（已显式授权 EXECUTOR_ALLOW_INSECURE_LOCAL=true）。"
            "注意：local 不是沙箱——代码在宿主机子进程里执行，仅靠 Python 审计钩子限制"
            "危险模块与越界路径，无法阻止恶意代码读写本机文件。"
            "docker 模式才是隔离边界（容器内只挂载本次任务目录、--network none、非 root、只读根）。"
        ),
    )
    return payload


def self_test(force: bool = False) -> dict:
    if not settings.executor_enabled:
        return {
            "ok": False,
            "detail": "执行器已在配置中禁用（EXECUTOR_ENABLED=false）",
            "python": _python_version(),
            "mode": resolve_mode(),
        }
    with _self_test_lock:
        age = time.time() - _self_test_cache["at"]
        if not force and age < 30 and _self_test_cache["at"] > 0:
            return dict(_self_test_cache)

    mode = resolve_mode()
    result = run_code(
        "import sys\nprint('executor-ok', sys.version.split()[0])\n",
        timeout=20,
        mode=mode,
        keep_artifacts=False,
    )
    ok = result.ok and "executor-ok" in (result.stdout or "")
    detail_lines = (result.stdout or result.stderr or result.error or "").strip().splitlines()
    if ok:
        detail = f"自检通过（{mode} 模式）"
    elif result.status == STATUS_INFRA_ERROR:
        detail = result.error
    else:
        detail = detail_lines[-1] if detail_lines else "自检失败"
    payload = {
        "ok": ok,
        "detail": detail,
        "python": _python_version(),
        "mode": mode,
        "duration_ms": result.duration_ms,
    }
    with _self_test_lock:
        _self_test_cache.update(payload)
        _self_test_cache["at"] = time.time()
    return payload
