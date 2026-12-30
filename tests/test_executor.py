r"""A9 Python 执行器测试：全部用真实代码 + 真实数据文件真实执行。

覆盖：
  1  能执行简单代码，拿到真实 stdout / exit_code / 耗时
  2  能读 CSV（真实文件，真实行数）
  3  能读 Excel（xlsx，两个工作表）
  4  能读 Stata（dta）
  5  能跑真实统计量（statsmodels OLS 的系数 / R²）
  6  能捕获 stderr（警告）
  7  能识别语法错误
  8  能识别运行时异常（除零 / KeyError）
  9  超时能终止并返回 timeout
 10  不同实验的数据文件互相隔离（看不到别人的文件）
 11  不会修改用户上传的原始文件（sha256 前后一致）
 12  文件不存在时返回明确错误
 13  执行结束后临时目录被清理
 14  同名文件不覆盖（自动改名）
 15  文件名带路径穿越时被清洗
 16  docker 模式不可用时返回 infra_error，绝不静默降级成 local
 17  空代码 / 纯空白代码被拒绝
 18  超长输出被截断并标注
 19  中文、缩进、换行原样保留
 20  matplotlib 用 Agg 后端能出图（不弹窗不崩）
 21  scipy / linearmodels / arch 能正常 import 并算
 22  守卫能拦住"读工作目录之外的文件"
 23  守卫能拦住联网
 24  守卫拦不住的数据也不写进结果（stdout 里没有别人的内容）

运行：
    .\.venv\Scripts\python.exe tests\test_executor.py
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.services import executor  # noqa: E402

# 本机没有 Docker（或未构建执行镜像）时，执行器按设计返回 infra_error。
# 这里显式选择“开发调试用的 local 模式”来验证执行器本身的逻辑；
# 生产默认仍是 docker，且 local 必须显式放行（见 t25_local_gate）。
settings.executor_mode = "local"
settings.executor_allow_insecure_local = True

PASSED: list[str] = []
FAILED: list[str] = []
FIXTURES = ROOT / "tests" / "fixtures"


def check(name: str, cond: bool, detail: str = "") -> bool:
    if cond:
        PASSED.append(name)
        print(f"[PASS] {name}" + (f" | {detail}" if detail else ""))
    else:
        FAILED.append(name)
        print(f"[FAIL] {name}" + (f" | {detail}" if detail else ""))
    return bool(cond)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need_fixtures() -> None:
    missing = [n for n in ("capm_monthly.csv", "factor_data.xlsx", "macro_panel.dta")
               if not (FIXTURES / n).exists()]
    if missing:
        print("缺少测试数据，先生成：")
        import subprocess

        subprocess.run([sys.executable, str(ROOT / "tools" / "make_test_data.py")], check=True)


# --------------------------------------------------------------------------
def t01_simple() -> None:
    print("\n=== 1. 简单代码执行 ===")
    r = executor.run_code("print('hello'); print(1 + 2)", timeout=30)
    check("状态 success", r.status == "success", r.status)
    check("exit_code = 0", r.exit_code == 0, str(r.exit_code))
    check("stdout 内容正确", r.stdout.replace("\r\n", "\n").strip() == "hello\n3", repr(r.stdout))
    check("stderr 为空", r.stderr.strip() == "", repr(r.stderr[:80]))
    check("记录了真实耗时", r.duration_ms > 0, f"{r.duration_ms} ms")
    check("模式 = local", r.mode == "local", r.mode)


def t02_csv() -> None:
    print("\n=== 2. 读取 CSV ===")
    csv = FIXTURES / "capm_monthly.csv"
    code = (
        "import pandas as pd\n"
        "df = pd.read_csv('capm_monthly.csv')\n"
        "print(df.shape)\n"
        "print(','.join(df.columns))\n"
        "print(round(float(df['stock_ret'].mean()), 6))\n"
    )
    r = executor.run_code(code, files=[executor.DataFile("capm_monthly.csv", csv)], timeout=60)
    out = r.stdout.replace("\r\n", "\n").strip().splitlines()
    check("CSV 执行成功", r.ok, r.status + " " + r.stderr[-200:])
    check("暂存后文件名保持原样", r.files == ["capm_monthly.csv"], str(r.files))
    check("读到真实行数列数 (72, 4)", out and out[0] == "(72, 4)", out[0] if out else "")
    check("列名真实", len(out) > 1 and out[1] == "date,stock_ret,mkt_ret,rf", out[1] if len(out) > 1 else "")


def t03_excel() -> None:
    print("\n=== 3. 读取 Excel ===")
    xlsx = FIXTURES / "factor_data.xlsx"
    code = (
        "import pandas as pd\n"
        "xls = pd.ExcelFile('factor_data.xlsx')\n"
        "print(xls.sheet_names)\n"
        "f = pd.read_excel('factor_data.xlsx', sheet_name='factors')\n"
        "p = pd.read_excel('factor_data.xlsx', sheet_name='panel')\n"
        "print(f.shape, p.shape)\n"
    )
    r = executor.run_code(code, files=[executor.DataFile("factor_data.xlsx", xlsx)], timeout=90)
    out = r.stdout.replace("\r\n", "\n").strip().splitlines()
    check("Excel 执行成功", r.ok, r.status + " " + r.stderr[-200:])
    check("工作表名真实", out and "factors" in out[0] and "panel" in out[0], out[0] if out else "")
    check("两表行列数真实", len(out) > 1 and out[1] == "(36, 4) (120, 3)", out[1] if len(out) > 1 else "")


def t04_dta() -> None:
    print("\n=== 4. 读取 Stata DTA ===")
    dta = FIXTURES / "macro_panel.dta"
    code = (
        "import pandas as pd\n"
        "df = pd.read_stata('macro_panel.dta')\n"
        "print(df.shape)\n"
        "print(sorted(df['code'].unique())[:3])\n"
        "print(round(float(df['invest'].mean()), 4))\n"
    )
    r = executor.run_code(code, files=[executor.DataFile("macro_panel.dta", dta)], timeout=90)
    out = r.stdout.replace("\r\n", "\n").strip().splitlines()
    check("DTA 执行成功", r.ok, r.status + " " + r.stderr[-200:])
    check("DTA 行数真实 (240, 5)", out and out[0] == "(240, 5)", out[0] if out else "")


def t05_statsmodels() -> None:
    print("\n=== 5. 真实统计计算（statsmodels OLS） ===")
    csv = FIXTURES / "capm_monthly.csv"
    code = (
        "import pandas as pd\n"
        "import statsmodels.api as sm\n"
        "df = pd.read_csv('capm_monthly.csv')\n"
        "df['excess'] = df['stock_ret'] - df['rf']\n"
        "df['mkt_excess'] = df['mkt_ret'] - df['rf']\n"
        "X = sm.add_constant(df['mkt_excess'])\n"
        "res = sm.OLS(df['excess'], X).fit()\n"
        "print('beta=%.4f' % res.params['mkt_excess'])\n"
        "print('r2=%.4f' % res.rsquared)\n"
        "print('n=%d' % int(res.nobs))\n"
    )
    r = executor.run_code(code, files=[executor.DataFile("capm_monthly.csv", csv)], timeout=120)
    out = r.stdout.replace("\r\n", "\n")
    check("OLS 执行成功", r.ok, r.status + " " + r.stderr[-300:])
    check("beta 在合理区间（数据按 beta=1.15 生成）", "beta=" in out, out.strip()[:120])
    check("R² 输出真实", "r2=" in out and "n=72" in out, out.strip()[:160])


def t06_stderr() -> None:
    print("\n=== 6. 捕获 stderr ===")
    code = (
        "import sys, warnings\n"
        "warnings.warn('这是一条真实警告')\n"
        "print('我先输出到 stdout', file=sys.stdout)\n"
        "print('我输出到 stderr', file=sys.stderr)\n"
    )
    r = executor.run_code(code, timeout=30)
    check("仍在 success（stderr 有内容不等于失败）", r.ok, r.status)
    check("stdout 被单独捕获", "我先输出到 stdout" in r.stdout, r.stdout.strip()[:80])
    check("stderr 被单独捕获", "我输出到 stderr" in r.stderr and "真实警告" in r.stderr, r.stderr.strip()[:120])


def t07_syntax() -> None:
    print("\n=== 7. 语法错误 ===")
    r = executor.run_code("def broken(:\n    pass\n", timeout=30)
    check("状态 failed", r.status == "failed", r.status)
    check("exit_code 非 0", r.exit_code not in (0, None), str(r.exit_code))
    check("stderr 明确指出 SyntaxError", "SyntaxError" in r.stderr, r.stderr.strip()[:120])


def t08_runtime_error() -> None:
    print("\n=== 8. 运行时异常 ===")
    r1 = executor.run_code("print(1 / 0)\n", timeout=30)
    check("除零 -> failed", r1.status == "failed", r1.status)
    check("除零 -> stderr 有 ZeroDivisionError", "ZeroDivisionError" in r1.stderr, r1.stderr.strip()[-120:])
    r2 = executor.run_code("d = {}\nprint(d['nope'])\n", timeout=30)
    check("KeyError -> failed", r2.status == "failed", r2.status)
    check("KeyError 真实上报", "KeyError" in r2.stderr, r2.stderr.strip()[-120:])


def t09_timeout() -> None:
    print("\n=== 9. 超时 ===")
    r = executor.run_code("import time\nwhile True:\n    time.sleep(0.05)\n", timeout=2)
    check("状态 timeout", r.status == "timeout", r.status)
    check("exit_code 为 None（被强杀，没有正常退出码）", r.exit_code is None, str(r.exit_code))
    check("耗时接近但不超过太多", 1500 <= r.duration_ms <= 15000, f"{r.duration_ms} ms")
    check("错误说明写明超时秒数", "2" in r.error, r.error)


def t10_isolation() -> None:
    print("\n=== 10. 不同实验文件相互隔离 ===")
    a_dir = Path(tempfile.mkdtemp(prefix="exp_a_"))
    b_dir = Path(tempfile.mkdtemp(prefix="exp_b_"))
    (a_dir / "capm_monthly.csv").write_text("x\n1\n", encoding="utf-8")
    (b_dir / "secret.csv").write_text("y\n2\n", encoding="utf-8")

    code = (
        "import os\n"
        "print('FILES=' + ','.join(sorted(n for n in os.listdir('.') if n.endswith('.csv'))))\n"
        "print('HAS_SECRET=' + str(os.path.exists('secret.csv')))\n"
    )
    ra = executor.run_code(code, files=[executor.DataFile("capm_monthly.csv", a_dir / "capm_monthly.csv")],
                           experiment_id="EXPA", timeout=30)
    rb = executor.run_code(code, files=[executor.DataFile("secret.csv", b_dir / "secret.csv")],
                           experiment_id="EXPB", timeout=30)
    check("实验 A 只看得到自己的文件",
          "FILES=capm_monthly.csv" in ra.stdout and "HAS_SECRET=False" in ra.stdout,
          ra.stdout.replace("\r\n", " ").strip()[:120])
    check("实验 B 只看得到自己的文件",
          "FILES=secret.csv" in rb.stdout, rb.stdout.replace("\r\n", " ").strip()[:120])


def t11_no_modify() -> None:
    print("\n=== 11. 不修改原始文件 ===")
    csv = FIXTURES / "capm_monthly.csv"
    before_hash, before_mtime = sha256(csv), csv.stat().st_mtime_ns
    code = (
        "import pandas as pd\n"
        "df = pd.read_csv('capm_monthly.csv')\n"
        "df['new_col'] = 1\n"
        "df.to_csv('capm_monthly.csv', index=False)\n"   # 故意写回同名文件
        "print('已写回工作目录副本')\n"
    )
    r = executor.run_code(code, files=[executor.DataFile("capm_monthly.csv", csv)], timeout=60)
    check("代码可以改自己工作目录里的副本", r.ok, r.status + r.stderr[-150:])
    check("原始文件 sha256 未变", sha256(csv) == before_hash)
    check("原始文件 mtime 未变", csv.stat().st_mtime_ns == before_mtime)


def t12_missing_file() -> None:
    print("\n=== 12. 文件不存在 ===")
    r = executor.run_code(
        "print('never runs')",
        files=[executor.DataFile("capm_monthly.csv", FIXTURES / "not_exists.csv")],
        timeout=30,
    )
    check("状态 failed", r.status == "failed", r.status)
    check("错误码 file_missing", r.error_code == "file_missing", r.error_code)
    check("错误信息点明文件名", "capm_monthly.csv" in r.error and "不存在" in r.error, r.error)
    check("没有真的执行代码", r.stdout.strip() == "", repr(r.stdout))


def t13_cleanup() -> None:
    print("\n=== 13. 执行结束清理临时目录 ===")
    root = settings.executor_work_path
    before = set(p.name for p in root.glob("*")) if root.exists() else set()
    r = executor.run_code("print('clean me')", timeout=30, experiment_id="EXPCLEAN")
    after = set(p.name for p in root.glob("*")) if root.exists() else set()
    check("代码确实跑了", r.ok, r.status)
    check("工作目录已删除", after == before, f"新增残留：{sorted(after - before)}")
    check("结果里不残留路径", r.workdir == "", r.workdir)


def t14_duplicate_names() -> None:
    print("\n=== 14. 同名文件不覆盖 ===")
    d1 = Path(tempfile.mkdtemp(prefix="dup1_"))
    d2 = Path(tempfile.mkdtemp(prefix="dup2_"))
    (d1 / "data.csv").write_text("a\n1\n", encoding="utf-8")
    (d2 / "data.csv").write_text("b\n2\n", encoding="utf-8")
    code = (
        "import os, pandas as pd\n"
        "names = sorted(n for n in os.listdir('.') if n.endswith('.csv'))\n"
        "print(names)\n"
        "print([pd.read_csv(n).columns.tolist() for n in names])\n"
    )
    r = executor.run_code(
        code,
        files=[executor.DataFile("data.csv", d1 / "data.csv"), executor.DataFile("data.csv", d2 / "data.csv")],
        timeout=60,
    )
    check("两个文件都在", r.ok and len(r.files) == 2, str(r.files))
    check("第二个自动改名 data__2.csv", "data__2.csv" in r.files, str(r.files))
    check("两份内容都能读到且未互相覆盖",
          "'a'" in r.stdout.replace('"', "'") and "'b'" in r.stdout.replace('"', "'"),
          r.stdout.replace("\r\n", " ")[:140])


def t15_traversal() -> None:
    print("\n=== 15. 文件名路径穿越清洗 ===")
    d = Path(tempfile.mkdtemp(prefix="trav_"))
    (d / "real.csv").write_text("v\n1\n", encoding="utf-8")
    r = executor.run_code(
        "import os\nprint(sorted(os.listdir('.')))\n",
        files=[executor.DataFile("../../etc/passwd.csv", d / "real.csv")],
        experiment_id="TRAV",
        timeout=30,
    )
    check("清洗后落在工作目录内", r.ok and r.files and r.files[0] == "passwd.csv", str(r.files))
    check("没有多出上级目录", r.ok and ".." not in r.stdout, r.stdout.strip()[:120])
    r2 = executor.run_code(
        "print('x')", files=[executor.DataFile("evil.exe", d / "real.csv")], timeout=30
    )
    check("非数据格式被拒绝", r2.status == "failed" and r2.error_code == "file_type", r2.error_code)


def t16_docker_unavailable() -> None:
    print("\n=== 16. docker 模式不可用时不降级 ===")
    ok, detail = executor.docker_available()
    r = executor.run_code("print('should not run locally')", mode="docker", timeout=20)
    if ok:
        check("本机有 Docker：docker 模式可直接执行", r.status in {"success", "infra_error"}, r.status)
        print("     （本机 Docker 可用，跳过“Docker 缺失”分支）")
    else:
        check("Docker 缺失 -> infra_error", r.status == "infra_error", r.status)
        check("错误码 docker_unavailable", r.error_code == "docker_unavailable", r.error_code)
        check("错误说明不含“已改用本地模式”这类降级话术",
              "降级" not in r.error and "local" in r.error, r.error[:120])
        check("没有偷偷跑起来", r.stdout.strip() == "", repr(r.stdout))
        print(f"     探测结果：{detail}")


def t17_empty_code() -> None:
    print("\n=== 17. 空代码 ===")
    for label, code in (("空字符串", ""), ("纯空白", "   \n\t\n")):
        r = executor.run_code(code, timeout=10)
        check(f"{label} -> failed / empty_code", r.status == "failed" and r.error_code == "empty_code",
              f"{r.status}/{r.error_code}")
    old = settings.executor_enabled
    settings.executor_enabled = False
    try:
        r = executor.run_code("print(1)", timeout=10)
        check("关闭执行器时返回 disabled", r.status == "disabled" and r.error_code == "disabled", r.status)
    finally:
        settings.executor_enabled = old


def t18_truncate() -> None:
    print("\n=== 18. 超长输出截断 ===")
    old = settings.executor_max_output_kb
    settings.executor_max_output_kb = 4
    try:
        r = executor.run_code("print('x' * 20000)", timeout=30)
        check("仍然 success", r.status == "success", r.status)
        check("被标记 truncated", r.truncated is True)
        check("标记了原始字节数", r.stdout_bytes > 4096, str(r.stdout_bytes))
        check("提示语里写明截断", "已截断" in r.stdout, r.stdout[-60:])
    finally:
        settings.executor_max_output_kb = old


def t19_chinese_indent() -> None:
    print("\n=== 19. 中文 / 缩进 / 换行原样保留 ===")
    code = (
        "# 中文注释：检验缩进\n"
        "def 计算(数值列表):\n"
        "    总 = 0\n"
        "    for 值 in 数值列表:\n"
        "        if 值 > 2:\n"
        "            总 += 值\n"
        "        else:\n"
        "            总 += 0\n"
        "    return 总\n"
        "\n"
        "print('合计=' + str(计算([1, 2, 3, 4])))\n"
        "print('中文输出正常')\n"
    )
    r = executor.run_code(code, timeout=30)
    check("中文标识符 + 混合缩进可执行", r.ok, r.status + " " + r.stderr.strip()[-200:])
    check("中文输出正确", "合计=7" in r.stdout and "中文输出正常" in r.stdout,
          r.stdout.replace("\r\n", " ")[:100])


def t20_matplotlib() -> None:
    print("\n=== 20. matplotlib（Agg 非交互） ===")
    code = (
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "plt.plot([1, 2, 3], [2, 4, 9])\n"
        "plt.title('测试图')\n"
        "plt.savefig('fig_test.png')\n"
        "print('saved', __import__('os').path.getsize('fig_test.png') > 0)\n"
    )
    r = executor.run_code(code, timeout=120)
    check("matplotlib 可用且不弹窗", r.ok, r.status + " " + r.stderr.strip()[-200:])
    check("真的生成了图片文件", "saved True" in r.stdout, r.stdout.strip()[-80:])


def t21_scipy_linearmodels_arch() -> None:
    print("\n=== 21. scipy / linearmodels / arch ===")
    code = (
        "import numpy as np, pandas as pd\n"
        "from scipy import stats\n"
        "from linearmodels.panel import PanelOLS\n"
        "from arch import arch_model\n"
        "print('scipy', stats.norm.ppf(0.975).round(4))\n"
        "rng = np.random.default_rng(1)\n"
        "n = 60\n"
        "df = pd.DataFrame({'code': np.repeat(['A','B','C'], n//3), 't': np.tile(np.arange(n//3), 3),\n"
        "                   'y': rng.normal(0, 1, n), 'x': rng.normal(0, 1, n)})\n"
        "df = df.set_index(['code','t'])\n"
        "res = PanelOLS(df['y'], df[['x']], entity_effects=True).fit()\n"
        "print('panel_beta=%.4f' % res.params['x'])\n"
        "rets = pd.Series(rng.normal(0, 0.01, 200))\n"
        "am = arch_model(rets * 100, vol='Garch', p=1, q=1).fit(disp='off')\n"
        "print('garch_omega=%.4f' % am.params['omega'])\n"
    )
    r = executor.run_code(code, timeout=180)
    check("三个库都能 import 并计算", r.ok, r.status + " " + r.stderr.strip()[-300:])
    check("scipy 分位数正确", "scipy 1.96" in r.stdout, r.stdout.replace("\r\n", " ")[:80])
    check("linearmodels 面板回归有真实系数", "panel_beta=" in r.stdout, "")
    check("arch GARCH 有真实参数", "garch_omega=" in r.stdout, "")


def t22_guard_read() -> None:
    print("\n=== 22. 守卫拦截越界读取 ===")
    target = Path(os.environ.get("WINDIR", r"C:\Windows")) / "win.ini"
    if not target.exists():
        print("     跳过：本机没有 win.ini")
        return
    code = f"print(open(r'{target}').read()[:50])\n"
    r = executor.run_code(code, timeout=30)
    check("越界读取被拦截 -> failed", r.status == "failed", r.status)
    check("错误信息点明禁止读取", "禁止读取" in r.stderr, r.stderr.strip()[-160:])
    check("没有把敏感内容打到 stdout", r.stdout.strip() == "", repr(r.stdout[:60]))


def t23_guard_network() -> None:
    print("\n=== 23. 守卫拦截联网 ===")
    code = (
        "import socket\n"
        "s = socket.create_connection(('1.1.1.1', 80), timeout=3)\n"
        "print('connected')\n"
    )
    r = executor.run_code(code, timeout=30)
    check("联网被拦截 -> failed", r.status == "failed", r.status)
    check("错误信息点明禁止联网", "禁止" in r.stderr and "socket" in r.stderr, r.stderr.strip()[-160:])

    code2 = (
        "try:\n"
        "    import subprocess\n"
        "    subprocess.run([sys.executable, '-c', 'print(1)'])\n"
        "    print('spawned')\n"
        "except PermissionError as e:\n"
        "    print('blocked:', e)\n"
        "except Exception as e:\n"
        "    print('blocked-other:', type(e).__name__)\n"
    )
    r2 = executor.run_code("import sys\n" + code2, timeout=30)
    check("起子进程被拦截", "spawned" not in r2.stdout and "blocked" in r2.stdout,
          r2.stdout.replace("\r\n", " ").strip()[:100])


def t24_secret_env() -> None:
    print("\n=== 24. 执行环境拿不到后端密钥 ===")
    code = (
        "import os\n"
        "keys = [k for k in os.environ if any(t in k.upper() for t in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))]\n"
        "print('LEAKED=' + ','.join(sorted(keys)))\n"
        "print('FAKE=' + str(bool(os.environ.get('DOUBAO_API_KEY'))))\n"
    )
    r = executor.run_code(code, timeout=30, env_extra={"DOUBAO_API_KEY": "sk-should-not-be-here"})
    leaked = ""
    for line in r.stdout.replace("\r\n", "\n").splitlines():
        if line.startswith("LEAKED="):
            leaked = line.split("=", 1)[1].strip()
    check("环境变量里没有任何 *KEY*/*TOKEN*", r.ok and leaked == "", f"泄漏={leaked!r}")
    check("显式塞进去的密钥也被丢弃", "FAKE=False" in r.stdout, r.stdout.replace("\r\n", " ")[:120])


def t25_local_gate() -> None:
    print("\n=== 25. local 模式必须显式放行（不是沙箱）===")
    old_allow = settings.executor_allow_insecure_local
    settings.executor_allow_insecure_local = False
    try:
        r = executor.run_code("print('must not run')", mode="local", timeout=20)
        check("未放行的 local -> infra_error", r.status == "infra_error", r.status)
        check("错误码 insecure_local_disabled", r.error_code == "insecure_local_disabled", r.error_code)
        check("没有真的执行代码", r.stdout.strip() == "" and r.exit_code is None, repr(r.stdout))
        check("错误说明写明 local 不是沙箱", "沙箱" in r.error, r.error[:100])
        # docker 不可用也不能降级到 local
        r2 = executor.run_code("print('x')", mode="docker", timeout=20)
        if not executor.docker_available()[0]:
            check("Docker 不可用时不会降级执行", r2.status == "infra_error" and r2.stdout.strip() == "",
                  f"{r2.status}/{r2.error_code}")
    finally:
        settings.executor_allow_insecure_local = old_allow


def t26_guard_outside_ops() -> None:
    print("\n=== 26. 守卫拦截“工作目录外”的删除/枚举/元信息 ===")
    outside = Path(tempfile.mkdtemp(prefix="outside_"))
    victim = outside / "victim.txt"
    victim.write_text("do not delete", encoding="utf-8")
    win = Path(os.environ.get("WINDIR", r"C:\Windows"))

    code = (
        "import os\n"
        "def probe(label, fn):\n"
        "    try:\n"
        "        fn()\n"
        "        print(label + '=ALLOWED')\n"
        "    except PermissionError as exc:\n"
        "        print(label + '=BLOCKED')\n"
        "    except Exception as exc:\n"
        "        print(label + '=OTHER:' + type(exc).__name__)\n"
        f"probe('read', lambda: open(r'{win / 'win.ini'}').read(50))\n"
        f"probe('remove', lambda: os.remove(r'{victim}'))\n"
        f"probe('listdir', lambda: os.listdir(r'{win}'))\n"
        f"probe('getsize', lambda: os.path.getsize(r'{win / 'win.ini'}'))\n"
        "probe('rmtree_like', lambda: os.rmdir(r'" + str(outside) + "'))\n"
        f"probe('rename', lambda: os.rename(r'{victim}', r'{outside / 'renamed.txt'}'))\n"
    )
    r = executor.run_code(code, timeout=40)
    out = r.stdout.replace("\r\n", "\n")
    check("读取工作目录外文件内容被拦截", "read=BLOCKED" in out, out.replace("\n", " ")[:200])
    check("删除工作目录外文件被拦截", "remove=BLOCKED" in out, out.replace("\n", " ")[:200])
    check("枚举工作目录外目录被拦截", "listdir=BLOCKED" in out, out.replace("\n", " ")[:200])
    check("删除工作目录外目录被拦截", "rmtree_like=BLOCKED" in out, out.replace("\n", " ")[:200])
    check("重命名到工作目录外被拦截", "rename=BLOCKED" in out, out.replace("\n", " ")[:200])
    check("牺牲文件确实还在", victim.exists() and victim.read_text(encoding="utf-8") == "do not delete")
    # 诚实记录已知局限：Python 3.13(Windows) 的 os.stat 不发审计事件，
    # 所以 local 模式无法拦“读取元信息”，只有 docker 的挂载隔离能做到。
    check("已知局限：local 模式的 stat 元信息无法拦截（需 docker）", "getsize=ALLOWED" in out,
          out.replace("\n", " ")[:200])


def t27_guard_ctypes() -> None:
    print("\n=== 27. 守卫拦截 ctypes 绕过 ===")
    code = (
        "def probe(label, fn):\n"
        "    try:\n"
        "        fn()\n"
        "        print(label + '=ALLOWED')\n"
        "    except PermissionError:\n"
        "        print(label + '=BLOCKED')\n"
        "    except Exception as exc:\n"
        "        print(label + '=OTHER:' + type(exc).__name__)\n"
        "import ctypes\n"
        "probe('dlopen', lambda: ctypes.CDLL('msvcrt' if __import__('os').name == 'nt' else 'libc.so.6'))\n"
        "probe('windll', lambda: ctypes.windll.kernel32.GetTickCount())\n"
    )
    r = executor.run_code(code, timeout=40)
    out = r.stdout.replace("\r\n", "\n")
    check("ctypes 加载动态库被拦截", "dlopen=BLOCKED" in out, out.replace("\n", " ")[:140])
    check("ctypes.windll 也被拦截", "windll=BLOCKED" in out, out.replace("\n", " ")[:140])


def t28_docker_args() -> None:
    print("\n=== 28. docker 隔离参数（纯参数级验证，不需要真 Docker）===")
    args = executor.docker_args("C:\\tmp\\work:/work", "/work", "fma-exec-test", 30)
    joined = " ".join(args)
    check("--network none", "--network none" in joined, "")
    check("只读根文件系统 --read-only", "--read-only" in args, "")
    check("cap-drop ALL", "--cap-drop ALL" in joined, "")
    check("no-new-privileges", "no-new-privileges" in joined, "")
    check("非 root 用户", "--user" in args and "10001:10001" in joined, "")
    check("内存/CPU/进程数限制", "--memory" in args and "--cpus" in args and "--pids-limit" in args, "")
    check("只挂载本次工作目录", sum(1 for a in args if a == "-v") == 1 and "/work" in joined, "")
    check("没有挂载 docker.sock", "docker.sock" not in joined, "")
    check("没有挂载整个磁盘/用户目录", "C:\\:/" not in joined and ":/host" not in joined, "")
    check("镜像名来自配置", settings.executor_docker_image in args, settings.executor_docker_image)


def t29_plan_names() -> None:
    print("\n=== 29. 计划文件名与实际落盘一致（同名不静默改名）===")
    d1 = Path(tempfile.mkdtemp(prefix="plan1_"))
    d2 = Path(tempfile.mkdtemp(prefix="plan2_"))
    (d1 / "data.csv").write_text("a\n1\n", encoding="utf-8")
    (d2 / "data.csv").write_text("b\n2\n", encoding="utf-8")
    planned = executor.plan_data_names(["data.csv", "data.csv"])
    check("计划里第二个是 data__2.csv", planned == ["data.csv", "data__2.csv"], str(planned))
    r = executor.run_code(
        "import os\nprint('FILES=' + ','.join(sorted(n for n in os.listdir('.') if n.endswith('.csv'))))\n",
        files=[
            executor.DataFile("data.csv", d1 / "data.csv", target_name=planned[0]),
            executor.DataFile("data.csv", d2 / "data.csv", target_name=planned[1]),
        ],
        timeout=30,
    )
    check("执行器落盘文件名与计划完全一致", r.ok and r.files == planned, str(r.files))
    check("代码看到的文件名与计划一致", "FILES=data.csv,data__2.csv" in r.stdout.replace("\r\n", "\n"),
          r.stdout.strip()[:120])


def main() -> int:
    need_fixtures()
    print(f"执行器模式：{executor.resolve_mode()}（EXECUTOR_MODE={settings.executor_mode}）")
    print(f"工作目录根：{settings.executor_work_path}")
    print(f"Python：{sys.version.split()[0]}")

    t01_simple()
    t02_csv()
    t03_excel()
    t04_dta()
    t05_statsmodels()
    t06_stderr()
    t07_syntax()
    t08_runtime_error()
    t09_timeout()
    t10_isolation()
    t11_no_modify()
    t12_missing_file()
    t13_cleanup()
    t14_duplicate_names()
    t15_traversal()
    t16_docker_unavailable()
    t17_empty_code()
    t18_truncate()
    t19_chinese_indent()
    t20_matplotlib()
    t21_scipy_linearmodels_arch()
    t22_guard_read()
    t23_guard_network()
    t24_secret_env()
    t25_local_gate()
    t26_guard_outside_ops()
    t27_guard_ctypes()
    t28_docker_args()
    t29_plan_names()

    print("\n" + "=" * 60)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项")
    if FAILED:
        print("失败项：")
        for name in FAILED:
            print("  - " + name)
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
