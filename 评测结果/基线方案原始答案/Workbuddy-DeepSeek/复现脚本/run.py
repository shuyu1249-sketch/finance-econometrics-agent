# -*- coding: utf-8 -*-
"""运行求解器、导出逐题答案、可选打包 zip。

用法：
  python run.py                 # 运行全部 Q001-Q100
  python run.py 1-30            # 只运行指定题号（接受 7,12 或 1-30 或混合）
  python run.py 1-30 --zip      # 运行并打包
  python run.py --ziponly       # 仅打包已有输出
"""
import os, sys, time, importlib, zipfile, shutil, traceback

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from solvers.common import OUT  # noqa: E402

MODS = ["m00a", "m00b", "m00c", "m01", "m02", "m03", "m04", "m05",
        "m06", "m07", "m08", "m09", "m10", "m11", "m12"]
TBL = os.path.join(OUT, "中间结果表")


def all_solvers():
    d = {}
    for m in MODS:
        try:
            mod = importlib.import_module("solvers." + m)
        except ModuleNotFoundError:
            continue
        d.update(getattr(mod, "SOLVERS", {}))
    return d


def parse_qs(args):
    qs = []
    for a in args:
        if a.startswith("-"):
            continue
        if "-" in a:
            lo, hi = a.split("-")
            qs += list(range(int(lo), int(hi) + 1))
        else:
            qs += [int(x) for x in a.split(",") if x]
    return sorted(set(qs)) if qs else list(range(1, 101))


def safe_name(s):
    for ch in '\\/:*?"<>|':
        s = s.replace(ch, "_")
    return s


def run_one(q, func):
    qn = f"Q{q:03d}"
    t0 = time.time()
    res = func()
    lines = res.get("lines") or res.get("text") or []
    lines = [str(x) for x in lines]
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, f"{qn}_答案.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    tables = res.get("tables", {}) or {}
    for name, df in tables.items():
        p = os.path.join(TBL, qn)
        os.makedirs(p, exist_ok=True)
        fn = safe_name(f"{qn}_{name}.csv")
        try:
            df.to_csv(os.path.join(p, fn), index=True, encoding="utf-8-sig")
        except Exception:
            pd.DataFrame(df).to_csv(os.path.join(p, fn), index=True, encoding="utf-8-sig")
    return len(lines), len(tables), time.time() - t0


def build_index():
    """生成答案汇总文本与索引 CSV。"""
    import json
    parts = ["金融计量 AI Agent 100 道评测题 作答结果（Q001-Q100）",
             "=" * 60, ""]
    qj_path = os.path.join(WS, "questions.json")
    qj = json.load(open(qj_path, encoding="utf-8")) if os.path.exists(qj_path) else {}
    idx = []
    miss = []
    for q in range(1, 101):
        fp = os.path.join(OUT, f"Q{q:03d}_答案.txt")
        if not os.path.exists(fp):
            miss.append(q)
            continue
        txt = open(fp, encoding="utf-8").read()
        parts.append(f"\n########## Q{q:03d} ##########")
        parts.append(txt.rstrip())
        meta = qj.get(f"Q{q:03d}", "")
        title = meta.splitlines()[0].split("｜", 1)[-1] if meta else ""
        module = ""
        for ln in meta.splitlines():
            if ln.startswith("所属模块："):
                module = ln.replace("所属模块：", "").strip()
                break
        idx.append({"题号": f"Q{q:03d}", "题目": title, "所属模块": module, "答案行数": len(txt.strip().splitlines()),
                    "答案文件": f"Q{q:03d}_答案.txt"})
    parts.append("\n\n缺失题号：" + (", ".join(f"Q{x:03d}" for x in miss) if miss else "无"))
    with open(os.path.join(OUT, "答案汇总_Q001-Q100.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")
    pd.DataFrame(idx).to_csv(os.path.join(OUT, "00_答案索引.csv"), index=False, encoding="utf-8-sig")
    return miss


def make_zip():
    zp = os.path.join(WS, "金融计量AI_Agent_100道评测题_作答结果.zip")
    if os.path.exists(zp):
        os.remove(zp)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(OUT):
            for fn in files:
                fp = os.path.join(root, fn)
                z.write(fp, os.path.join("作答结果", os.path.relpath(fp, OUT)))
        # 复现代码
        for fn in sorted(os.listdir(os.path.join(HERE, "solvers"))):
            if fn.endswith(".py"):
                z.write(os.path.join(HERE, "solvers", fn), "复现脚本/solvers/" + fn)
        z.write(os.path.join(HERE, "run.py"), "复现脚本/run.py")
        z.write(os.path.join(HERE, "README_复现说明.md"), "复现脚本/README_复现说明.md")
    return zp


def main():
    args = sys.argv[1:]
    do_zip = "--zip" in args or "--ziponly" in args
    if "--ziponly" not in args:
        qs = parse_qs([a for a in args if a not in ("--zip", "--ziponly")])
        os.makedirs(OUT, exist_ok=True)
        os.makedirs(TBL, exist_ok=True)
        sol = all_solvers()
        log = []
        for q in qs:
            qn = f"Q{q:03d}"
            if qn not in sol:
                log.append(f"{qn} 缺少求解器")
                continue
            try:
                nl, nt, dt = run_one(q, sol[qn])
                log.append(f"{qn} OK lines={nl} tables={nt} {dt:.1f}s")
            except Exception as e:
                log.append(f"{qn} FAIL {type(e).__name__}: {e}")
                log.append(traceback.format_exc())
        miss = build_index()
        with open(os.path.join(HERE, "run_log.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(log) + "\n\n缺失：" + str(miss) + "\n")
    if do_zip:
        zp = make_zip()
        with open(os.path.join(HERE, "run_log.txt"), "a", encoding="utf-8") as f:
            f.write("\nZIP: " + zp + "\n")


if __name__ == "__main__":
    main()
