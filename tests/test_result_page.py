r"""A13 结果页（static/index.html）的**静态契约检查**。

说明清楚它是什么、不是什么：
  ✅ 它检查页面源码里是否真的有 A13 的分区渲染函数、路由、SSE/轮询、复制下载、
     转义（esc）与“不得执行模型代码/HTML”的实现痕迹；
  ✅ 它检查页面**没有**把模型返回的内容直接塞进 innerHTML、没有 eval/new Function、
     没有把长期 token 放进 URL、没有写死“校验通过”之类的结论文案；
  ❌ 它不打开浏览器、不发请求，因此**不能**代替真实前后端联调。
     浏览器行为由 tools/a13_real_check.py（真实后端 + 真实模型 + 真实执行 + 真实截图）覆盖。

运行：
    .\.venv\Scripts\python.exe tests\test_result_page.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "static" / "index.html"

PASSED: list[str] = []
FAILED: list[str] = []


def check(name: str, cond, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"  [OK] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name}" + (f" -> {detail}" if detail else ""))


def main() -> int:
    src = HTML.read_text(encoding="utf-8")
    print("\n== 文件与脚本结构 ==")
    check("index.html 存在且体量正常（>200KB）", HTML.stat().st_size > 200_000, str(HTML.stat().st_size))
    scripts = re.findall(r"<script>(.*?)</script>", src, re.S)
    check("只有一个内联 <script> 段", len(scripts) == 1, str(len(scripts)))
    js = scripts[-1] if scripts else ""
    check("脚本段里能找到 A13 段标题注释", "A13 结果输出页" in js)
    check("没有 eval(", "eval(" not in js)
    check("没有 new Function(", "new Function(" not in js)

    print("\n== 路由与入口 ==")
    check('route() 里有 "/result" 分支', 'indexOf("/result")' in js and '"/result"' in js)
    check("顶部导航有「任务结果」入口", 'href="#/result"' in src)
    check("工作台有「查看完整结果页」按钮", "查看完整结果页" in js)
    check("历史列表每行有「结果页」入口", "data-act=\"openResult\"" in js or "openResult" in js)
    check("切换路由会停掉上一条任务的结果监听", "rStopWatch()" in js)

    print("\n== 页面分区渲染函数 ==")
    for fn in ("renderResult", "resHeroHTML", "resAnswerHTML", "resValidationHTML",
               "resDecisionHTML", "resCorrectionHTML", "resCodeHTML", "resLogsHTML",
               "resStepsHTML"):
        check(f"存在 {fn}()", "function " + fn + "(" in js)

    print("\n== 数据归一化（只读派生字段） ==")
    for field in ("final_answer", "result_metrics", "result_attempt_index", "decision",
                  "correction", "validation", "sample_size", "result_missing_note"):
        check(f"normResultTask 读取 {field}", f"src.{field}" in js)
    check("outcome 从后端读取（不在前端编造）", "normOutcome(raw && raw.outcome)" in js)
    check("校验报告读取 checks 明细", "raw.checks" in js)
    check("校验报告读取四类计数", all(k in js for k in
                                     ("passed_count", "failed_count", "partial_count", "unverifiable_count")))

    print("\n== 安全：模型内容只当文本 ==")
    check("esc() 存在", "function esc(" in js)
    check("结论用 esc(final_answer) 输出", "esc(m.final_answer)" in js)
    check("代码用 esc(code) 放进 <pre>", '"+ esc(code) +' in js or "esc(code) + '</pre>'" in js)
    check("stdout 用 esc() 输出", "esc(a.stdout)" in js)
    check("stderr 用 esc() 输出", "esc(a.stderr)" in js)
    check("A12 预期/实际/证据都过 esc()",
          "esc(c.expected" in js and "esc(c.actual" in js and "var ev = c.evidence" in js and "esc(ev" in js)
    hijack = re.findall(r"innerHTML\s*=\s*[^;]*\b(final_answer|stdout|stderr|\.code)\b", js)
    check("没有把模型输出直接赋给 innerHTML", not hijack, str(hijack[:2]))
    check("页面里没有 <iframe", "<iframe" not in js)
    check("document.write 只用于打印辅助窗口", js.count("document.write(") <= 1 and "w.document.write(html)" in js)

    print("\n== 交互：复制 / 下载 / 展开 ==")
    check("代码复制按钮", 'data-act="copyCode"' in js)
    check("日志复制按钮", 'data-act="rCopy"' in js)
    check("日志/代码下载按钮", 'data-act="rDl"' in js or 'data-act="dlCode"' in js)
    check("复制走 navigator.clipboard", "navigator.clipboard" in js)
    check("尝试切换 chips", 'data-act="rAttempt"' in js)
    check("A12 只看失败项过滤", 'data-act="rOnlyFail"' in js and "onlyFail" in js)
    check("展开/收起全部", 'data-act="rOpenAll"' in js and 'data-act="rCloseAll"' in js)
    check("导出 JSON / 打印按钮", 'data-act="rExport"' in js and 'data-act="rPrint"' in js)

    print("\n== 实时状态：SSE + 轮询降级 ==")
    check("有 SSE 连接函数 rConnect", "function rConnect(" in js)
    check("SSE 用一次性 ticket（不带长期 token）",
          '"?ticket="' in js and "/stream-ticket" in js)
    check("URL 里没有放长期 token", "stream?token=" not in js and "?access_token=" not in js)
    check("SSE 带 Authorization 头", "Authorization" in js)
    check("事件按 id 去重", "seen" in js and ".id" in js)
    check("有轮询降级 rPoll", "function rPoll(" in js)
    check("刷新页面走任务查询接口恢复（loadResult）", "function loadResult(" in js)

    print("\n== 结论口径与文案 ==")
    check("A10 自评与 A12 校验分开说明",
          "A10 是生成代码的模型对自己的执行结果做的自评" in js or "两个独立判断" in js)
    check("校验结论只由后端状态映射（R_VAL_STATUS + 无报告文案）",
          'rValPill(m.valReport ? m.valReport.status : "")' in js and "尚未获得独立校验结果" in js)
    check("缺失数据用「未提供/暂无数据」而不是默认成功", "未提供" in js or "暂无数据" in js)
    check("A11 重试次数按真实新增执行次数算", "m.rRetries" in js)
    check("没有把初次执行算成重试（文案写明首次不计入）", "首次执行不计入重试" in js)

    print("\n== 样式与响应式 ==")
    for cls in (".rhero", ".rtabs", ".vtbl", ".mgrid", ".pre.log", ".codebox"):
        check(f"有 {cls} 样式", cls in src)
    check("有 1000px 媒体查询", "@media (max-width:1000px)" in src)
    check("有 640px 媒体查询", "@media (max-width:640px)" in src)
    check("有打印样式", "@media print" in src)

    print("\n" + "=" * 60)
    print(f"通过 {len(PASSED)} 项，失败 {len(FAILED)} 项，共 {len(PASSED) + len(FAILED)} 项")
    if FAILED:
        print("失败项：")
        for f in FAILED:
            print("  - " + f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
