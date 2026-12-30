"""从模型输出里提取“真正能跑的 Python 代码”。

三道关，缺一不可：
1. **围栏优先**：先找 ```python / ```py 代码块；没有围栏时，只有当整段文本本身能通过
   语法解析、且看起来像代码（有 import / print / def 等）才采用；
2. **语法校验**：用 ast.parse 真正解析一遍。纯文字说明、Markdown 表格、半截代码都会
   在这里被挡下来，绝不会把“抱歉，我无法完成”当成代码交给执行器；
3. **失败也留证**：抽不出来时把最长的候选片段放在 code 字段里返回（供落库排查），
   但 ok=False —— 调用方据此判定“未生成有效代码”。

本文件不 import 数据库、不 import 网络库，可以单独单测。
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

# 允许被当成“Python 语言标记”的写法
PY_LANGS = frozenset({"python", "py", "python3", "py3", "python-3"})

# ``` 后可有语言标记，也可以没有；结尾没有闭合围栏时取到文本末尾（截断场景）
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+\-]*)[ \t]*\r?\n(.*?)(?:```|\Z)", re.DOTALL)

# 没有围栏时，从第一个“像代码”的行开始截取
_CODE_START_RE = re.compile(
    r"^(?:import\s+[A-Za-z_]|from\s+[A-Za-z_][\w.]*\s+import|def\s+[A-Za-z_]\w*\s*\(|"
    r"class\s+[A-Za-z_]\w*|if\s+__name__\s*==|#\s*-\*-\s*coding)",
    re.MULTILINE,
)

# 判断“这段文字看起来像代码”的特征词
_CODE_HINTS = ("import ", "print(", "def ", "pd.", "np.", "=", "for ", "with ")

_MIN_KEEP = 4000  # 抽不出来时，留在 code 字段里的最长片段上限


@dataclass
class ExtractResult:
    """代码抽取结果。ok=False 时 code 可能仍非空（仅用于排查，不可执行）。"""

    ok: bool
    code: str = ""
    explanation: str = ""
    language: str = "python"
    syntax_error: str = ""
    warnings: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def code_lines(self) -> int:
        return len([ln for ln in self.code.splitlines() if ln.strip()])


def _normalize(text: str) -> str:
    """去掉 BOM、零宽字符，统一换行。"""
    if not text:
        return ""
    out = text.replace("\ufeff", "").replace("\u200b", "").replace("\r\n", "\n").replace("\r", "\n")
    return out


def _fences(text: str) -> list[tuple[str, str]]:
    """返回所有围栏块 (语言标记小写, 块内文本)。"""
    out: list[tuple[str, str]] = []
    for match in _FENCE_RE.finditer(text):
        lang = (match.group(1) or "").strip().lower()
        body = (match.group(2) or "").strip("\n")
        if body.strip():
            out.append((lang, body))
    return out


def _explain(text: str) -> str:
    """代码块之外的说明文字（给前端“简要说明”用）。"""
    rest = _FENCE_RE.sub("", text or "")
    rest = re.sub(r"\n{3,}", "\n\n", rest).strip()
    return rest[:1500]


def _validate(code: str) -> tuple[bool, str]:
    """语法校验。返回 (是否通过, 错误说明)。"""
    if not code.strip():
        return False, "代码为空"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        line = exc.lineno or 0
        return False, f"第 {line} 行语法错误：{exc.msg}"
    except ValueError as exc:  # 含空字节等极端情况
        return False, f"代码无法解析：{exc}"
    return True, ""


def _looks_like_code(code: str) -> bool:
    if len([ln for ln in code.splitlines() if ln.strip()]) < 2:
        return False
    return any(hint in code for hint in _CODE_HINTS)


def _result_ok(code: str, text: str, warnings: list[str]) -> ExtractResult:
    return ExtractResult(
        ok=True,
        code=code.strip("\n") + "\n",
        explanation=_explain(text),
        warnings=warnings,
    )


def extract_python(text: str, *, min_lines: int = 2) -> ExtractResult:
    """从模型输出里抽取 Python 代码。

    参数：
        text: 模型返回的原始文本（可能含 Markdown、说明文字、多个代码块）
        min_lines: 少于这么多非空行时判为“不是有效脚本”
    """
    raw = _normalize(text)
    if not raw.strip():
        return ExtractResult(ok=False, error="模型返回内容为空")

    blocks = _fences(raw)
    py_blocks = [body for lang, body in blocks if lang in PY_LANGS]
    plain_blocks = [body for lang, body in blocks if lang == ""]

    # 1) ```python 代码块：选最长的（模型有时先给片段再给完整脚本）
    longest_bad = ""
    for body in sorted(py_blocks, key=len, reverse=True):
        ok, _err = _validate(body)
        enough_lines = len([ln for ln in body.splitlines() if ln.strip()]) >= min_lines
        if ok and enough_lines:
            return _result_ok(body, raw, [])
        if not longest_bad or len(body) > len(longest_bad):
            longest_bad = body

    # 2) 未标语言的围栏：要求既像代码又能解析
    for body in sorted(plain_blocks, key=len, reverse=True):
        ok, _ = _validate(body)
        if ok and _looks_like_code(body):
            return _result_ok(body, raw, ["模型未标注代码语言，已按 Python 解析"])
        if not longest_bad or len(body) > len(longest_bad):
            longest_bad = body

    # 3) 整段文本本身就是代码（有些模型不写围栏）
    stripped = raw.strip()
    ok, _ = _validate(stripped)
    if ok and _looks_like_code(stripped):
        return _result_ok(stripped, raw, ["模型未使用代码围栏，已按整段文本解析"])

    # 4) 整段文本前面有说明文字：从第一个像代码的行开始截取
    match = _CODE_START_RE.search(stripped)
    if match:
        candidate = stripped[match.start():].strip()
        ok, _ = _validate(candidate)
        if ok and _looks_like_code(candidate):
            return _result_ok(candidate, raw, ["已自动跳过代码块之前的说明文字"])

    # 5) 全部失败：给出尽可能准确的原因，并保留候选片段供排查
    if longest_bad:
        ok, err = _validate(longest_bad)
        if not ok:
            hint = ""
            if any(k in err for k in ("was never closed", "unexpected EOF", "invalid syntax")):
                hint = "（疑似输出被截断或代码不完整）"
            return ExtractResult(
                ok=False,
                code=longest_bad[:8000],
                explanation=_explain(raw),
                syntax_error=err,
                error=f"模型返回的代码无法通过语法检查：{err}{hint}",
            )
        return ExtractResult(
            ok=False,
            code=longest_bad[:_MIN_KEEP],
            explanation=_explain(raw),
            error="模型返回的代码块过短（不足 2 行），不认为是完整分析脚本",
        )

    return ExtractResult(
        ok=False,
        code="",
        explanation=_explain(raw),
        error="模型返回的内容里没有找到 Python 代码（只有说明文字）",
    )
