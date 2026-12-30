"""轻量长上下文处理（Agent 核心能力优化 · 能力二）。

解决的问题：
    以前题目附件只保留前 4000 字符（`prompts.QUESTION_DOC_MAX`），长文档里
    “研究假设/变量定义/口径/公式”很可能落在截断之后，模型看不到，于是答非所问。

本模块做四件事（全部是确定性代码，不调用模型、不花 token）：
    1) 分块：按标题、空行、表格边界切分，尽量不破坏语义；
    2) 提取：从块里抽取研究目标、任务要求、变量定义、数据口径、分析方法、
       模型约束、重要数值/公式、用户特别说明；
    3) 摘要：形成结构化摘要，缺失的字段明确标为“uncertain”，不自行补全；
    4) 按需检索：代码生成 / 决策 / 纠错 / 校验四个阶段用不同关键词取相关片段，
       并保留原文来源（文件、块号、字符区间），可随时回原文核对。

重要边界：
    - 摘要**不能替代原始数据文件**：数据读取仍由 A9 执行器读真实文件；
    - 摘要里没有的信息不编造，只标 uncertain；
    - 原文不落库（体积大），库里只存块索引与摘要；需要原文时按 file_id 重新读取。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

CHUNK_VERSION = "longctx-v1"
DEFAULT_MAX_CHARS = 1200

# 各阶段的检索关键词（越靠前权重越高）
STAGE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "codegen": (
        "变量", "字段", "列", "数据", "口径", "单位", "样本", "区间", "方法", "模型",
        "回归", "公式", "计算", "要求", "因变量", "自变量", "控制变量", "缺失", "清洗",
    ),
    "decision": (
        "目标", "目的", "要求", "任务", "假设", "结论", "回答", "说明", "比较", "检验",
    ),
    "fix": (
        "错误", "异常", "约束", "口径", "变量", "方法", "要求", "不得", "必须", "格式",
    ),
    "validate": (
        "口径", "定义", "公式", "指标", "显著", "样本", "标准误", "t 值", "p 值", "R2", "要求",
    ),
}

_FIELD_PATTERNS: dict[str, tuple[str, ...]] = {
    "goals": ("研究目标", "研究目的", "目的", "目标", "本文", "本报告"),
    "requirements": ("要求", "需要", "必须", "应当", "请", "作业", "任务", "输出"),
    "variables": ("变量", "字段", "指标", "列", "因变量", "自变量", "解释变量", "被解释变量", "控制变量"),
    "data_definitions": ("数据", "口径", "单位", "频率", "样本", "区间", "缺失", "清洗", "缩尾"),
    "methods": ("方法", "模型", "回归", "检验", "GARCH", "CAPM", "VAR", "面板", "固定效应", "工具变量"),
    "constraints": ("约束", "限制", "不得", "禁止", "显著", "置信", "假设", "前提"),
    "numbers_formulas": ("公式", "=", "％", "%", "系数", "标准差", "t 值", "p 值"),
    "notes": ("注意", "说明", "补充", "特别", "备注"),
}

FIELD_LABELS = {
    "goals": "研究目标",
    "requirements": "任务要求",
    "variables": "变量定义",
    "data_definitions": "数据口径",
    "methods": "分析方法",
    "constraints": "模型约束",
    "numbers_formulas": "重要数值/公式",
    "notes": "用户特别说明",
}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") or s.startswith("+---") or bool(re.match(r"^\s*[-|: ]{5,}$", s))


def split_chunks(text: str, *, source: str = "", max_chars: int = DEFAULT_MAX_CHARS) -> list[dict]:
    """按标题/空行/表格边界分块；超长块按句子再切，保持字符区间可追溯。"""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip():
        return []
    max_chars = max(200, int(max_chars))

    blocks: list[tuple[int, int, str, str]] = []  # (start, end, kind, heading)
    offset = 0
    buffer_start: int | None = None
    buffer_kind = "paragraph"
    heading = ""
    table_start: int | None = None

    def flush(end: int) -> None:
        nonlocal buffer_start
        if buffer_start is None:
            return
        blocks.append((buffer_start, end, buffer_kind, heading))
        buffer_start = None

    for line in raw.splitlines(keepends=True):
        start = offset
        end = offset + len(line)
        offset = end
        stripped = line.strip()

        if stripped.startswith("#"):
            flush(start)
            if table_start is not None:
                table_start = None
            heading = stripped.lstrip("#").strip()[:120]
            buffer_start, buffer_kind = start, "heading"
            # 标题与紧随其后的正文合并成一个块更省检索成本：标题块先单独收，下一行正文另起
            blocks.append((start, end, "heading", heading))
            buffer_start = None
            continue

        if not stripped:
            flush(start)
            table_start = None
            continue

        if _is_table_line(line):
            if buffer_start is None:
                buffer_start, buffer_kind = start, "table"
            table_start = table_start if table_start is not None else start
            continue

        if table_start is not None:
            # 表格结束后紧接着的正文另起一块
            flush(table_start)
            table_start = None
            buffer_start, buffer_kind = start, "paragraph"
            continue

        if buffer_start is None:
            buffer_start, buffer_kind = start, "paragraph"

    flush(len(raw))

    chunks: list[dict] = []
    for start, end, kind, head in blocks:
        body = raw[start:end]
        if not body.strip():
            continue
        cursor = 0
        while cursor < len(body):
            piece = body[cursor : cursor + max_chars]
            if len(body) - (cursor + len(piece)) < 120:  # 尾巴太短就并进当前块
                piece = body[cursor:]
            c_start, c_end = start + cursor, start + cursor + len(piece)
            chunks.append(
                {
                    "id": f"C{len(chunks) + 1:02d}",
                    "source": source,
                    "start": c_start,
                    "end": c_end,
                    "kind": kind,
                    "heading": head,
                    "text": piece.strip("\n"),
                }
            )
            cursor += len(piece)

    for c in chunks:
        c["chars"] = len(c["text"])
        c["preview"] = c["text"].replace("\n", " ")[:180]
    return chunks


def extract_fields(chunks: list[dict]) -> dict[str, list[dict]]:
    """从块里抽取结构化信息（确定性关键词匹配），每条都带原文来源。"""
    fields: dict[str, list[dict]] = {k: [] for k in _FIELD_PATTERNS}
    for chunk in chunks:
        for line in chunk["text"].splitlines():
            s = line.strip().lstrip("-*| ").strip()
            if len(s) < 2:
                continue
            for key, words in _FIELD_PATTERNS.items():
                if len(fields[key]) >= 8:
                    continue
                if any(w.lower() in s.lower() for w in words):
                    item = {
                        "text": s[:300],
                        "source": chunk.get("source") or "",
                        "chunk_id": chunk["id"],
                        "start": chunk["start"],
                        "end": min(chunk["end"], chunk["start"] + len(s)),
                        "confidence": "confirmed",
                    }
                    if all(x["text"] != item["text"] for x in fields[key]):
                        fields[key].append(item)
    return fields


@dataclass
class LongContext:
    text: str = ""
    source: str = ""
    meta: dict = field(default_factory=dict)
    chunks: list[dict] = field(default_factory=list)
    fields: dict[str, list[dict]] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return bool(self.meta.get("enabled"))

    def meta_for_record(self) -> dict:
        """落库/导出用：只保留索引、摘要和来源，不存原文全文。"""
        return self.meta

    def render(self, stage: str, *, question: str = "", budget: int = 2600) -> str:
        """按阶段检索相关片段，渲染成带来源的文本块（预算内）。"""
        if not self.chunks:
            return ""
        budget = max(400, int(budget))
        keywords = list(STAGE_KEYWORDS.get(stage, ())) + [w for w in re.split(r"[\s，,。；;、]+", question or "") if len(w) >= 2]
        scored: list[tuple[int, dict]] = []
        for index, chunk in enumerate(self.chunks):
            text = chunk["text"]
            score = 0
            for rank, kw in enumerate(keywords):
                if kw and kw.lower() in text.lower():
                    score += max(1, 12 - rank)
            if chunk["kind"] == "heading":
                score += 2
            if index == 0:
                score += 3
            scored.append((score, chunk))

        scored.sort(key=lambda x: (-x[0], x[1]["start"]))
        chosen: list[dict] = []
        used = 0
        for score, chunk in scored:
            if score <= 0 and chosen:
                continue
            cost = chunk["chars"] + 80
            if used + cost > budget and chosen:
                continue
            chosen.append(chunk)
            used += cost
            if used >= budget * 0.9:
                break

        if not chosen:  # 全不命中时至少给开头部分，保证不是空上下文
            for chunk in self.chunks:
                if used + chunk["chars"] > budget and chosen:
                    break
                chosen.append(chunk)
                used += chunk["chars"]

        chosen.sort(key=lambda c: c["start"])
        lines = [
            f"（长文档已按 {self.meta.get('chunk_chars')} 字符分块，共 {len(self.chunks)} 块；"
            f"以下仅为与「{stage}」阶段相关的片段，关键约束以原文为准）"
        ]
        for chunk in chosen:
            lines.append(
                f"[来源：{chunk.get('source') or '题目'}｜{chunk['id']}｜字符 {chunk['start']}-{chunk['end']}"
                f"｜{chunk.get('heading') or chunk['kind']}]\n{chunk['text'].strip()}"
            )
        return "\n\n".join(lines)


def build(
    text: str,
    *,
    source: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
    threshold: int = 4000,
) -> LongContext:
    """构建长上下文索引；短文本不做分块（enabled=False，行为与原来一致）。"""
    raw = (text or "").strip()
    if len(raw) <= max(0, int(threshold)):
        return LongContext(
            text=raw,
            source=source,
            meta={
                "version": CHUNK_VERSION,
                "enabled": False,
                "reason": f"原文 {len(raw)} 字符，未超过分块阈值 {threshold}",
                "source": source,
                "total_chars": len(raw),
                "chunk_count": 0,
                "chunk_chars": max_chars,
                "chunks": [],
                "summary": {},
                "uncertain": [],
                "created_at": _now(),
            },
        )

    chunks = split_chunks(raw, source=source, max_chars=max_chars)
    fields = extract_fields(chunks)
    uncertain = [FIELD_LABELS[k] for k, v in fields.items() if not v]
    summary = {
        FIELD_LABELS[k]: [x["text"] for x in v[:6]] for k, v in fields.items()
    }
    meta = {
        "version": CHUNK_VERSION,
        "enabled": True,
        "reason": f"原文 {len(raw)} 字符，超过阈值 {threshold}，已启用分块+摘要+按需检索",
        "source": source,
        "total_chars": len(raw),
        "chunk_count": len(chunks),
        "chunk_chars": max_chars,
        "threshold": int(threshold),
        "chunks": [
            {
                "id": c["id"],
                "source": c["source"],
                "start": c["start"],
                "end": c["end"],
                "kind": c["kind"],
                "heading": c["heading"],
                "chars": c["chars"],
                "preview": c["preview"],
            }
            for c in chunks
        ],
        "summary": summary,
        "uncertain": uncertain,
        "trace_note": "原文不落库；按 source + 字符区间可从题目文件重新读取核对",
        "created_at": _now(),
    }
    return LongContext(text=raw, source=source, meta=meta, chunks=chunks, fields=fields)


def render_from_meta(text: str, meta: dict, stage: str, *, question: str = "", budget: int = 2600) -> str:
    """已有索引（例如恢复执行后）时，按同样规则重建检索结果。"""
    if not meta or not meta.get("enabled"):
        return ""
    chunks = split_chunks(text, source=str(meta.get("source") or ""), max_chars=int(meta.get("chunk_chars") or DEFAULT_MAX_CHARS))
    ctx = LongContext(text=text, source=str(meta.get("source") or ""), meta=meta, chunks=chunks)
    return ctx.render(stage, question=question, budget=budget)
