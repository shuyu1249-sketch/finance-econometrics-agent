"""题目上下文（A10 修复）：把「用户输入的题目文本」和「上传的题目文件正文」统一解析出来。

为什么单独抽一个模块：
- 代码生成（A8，codegen_service）和任务完成判断（A10，decision）必须看到**同一份**题目，
  否则两阶段理解的任务要求会不一致；
- 之前 codegen 有 _question_doc、decision 只读 experiment.question_text，
  题目文件上传时决策模型拿到的题目是空的（验收 P0 问题）；
- 放在独立模块里可以避免 codegen_service ↔ decision 互相 import 造成的循环依赖。

本模块只读数据库、不调用模型、不改任何状态。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.models import Experiment
from app.services import file_service
from app.services.llm import prompts

logger = logging.getLogger(__name__)

# 与 prompts.QUESTION_DOC_MAX 保持一致，避免两处截断长度不同导致前后理解不一致
QUESTION_DOC_MAX = prompts.QUESTION_DOC_MAX

# 题目文件读取失败 / 内容为空时的错误码（写进 decision 的 error_code，便于排查）
ERR_QUESTION_MISSING = "question_missing"
ERR_QUESTION_FILE_MISSING = "question_file_missing"
ERR_QUESTION_FILE_EMPTY = "question_file_empty"


@dataclass
class QuestionContext:
    """一次任务可用的题目信息（文本 + 题目文件正文）。"""

    text: str = ""
    doc: str = ""
    file_id: str = ""
    file_name: str = ""
    warnings: list[str] = field(default_factory=list)
    error_code: str = ""
    error_message: str = ""

    @property
    def has_text(self) -> bool:
        return bool(self.text)

    @property
    def has_doc(self) -> bool:
        return bool(self.doc)

    @property
    def has_content(self) -> bool:
        """有题目文本或题目文件正文，模型才有判据。"""
        return self.has_text or self.has_doc

    @property
    def sources(self) -> str:
        if self.has_text and self.has_doc:
            return "文本题目 + 题目文件"
        if self.has_doc:
            return "题目文件"
        if self.has_text:
            return "文本题目"
        return "无题目"


def load_question_context(db: Session, experiment: Experiment) -> QuestionContext:
    """读取题目文本与题目文件正文。

    只有「文本和文件都没有可用内容」才算致命错误（error_code 置位），
    此时调用方必须明确失败，不允许拿空题目去让模型判“已完成”。
    题目文件读不出来但有文本题目时，仍然可用，但会带一条 warning，写进决策记录。
    """
    ctx = QuestionContext(
        text=(experiment.question_text or "").strip(),
        file_id=(experiment.question_file_id or "").strip(),
        file_name=(experiment.question_file_name or "").strip(),
    )

    if ctx.file_id:
        row = file_service.get_file(db, ctx.file_id, include_deleted=True)
        if row is None:
            ctx.warnings.append(
                f"题目文件 {ctx.file_name or ctx.file_id} 在服务器上不存在或已被删除，未能读取其正文"
            )
            if not ctx.has_text:
                ctx.error_code = ERR_QUESTION_FILE_MISSING
                ctx.error_message = (
                    f"题目文件 {ctx.file_name or ctx.file_id} 不存在或已被删除，"
                    "且没有文本题目，无法判断任务是否完成"
                )
            return ctx

        ctx.file_name = ctx.file_name or row.original_name or row.file_id
        doc = _doc_of(row)
        if doc:
            ctx.doc = doc
        else:
            ctx.warnings.append(
                f"题目文件 {ctx.file_name} 没有可解析的正文内容（可能是空文件或无法解析的格式）"
            )
            if not ctx.has_text:
                ctx.error_code = ERR_QUESTION_FILE_EMPTY
                ctx.error_message = (
                    f"题目文件 {ctx.file_name} 内容为空或无法解析，"
                    "且没有文本题目，无法判断任务是否完成"
                )
            return ctx

    if not ctx.has_content and not ctx.error_code:
        ctx.error_code = ERR_QUESTION_MISSING
        ctx.error_message = "本题既没有文本题目也没有题目文件，无法判断任务是否完成"

    return ctx


def _doc_of(row) -> str:
    """题目文件正文：优先生成阶段解析出的文本，其次表格预览，最后空。

    注意：这里**不再做字符截断**。长文本交给 long_context 分块 + 按阶段检索，
    避免“截断在 4000 字符”把题目里的变量定义/模型约束切掉。
    真正的上下文预算由 prompts 的 context_block 控制（带来源标注）。
    """
    if row.text_preview:
        return row.text_preview.strip()
    if row.preview_json:
        try:
            dumped = json.dumps(row.preview_json, ensure_ascii=False)
        except (TypeError, ValueError):  # pragma: no cover - 极端脏数据
            return ""
        return dumped.strip()
    return ""


def render_for_prompt(ctx: QuestionContext) -> dict:
    """给 prompts 用的纯数据（避免 prompts 依赖 ORM）。"""
    return {
        "text": ctx.text,
        "doc": ctx.doc,
        "file_name": ctx.file_name,
        "warnings": list(ctx.warnings),
        "sources": ctx.sources,
    }
