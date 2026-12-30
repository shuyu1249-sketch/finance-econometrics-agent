"""Pydantic 请求模型：进后端的参数都在这里校验一遍。

注意：响应结构按前端契约直接返回 dict（前端会做字段归一化），
但所有“进来”的数据都必须过一遍这里，避免脏数据进数据库。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Kind = Literal["question", "data", "eval"]


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class SessionRequest(BaseModel):
    """POST /api/auth/session 允许空对象 {}。"""

    model_config = ConfigDict(extra="ignore")


class QuestionIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str = ""
    file_id: str | None = None

    @field_validator("file_id", mode="before")
    @classmethod
    def _blank_to_none(cls, v: Any) -> Any:
        if v is None:
            return None
        v = str(v).strip()
        return v or None


class DataFileIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    file_id: str = ""
    name: str = ""
    format: str = ""
    size: int | None = None

    @field_validator("file_id")
    @classmethod
    def _need_id(cls, v: str) -> str:
        v = (v or "").strip()
        if not v:
            raise ValueError("data_files 中的 file_id 不能为空")
        return v


class ExperimentOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    max_retries: int = Field(default=3, ge=0, le=10)
    max_retry: int | None = Field(default=None, ge=0, le=10)
    language: str = "python"

    @model_validator(mode="after")
    def _sync_retry(self) -> "ExperimentOptions":
        # 文档里同时出现过 max_retries 与 max_retry，统一成 max_retries
        if self.max_retry is not None:
            self.max_retries = self.max_retry
        return self


class ExperimentCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question: QuestionIn | str = Field(default_factory=QuestionIn)
    data_files: list[DataFileIn] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    options: ExperimentOptions = Field(default_factory=ExperimentOptions)

    @field_validator("question", mode="before")
    @classmethod
    def _question_as_text(cls, v: Any) -> Any:
        if v is None:
            return QuestionIn()
        if isinstance(v, str):
            return QuestionIn(text=v)
        return v

    @field_validator("models")
    @classmethod
    def _clean_models(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for item in v or []:
            mid = str(item or "").strip()
            if mid and mid not in out:
                out.append(mid)
        if len(out) > 12:
            raise ValueError("一次最多选择 12 个模型")
        return out

    @field_validator("data_files")
    @classmethod
    def _clean_files(cls, v: list[DataFileIn]) -> list[DataFileIn]:
        if len(v) > 30:
            raise ValueError("一次最多提交 30 个数据文件")
        seen: list[DataFileIn] = []
        for f in v:
            if all(x.file_id != f.file_id for x in seen):
                seen.append(f)
        return seen


class CancelRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ClarifyAnswerIn(BaseModel):
    """用户补充回答的一条：question/id 指向被问的问题，answer 是补充内容。"""

    model_config = ConfigDict(extra="ignore")

    id: str = ""
    question: str = ""
    answer: str = ""


class ClarifyRequest(BaseModel):
    """POST /api/experiment/{id}/clarify：补充关键信息后继续原任务。"""

    model_config = ConfigDict(extra="ignore")

    answers: list[ClarifyAnswerIn] = Field(default_factory=list)

    @field_validator("answers")
    @classmethod
    def _clean(cls, v: list[ClarifyAnswerIn]) -> list[ClarifyAnswerIn]:
        out: list[ClarifyAnswerIn] = []
        for item in v or []:
            answer = (item.answer or "").strip()
            if not answer:
                continue
            out.append(ClarifyAnswerIn(id=item.id, question=item.question, answer=answer))
        if not out:
            raise ValueError("请至少填写一条补充说明")
        if sum(len(x.answer) for x in out) > 8000:
            raise ValueError("补充说明过长（合计上限 8000 字符）")
        return out


class ModelCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=120)
    version: str = ""
    provider: str = ""
    enabled: bool = True
    note: str = ""

    @field_validator("id")
    @classmethod
    def _id_pattern(cls, v: str) -> str:
        v = v.strip()
        if not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError("模型 ID 只能包含字母、数字、下划线、连字符")
        return v


class ModelUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    version: str | None = None
    provider: str | None = None
    enabled: bool | None = None
    note: str | None = None
    # 第二阶段新增（可选字段，老请求不带它时行为不变）：
    # 允许管理员在后台改接口地址；留空字符串表示回落到 .env 里的默认地址。
    # 密钥依旧只能在 .env 里改，不接受通过接口写入。
    base_url: str | None = Field(default=None, max_length=300)


class RuleUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str = Field(min_length=1)
    note: str = ""


class EvalItemIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=60)
    question: str = Field(min_length=1)
    category: str = ""
    difficulty: str = ""
    dataset: str = ""
    file_id: str = ""
    files: list[dict] = Field(default_factory=list)
    standard_answer: str = ""
    metrics: list[Any] = Field(default_factory=list)
    scoring: str = ""

    @field_validator("metrics")
    @classmethod
    def _metrics_clean(cls, v: list[Any]) -> list[Any]:
        out = []
        for m in v or []:
            if isinstance(m, str):
                out.append({"label": m, "value": "", "tolerance": ""})
            elif isinstance(m, dict):
                out.append(
                    {
                        "label": str(m.get("label") or m.get("name") or m.get("key") or ""),
                        "value": "" if m.get("value") is None else str(m.get("value")),
                        "tolerance": "" if m.get("tolerance") is None else str(m.get("tolerance")),
                    }
                )
        return out


class EvalImportIn(BaseModel):
    """批量导入：保持宽松，字段名在 service 里做兼容映射（id/title/text/cat 等）。"""

    model_config = ConfigDict(extra="ignore")

    items: list[dict] = Field(default_factory=list)

    @field_validator("items")
    @classmethod
    def _limit(cls, v: list[dict]) -> list[dict]:
        if len(v) > 2000:
            raise ValueError("单次最多导入 2000 道题")
        return v


class EvalRunIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    system: str = "agent"
    items: str = "all"

    @field_validator("system")
    @classmethod
    def _system(cls, v: str) -> str:
        v = (v or "").strip().lower()
        if v not in {"agent", "workday", "trae"}:
            raise ValueError("system 只支持 agent / workday / trae")
        return v
