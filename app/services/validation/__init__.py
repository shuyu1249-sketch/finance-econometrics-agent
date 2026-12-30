"""A12 独立结果校验模块（独立于 A10 的模型判断）。

对外只需要两个函数：
- `validate_run(...)`：校验一个模型最后一次真实执行结果，返回结构化报告；
- `validate_many(...)`：多模型逐个独立校验。

版本号：VALIDATION_VERSION。后续 A13/A14 读 `experiments.validation_json` 即可。
"""

from app.services.validation.models import (
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_PASSED,
    STATUS_UNVERIFIABLE,
    Check,
    ValidationReport,
)
from app.services.validation.validator import VALIDATION_VERSION, final_attempt, validate_many, validate_run

__all__ = [
    "VALIDATION_VERSION",
    "Check",
    "ValidationReport",
    "STATUS_PASSED",
    "STATUS_PARTIAL",
    "STATUS_FAILED",
    "STATUS_UNVERIFIABLE",
    "validate_run",
    "validate_many",
    "final_attempt",
]
