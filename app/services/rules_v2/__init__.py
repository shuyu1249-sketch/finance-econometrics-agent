"""规则引擎 V2.0（《金融计量 AI Agent 任务执行规则 V2.0》的后端落地）。

对外只需要 `engine.assess()`：它把规则变成结构化识别、执行计划、方法参数、数据质量报告、
机器核对与输出要素清单，供 runner / 提示词 / A12 / A14 直接调用。
"""

from app.services.rules_v2 import checker, classify, dataquality, engine, loader, output, planner
from app.services.rules_v2.engine import Assessment, assess

__all__ = [
    "assess",
    "Assessment",
    "TaskProfile",
    "Plan",
    "DataQualityReport",
    "checker",
    "classify",
    "dataquality",
    "engine",
    "loader",
    "output",
    "planner",
]
