"""初始化数据：管理员账号（从 .env 读取）、模型目录、四类规则。

幂等：重复启动不会覆盖管理员改过的规则，也不会重复建账号。
"""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import AdminUser, Rule
from app.services import model_service
from app.utils.security import hash_password
from app.utils.time import now_iso

logger = logging.getLogger(__name__)

RULE_SEEDS: dict[str, dict[str, str]] = {
    "answer": {
        "name": "答题规则",
        "text": """# 金融计量学答题规则

## 一、答案结构（必须按顺序输出）
1. 模型设定：写出待估计的方程、变量含义、样本期与数据来源。
2. 估计结果：报告系数、标准误、t 值、R²（或对应模型的关键统计量）。
3. 检验过程：写明检验名称、原假设 H0 / 备择假设 H1、显著性水平。
4. 结论：用 2—4 句中文直接回答题目所问，小数位与题目要求一致。

## 二、书写要求
- 先给结论，再给推导过程；每个数值说明单位与含义。
- 涉及假设时，明确写出 H0 与 H1。
- 不得省略题目中的任何小问；如果某小问无法完成，必须说明原因。
- 小数位：系数保留 3 位，t 值与 F 值保留 2 位，p 值保留 4 位。

## 三、禁止事项
- 不得编造数据、统计量或检验结果。
- 不得用“显然”“显然成立”代替实际计算。
- 不得给出与计算结果矛盾的结论（例如 p 值大于 0.05 却称“显著”）。""",
    },
    "data": {
        "name": "数据处理规范",
        "text": """# 数据处理规范

1. 读取后先体检：输出 shape、列名、数据类型、缺失值比例、描述性统计（均值、标准差、最小最大值）。
2. 时间序列：按日期升序排序，检查重复日期与交易日缺口，并说明处理方式。
3. 收益率构造：价格一律取对数收益率 r_t = ln(P_t) − ln(P_t−1)，首行缺失值剔除。
4. 缺失值：连续变量用前值填充或整行删除；必须在答案中写明用了哪种方式、影响多少观测。
5. 频率对齐：日频转月频用月末值，季频转年频用求和或平均（写明是哪种）。
6. 极端值：3 倍标准差以外的观测不自动剔除，需单独说明是否缩尾（winsorize）及比例。
7. 量纲：百分比与小数必须统一，答案中注明单位。
8. 中间结果：至少保留 4 位小数，最终结果按答题规则的小数位要求取整。""",
    },
    "calc": {
        "name": "计算要求",
        "text": """# 计算要求

1. 计算工具：必须用 Python，库限定 pandas / numpy / statsmodels / arch / linearmodels；不得用 Excel 手算后直接报数。
2. 标准误：OLS 同时报告经典标准误与 HC1 稳健标准误；面板模型按企业层面聚类。
3. 滞后阶数：时间序列模型必须写明阶数选择依据（AIC / BIC），并给出候选阶数范围。
4. 模型选择：面板模型说明固定效应 / 随机效应及理由，必要时报告 Hausman 检验。
5. 显著性水平：默认 5%；如题目另有要求以题目为准。
6. 数值格式：系数 3 位小数，t / F 值 2 位，p 值 4 位；极小 p 值写为 p < 0.001。
7. 可复现：给出关键代码片段（10—30 行），确保换一台电脑能算出同样的数。
8. 不得跳步：不能只给最终数字，必须给出中间统计量或代码输出。""",
    },
    "verify": {
        "name": "答案验证标准",
        "text": """# 答案验证标准

## 一、比对维度
| 维度 | 检查内容 | 权重（建议） |
| --- | --- | --- |
| 数值 | 关键统计量与独立参考答案的相对误差 | 50% |
| 结论 | 显著性判断、方向性结论是否一致 | 30% |
| 过程 | 是否覆盖题目全部小问与必要检验 | 20% |

## 二、判定口径
1. 数值一致：相对误差 ≤ 1%。
2. 数值接近：相对误差 1%—5%，视为计算路径不同但可接受。
3. 数值偏差：相对误差 > 5%，需要指出差异来源。
4. 结论一致：显著性判断（显著 / 不显著）与符号方向一致。
5. 分级：完全一致 / 数值一致但表述不同 / 部分一致 / 不一致。

## 三、差异归因（必须写明属于哪一类）
- 数据问题：样本区间、缺失值处理、频率对齐不同
- 设定问题：是否加常数、是否取对数、滞后阶数不同
- 计算问题：标准误类型、自由度、四舍五入
- 表述问题：数值相同但结论表述不同

## 四、禁止事项
- 不得用“模型自己说对”作为验证依据。
- 不得只验证最终数值而忽略中间步骤。
- 参考答案必须在看模型答案之前定稿（避免事后调整）。""",
    },
}


def seed_admin(db: Session) -> None:
    exists = db.scalar(select(AdminUser).limit(1))
    if exists is not None:
        return
    admin = AdminUser(
        public_id="a1",
        username=settings.admin_username,
        password_hash=hash_password(settings.admin_password),
        name="管理员",
        role="admin",
        created_at=now_iso(),
    )
    db.add(admin)
    db.commit()
    logger.warning(
        "已创建初始管理员账号 %s（密码来自 .env 的 ADMIN_PASSWORD，请登录后尽快修改 .env）",
        settings.admin_username,
    )


def seed_rules(db: Session) -> None:
    for key, payload in RULE_SEEDS.items():
        row = db.get(Rule, key)
        if row is not None:
            continue
        db.add(
            Rule(
                key=key,
                name=payload["name"],
                version="v1",
                text=payload["text"],
                updated_at=now_iso(),
            )
        )
    db.commit()


def seed_all(db: Session) -> None:
    seed_admin(db)
    model_service.seed_models(db)
    seed_rules(db)
