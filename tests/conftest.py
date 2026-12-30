"""pytest 共享夹具。

`tests/test_validation.py` 里的 scenario 函数历史上用参数名 `tmp`，
但仓库里既没有 conftest 也没有该 fixture，pytest 收集时会直接报
`fixture 'tmp' not found`。这里补一个等价于 `tmp_path` 的临时目录夹具，
不改变任何测试断言，也不跳过测试。
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture()
def tmp(tmp_path: Path) -> Path:
    """兼容旧测试的参数名：每个用例一个独立临时目录。"""
    return tmp_path
