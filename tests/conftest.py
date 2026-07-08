"""pytest 共享夹具。

测试 device 约定(AGENTS.md 第二节、plan.md 阶段 0):
- 默认全部测试在 CPU 上跑;
- 检测到 CUDA 时,标记 `physics` 的测试在 cuda 上再跑一遍
  (由 tests/conftest.py 的 parametrize 实现 CPU/GPU 双通)。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 让 tests/ 能 import src 下的包(未 pip install 时)
_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _torch_cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


HAVE_CUDA = _torch_cuda_available()
