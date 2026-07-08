"""backend.py 单元测试:device/dtype 单一配置点。

覆盖:
- get_dtype/get_float_dtype 返回正确字符串;
- get_device 默认探测(cuda 可用则 cuda,否则 cpu);
- set_device 全局覆盖 + None 恢复;
- device_context 线程本地上下文退出恢复;
- torch_dtype_complex/float/device 便捷封装与字符串一致;
- 非法 device 名抛 ValueError。
"""

from __future__ import annotations

import pytest

from ising_evo import backend
from ising_evo.backend import (
    DEFAULT_DTYPE,
    device_context,
    get_device,
    get_dtype,
    get_float_dtype,
    is_cuda,
    set_device,
    torch_device,
    torch_dtype_complex,
    torch_dtype_float,
)


def test_dtype_constants():
    assert DEFAULT_DTYPE == "complex128"
    assert get_dtype() == "complex128"
    assert get_float_dtype() == "float64"


def test_get_device_default_is_cpu_or_cuda():
    """set_device(None) 后应回到自动探测;合法值只有 cpu/cuda。"""
    set_device(None)
    dev = get_device()
    assert dev in ("cpu", "cuda")


def test_set_device_global_override_and_restore():
    set_device("cpu")
    assert get_device() == "cpu"
    set_device(None)
    # 恢复自动探测后仍合法
    assert get_device() in ("cpu", "cuda")


def test_set_device_rejects_invalid():
    with pytest.raises(ValueError):
        set_device("gpu")
    with pytest.raises(ValueError):
        set_device("cuda:0")  # 不接受细粒度 device 名,只接受 cpu/cuda


def test_device_context_restores():
    set_device("cpu")
    before = get_device()
    with device_context("cpu"):
        assert get_device() == "cpu"
    assert get_device() == before


@pytest.mark.skipif(not backend._TORCH_OK, reason="torch 未安装")
def test_torch_dtype_helpers():
    import torch

    assert torch_dtype_complex() == torch.complex128
    assert torch_dtype_float() == torch.float64
    assert str(torch_device()) in ("cpu", "cuda", "cuda:0")


@pytest.mark.skipif(not backend._TORCH_OK, reason="torch 未安装")
def test_is_cuda_matches_get_device():
    assert is_cuda() == (get_device() == "cuda")


@pytest.mark.skipif(not backend._TORCH_OK, reason="torch 未安装")
def test_tensors_respect_device_context():
    """在 device_context 内构造的张量应落在对应 device 上。"""
    import torch

    with device_context("cpu"):
        x = torch.zeros(4, dtype=torch_dtype_complex(), device=torch_device())
        assert x.device.type == "cpu"
        assert x.dtype == torch.complex128
