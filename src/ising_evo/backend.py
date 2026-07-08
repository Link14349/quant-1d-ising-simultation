"""后端单一配置点:全项目 device / dtype 只从此处获取。

硬性约束(AGENTS.md 第一节第 1 条、第二节):
- dtype 全程 complex128(运行时张量)/ float64(实参数与对角向量);
- device 自动选择(`"cuda" if available else "cpu"`),CPU/GPU 双通,
  不得写死 `.cuda()`;测试与运行时代码一律通过本模块取 device;
- 允许在测试中临时切到 CPU(通过 `set_device("cpu")` 上下文),
  测试结束应恢复,避免污染其它用例。

本模块在 import 时探测一次 CUDA,之后通过 `set_device` 显式覆盖。
不直接 import torch 之外的 GPU 库;若 torch 不可用(纯文档检查场景),
`get_device()` 退化为 `"cpu"`,但运行时物理代码假定 torch 已安装。
"""

from __future__ import annotations

import threading

try:
    import torch
    _TORCH_OK = True
except ImportError:  # pragma: no cover - 仅在纯文档/无依赖环境触发
    torch = None
    _TORCH_OK = False

# ---------------------------------------------------------------------------
# dtype 常量:全项目唯一来源
# ---------------------------------------------------------------------------
DEFAULT_DTYPE = "complex128"
_FLOAT64 = "float64"


def get_dtype() -> str:
    """返回运行时复态矢量用的 dtype 名(`"complex128"`)。

    返回字符串而非 torch.dtype,便于在不 import torch 的配置层使用;
    实际构造张量时再 `getattr(torch, get_dtype())()`。
    """
    return DEFAULT_DTYPE


def get_float_dtype() -> str:
    """返回实参数 / 对角向量用的 float dtype 名(`"float64"`)。"""
    return _FLOAT64


# ---------------------------------------------------------------------------
# device:线程本地,默认自动探测
# ---------------------------------------------------------------------------
_LOCK = threading.Lock()
_GLOBAL_DEVICE: str | None = None
_TLS = threading.local()


def _detect_default_device() -> str:
    if not _TORCH_OK:
        return "cpu"
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def get_device() -> str:
    """返回当前应使用的 device 名(`"cuda"` 或 `"cpu"`)。

    优先级:线程本地覆盖 > 全局覆盖 > import 时自动探测。
    返回字符串;调用方用 `torch.device(get_device())` 或直接传给
    张量构造的 `device=` 参数。
    """
    tls = getattr(_TLS, "device", None)
    if tls is not None:
        return tls
    if _GLOBAL_DEVICE is not None:
        return _GLOBAL_DEVICE
    return _detect_default_device()


def set_device(device: str | None) -> None:
    """设置全局 device 覆盖;传 `None` 恢复自动探测。

    非线程本地,影响所有后续 `get_device()` 调用(除非线程本地已设)。
    测试中需临时切 CPU 时建议用 `device_context` 而非直接调用本函数,
    以保证恢复。
    """
    global _GLOBAL_DEVICE
    with _LOCK:
        if device is not None and device not in ("cpu", "cuda"):
            raise ValueError(f"device 必须为 'cpu' / 'cuda' / None,得到 {device!r}")
        _GLOBAL_DEVICE = device


def _set_tls_device(device: str | None) -> None:
    if device is not None and device not in ("cpu", "cuda"):
        raise ValueError(f"device 必须为 'cpu' / 'cuda' / None,得到 {device!r}")
    _TLS.device = device


import contextlib


@contextlib.contextmanager
def device_context(device: str):
    """线程本地的 device 上下文,退出时恢复。

    用于测试在 CPU 上跑、或临时强制某 device 的场景:
        with device_context("cpu"):
            ...  # 此块内 get_device() == "cpu"
    """
    saved = getattr(_TLS, "device", None)
    _set_tls_device(device)
    try:
        yield
    finally:
        _set_tls_device(saved)


def torch_dtype_complex():
    """返回 torch.complex128 对象(便捷封装)。"""
    return getattr(torch, get_dtype())


def torch_dtype_float():
    """返回 torch.float64 对象(便捷封装)。"""
    return getattr(torch, get_float_dtype())


def torch_device():
    """返回 `torch.device(get_device())`。"""
    return torch.device(get_device())


def is_cuda() -> bool:
    """当前 device 是否为 cuda(便捷判断,用于条件分支如 batched SVD)。"""
    return get_device() == "cuda"
