"""标准纠缠态构造(测试与物理基准用)。"""

from __future__ import annotations

import math

import torch

from ising_evo.backend import torch_dtype_complex


def bell_state(device: str = "cpu") -> torch.Tensor:
    """两格点 Bell 态 (|00⟩+|11⟩)/√2,site 0 = MSB。"""
    psi = torch.zeros(4, device=device, dtype=torch_dtype_complex())
    amp = 1.0 / math.sqrt(2.0)
    psi[0] = amp
    psi[3] = amp
    return psi


def ghz_state(n: int, device: str = "cpu") -> torch.Tensor:
    """n 格点 GHZ 态 (|0…0⟩+|1…1⟩)/√2。"""
    dim = 1 << n
    psi = torch.zeros(dim, device=device, dtype=torch_dtype_complex())
    amp = 1.0 / math.sqrt(2.0)
    psi[0] = amp
    psi[dim - 1] = amp
    return psi


def w_state(n: int, device: str = "cpu") -> torch.Tensor:
    """n 格点 W 态 (|10…0⟩+|01…0⟩+…)/√n。"""
    dim = 1 << n
    psi = torch.zeros(dim, device=device, dtype=torch_dtype_complex())
    amp = 1.0 / math.sqrt(n)
    for i in range(n):
        idx = 1 << (n - 1 - i)
        psi[idx] = amp
    return psi
