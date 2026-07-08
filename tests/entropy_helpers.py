"""Bell/GHZ/W 等测试用态(仅 tests 使用)。"""

from __future__ import annotations

import math

import torch

from ising_evo.backend import torch_dtype_complex


def bell_state(device: str = "cpu") -> torch.Tensor:
    """|Φ+⟩ = (|00⟩ + |11⟩)/√2,n=2。"""
    psi = torch.zeros(4, device=device, dtype=torch_dtype_complex())
    psi[0] = 1.0 / math.sqrt(2)
    psi[3] = 1.0 / math.sqrt(2)
    return psi


def ghz_state(n: int, device: str = "cpu") -> torch.Tensor:
    """|GHZ⟩ = (|0…0⟩ + |1…1⟩)/√2。"""
    dim = 1 << n
    psi = torch.zeros(dim, device=device, dtype=torch_dtype_complex())
    psi[0] = 1.0 / math.sqrt(2)
    psi[-1] = 1.0 / math.sqrt(2)
    return psi


def w_state(n: int, device: str = "cpu") -> torch.Tensor:
    """|W⟩ = (|10…0⟩ + |010…⟩ + …)/√n (单 excitation)。"""
    dim = 1 << n
    psi = torch.zeros(dim, device=device, dtype=torch_dtype_complex())
    for i in range(n):
        idx = 1 << (n - 1 - i)
        psi[idx] = 1.0 / math.sqrt(n)
    return psi
