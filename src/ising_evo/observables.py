"""可观测量:⟨σ^x⟩, ⟨σ^z⟩, 能量(复用 hamiltonian)。

约定:site 0 = 最高位(与 hamiltonian/entropy 一致)。
"""

from __future__ import annotations

import torch

from .backend import torch_dtype_float
from .hamiltonian import IsingHamiltonian


def _site_z_expectation_diag(n: int, site: int, device: torch.device) -> torch.Tensor:
    """σ^z_site 在计算基下的对角本征值向量(长度 2^n)。"""
    dim = 1 << n
    indices = torch.arange(dim, device=device, dtype=torch.int64)
    bit = (indices >> (n - 1 - site)) & 1
    return (1.0 - 2.0 * bit.to(torch_dtype_float()))


def expect_sz(ham: IsingHamiltonian, psi: torch.Tensor, site: int) -> float:
    """⟨σ^z_site⟩。"""
    diag = _site_z_expectation_diag(ham.n, site, ham._device).to(dtype=psi.real.dtype)
    w = (psi.conj() * psi).real
    return torch.dot(w, diag).item()


def expect_sx(ham: IsingHamiltonian, psi: torch.Tensor, site: int) -> float:
    """⟨σ^x_site⟩。"""
    flipped = psi[ham._flip_indices[:, site]]
    return torch.real(torch.vdot(psi, flipped)).item()


def expect_sz_all(ham: IsingHamiltonian, psi: torch.Tensor) -> torch.Tensor:
    """全部格点 ⟨σ^z_i⟩,形状 (n,) float64。"""
    w = (psi.conj() * psi).real
    out = torch.zeros(ham.n, device=ham._device, dtype=torch_dtype_float())
    for i in range(ham.n):
        diag = _site_z_expectation_diag(ham.n, i, ham._device).to(dtype=w.dtype)
        out[i] = torch.dot(w, diag)
    return out.to(torch_dtype_float())


def expect_sx_all(ham: IsingHamiltonian, psi: torch.Tensor) -> torch.Tensor:
    """全部格点 ⟨σ^x_i⟩,形状 (n,) float64。"""
    out = torch.zeros(ham.n, device=ham._device, dtype=torch_dtype_float())
    for i in range(ham.n):
        out[i] = expect_sx(ham, psi, i)
    return out
