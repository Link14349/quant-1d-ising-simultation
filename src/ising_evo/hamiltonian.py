"""matrix-free 与稠密 Ising 哈密顿量。

数学定义(AGENTS.md 第一节第 6 条,比特序固定):
    H = -J Σ_i σ^z_i σ^z_{i+1}  -  h_x Σ_i σ^x_i  -  h_z Σ_i σ^z_i

约定:
- 态矢量长度 2^n,reshape 为 (2,)^n 时 site 0 对应第 0 轴(最高位);
- 计算基 |s_0 … s_{n-1}⟩ 的扁平索引 k = Σ_i s_i · 2^(n-1-i),s_i∈{0,1};
- σ^z|0⟩=+|0⟩, σ^z|1⟩=-|1⟩; σ^x 为比特翻转;
- 全程 complex128 / float64;device 从 `backend` 获取。

本期 J/h_x/h_z 为标量;接口在构造时接受可广播为长度 n 数组的参数,
内部 `_as_site_array` 统一扩展,为逐格点不均匀耦合预留(本期不测试数组输入)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch

from .backend import get_device, torch_dtype_complex, torch_dtype_float


def _as_site_array(value: float | torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    """将标量或可广播张量扩展为长度 n 的 float64 向量(逐格点参数预留)。"""
    if isinstance(value, torch.Tensor):
        t = value.to(device=device, dtype=torch_dtype_float())
        if t.numel() == 1:
            return t.reshape(()).expand(n).clone()
        if t.numel() != n:
            raise ValueError(f"参数长度必须为 1 或 n={n},得到 {t.numel()}")
        return t.reshape(n)
    return torch.full((n,), float(value), device=device, dtype=torch_dtype_float())


@dataclass
class IsingHamiltonian:
    """一维横场 Ising 哈密顿量(H 作用与可选稠密构造)。

    Attributes:
        n: 格点数(1..16)。
        J: 最近邻 zz 耦合(标量;可广播数组预留)。
        h_x: 横场(标量;可广播数组预留)。
        h_z: 纵场(标量;可广播数组预留)。
        bc: 边界条件 ``"obc"`` 或 ``"pbc"``。
        device: 可选 device 覆盖;默认 ``backend.get_device()``。
    """

    n: int
    J: float | torch.Tensor = 1.0
    h_x: float | torch.Tensor = 1.0
    h_z: float | torch.Tensor = 0.0
    bc: Literal["obc", "pbc"] = "obc"
    device: str | None = None

    _diag: torch.Tensor = field(init=False, repr=False)
    _flip_indices: torch.Tensor = field(init=False, repr=False)
    _J_arr: torch.Tensor = field(init=False, repr=False)
    _hx_arr: torch.Tensor = field(init=False, repr=False)
    _hz_arr: torch.Tensor = field(init=False, repr=False)
    _device: torch.device = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"n 必须 >= 1,得到 {self.n}")
        if self.n > 16:
            raise ValueError(f"n 必须 <= 16,得到 {self.n}")
        if self.bc not in ("obc", "pbc"):
            raise ValueError(f"bc 必须为 'obc'/'pbc',得到 {self.bc!r}")

        self._device = torch.device(self.device or get_device())
        self._J_arr = _as_site_array(self.J, max(self.n - 1, 1), self._device)
        self._hx_arr = _as_site_array(self.h_x, self.n, self._device)
        self._hz_arr = _as_site_array(self.h_z, self.n, self._device)
        self._build_operators()

    @property
    def dim(self) -> int:
        return 1 << self.n

    def _build_operators(self) -> None:
        """预计算对角向量与 σ^x 翻转 gather 索引表。"""
        n = self.n
        dim = self.dim
        device = self._device
        fdt = torch_dtype_float()

        indices = torch.arange(dim, device=device, dtype=torch.int64)
        shifts = torch.arange(n - 1, -1, -1, device=device, dtype=torch.int64)
        bits = (indices.unsqueeze(-1) >> shifts) & 1
        z = 1.0 - 2.0 * bits.to(fdt)

        zz = torch.zeros(dim, device=device, dtype=fdt)
        for i in range(n - 1):
            J_i = self._J_arr[i] if self._J_arr.numel() >= n - 1 else self._J_arr[0]
            zz = zz - J_i * z[:, i] * z[:, i + 1]
        if self.bc == "pbc" and n > 1:
            J_last = self._J_arr[min(n - 2, 0)]
            zz = zz - J_last * z[:, n - 1] * z[:, 0]

        hz_sum = torch.zeros(dim, device=device, dtype=fdt)
        for i in range(n):
            hz_sum = hz_sum - self._hz_arr[i] * z[:, i]

        self._diag = zz + hz_sum

        site_ids = torch.arange(n, device=device, dtype=torch.int64)
        flip_masks = 1 << (n - 1 - site_ids)
        self._flip_indices = indices.unsqueeze(-1) ^ flip_masks.unsqueeze(0)

    def apply_H(self, psi: torch.Tensor) -> torch.Tensor:
        """matrix-free 哈密顿量作用 H|ψ⟩。

        Args:
            psi: 形状 (2^n,) 的 complex128 态矢量。

        Returns:
            同形状 H|ψ⟩。
        """
        if psi.shape != (self.dim,):
            raise ValueError(f"psi 形状必须为 ({self.dim},),得到 {tuple(psi.shape)}")
        if psi.device != self._device:
            psi = psi.to(self._device)

        out = psi * self._diag.to(dtype=psi.dtype)

        if torch.any(self._hx_arr != 0):
            flipped = torch.stack(
                [psi[self._flip_indices[:, i]] for i in range(self.n)],
                dim=-1,
            )
            out = out - flipped @ self._hx_arr.to(dtype=psi.dtype)

        return out

    def dense_H(self) -> torch.Tensor:
        """构造稠密 H 矩阵(2^n × 2^n),仅用于 n ≤ 12 验证与本征分解。

        Raises:
            ValueError: n > 12 时禁止构造(AGENTS.md 第一节第 2 条)。
        """
        if self.n > 12:
            raise ValueError(
                f"dense_H 仅支持 n<=12(AGENTS.md 第一节第 2 条),当前 n={self.n}"
            )
        dtype = torch_dtype_complex()
        dim = self.dim
        H = torch.zeros(dim, dim, dtype=dtype, device=self._device)
        for col in range(dim):
            e = torch.zeros(dim, dtype=dtype, device=self._device)
            e[col] = 1.0
            H[:, col] = self.apply_H(e)
        return H

    def expect_energy(self, psi: torch.Tensor) -> torch.Tensor:
        """计算 ⟨ψ|H|ψ⟩(实数标量 Tensor)。"""
        return torch.real(torch.vdot(psi, self.apply_H(psi)))


def make_hamiltonian(
    n: int,
    J: float | torch.Tensor = 1.0,
    h_x: float | torch.Tensor = 1.0,
    h_z: float | torch.Tensor = 0.0,
    bc: Literal["obc", "pbc"] = "obc",
    device: str | None = None,
) -> IsingHamiltonian:
    """构造 ``IsingHamiltonian`` 的便捷工厂。"""
    return IsingHamiltonian(n=n, J=J, h_x=h_x, h_z=h_z, bc=bc, device=device)
