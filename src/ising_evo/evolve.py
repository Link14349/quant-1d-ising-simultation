"""时间演化:Krylov / 本征分解 / Trotter-2 三种传播子。

统一接口 ``propagate(psi, t) -> psi_t`` 表示从 |ψ⟩ 演化时长 t:
    |ψ(t)⟩ = exp(-i H t)|ψ⟩。

约定(AGENTS.md、plan.md 阶段 2):
- Krylov(默认):自适应 Lanczos 子空间维数,容差 ``krylov_tol``,仅依赖 ``apply_H``;
- 本征分解(n ≤ 12):一次 ``eigh`` 后 ``U exp(-iEt) U†``;
- Trotter-2:对称两层 Strang — 半步 z 层 → 整步 x 层 → 半步 z 层;
  z 层 = σ^zσ^z + h_z σ^z 合并对角; x 层 = Σ σ^x_i(各格点互相对易)。

数值监控(AGENTS.md 第一节第 5 条):‖ψ‖ 与能量漂移超阈值 ``warnings.warn``,
默认不中断。
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal, Protocol

import torch

from .backend import torch_dtype_complex, torch_dtype_float
from .config import MonitorConfig
from .hamiltonian import IsingHamiltonian


def fidelity(psi1: torch.Tensor, psi2: torch.Tensor) -> float:
    """态 fidelity |⟨ψ₁|ψ₂⟩|²。"""
    return torch.abs(torch.vdot(psi1, psi2)).item() ** 2


def _lanczos_expm_coeffs(
    alphas: list[float],
    betas: list[float],
    t: float,
    device: torch.device,
) -> torch.Tensor:
    """Tridiagonal Lanczos 矩阵 T 上 exp(-iT t) e₀ 的系数(长度 m)。"""
    m = len(alphas)
    fdt = torch_dtype_float()
    T = torch.zeros(m, m, device=device, dtype=fdt)
    for i, a in enumerate(alphas):
        T[i, i] = a
    for i in range(m - 1):
        b = betas[i + 1]
        T[i, i + 1] = b
        T[i + 1, i] = b
    evals, evecs = torch.linalg.eigh(T)
    cdt = torch_dtype_complex()
    evecs_c = evecs.to(cdt)
    phases = torch.exp(-1j * evals.to(cdt) * t)
    return evecs_c @ (phases * evecs_c[0])


def _lanczos_expmv(
    basis: list[torch.Tensor],
    alphas: list[float],
    betas: list[float],
    beta0: float,
    t: float,
) -> torch.Tensor:
    """由 Lanczos 基重构 exp(-iHt)|ψ⟩ 近似。"""
    coeffs = _lanczos_expm_coeffs(alphas, betas, t, basis[0].device)
    dim = basis[0].shape[0]
    psi_t = torch.zeros(dim, device=basis[0].device, dtype=basis[0].dtype)
    for k, v in enumerate(basis):
        psi_t = psi_t + coeffs[k] * v
    return beta0 * psi_t


def krylov_propagate(
    ham: IsingHamiltonian,
    psi: torch.Tensor,
    t: float,
    tol: float = 1e-12,
    max_iter: int | None = None,
) -> torch.Tensor:
    """Krylov/Lanczos 计算 exp(-i H t)|ψ⟩(matrix-free,自适应子空间维数)。

    误差估计(Saad):末 Lanczos 系数 β_{m+1} · |e_{m-1}^T exp(-iT_m t) e_0|。
    """
    if abs(t) < 1e-15:
        return psi.clone()
    dim = ham.dim
    if max_iter is None:
        max_iter = min(dim, 500)

    beta0 = torch.linalg.vector_norm(psi).item()
    if beta0 == 0:
        return psi.clone()
    v = psi / beta0

    basis: list[torch.Tensor] = [v]
    alphas: list[float] = []
    betas: list[float] = [0.0]

    w = ham.apply_H(v)
    alpha = torch.real(torch.vdot(v, w)).item()
    alphas.append(alpha)
    w = w - alpha * v
    beta_next = torch.linalg.vector_norm(w).item()

    for _j in range(1, max_iter):
        if beta_next < 1e-15:
            break
        betas.append(beta_next)
        v_next = w / beta_next
        basis.append(v_next)

        w = ham.apply_H(v_next) - beta_next * basis[-2]
        alpha = torch.real(torch.vdot(v_next, w)).item()
        alphas.append(alpha)
        w = w - alpha * v_next
        beta_next = torch.linalg.vector_norm(w).item()

        coeffs = _lanczos_expm_coeffs(alphas, betas, t, ham._device)
        err = beta_next * abs(coeffs[-1].item())
        if err < tol:
            return _lanczos_expmv(basis, alphas, betas, beta0, t)

    return _lanczos_expmv(basis, alphas, betas, beta0, t)


def _apply_z_layer(ham: IsingHamiltonian, psi: torch.Tensor, tau: float) -> torch.Tensor:
    """exp(-i H_z tau),H_z 为 zz + hz 对角部分。"""
    phase = torch.exp(-1j * ham._diag.to(dtype=psi.dtype) * tau)
    return psi * phase


def _apply_x_layer(ham: IsingHamiltonian, psi: torch.Tensor, tau: float) -> torch.Tensor:
    """exp(-i H_x tau),H_x = -h_x Σ σ^x_i → exp(i h_x Σ σ^x_i tau)。"""
    out = psi
    for i in range(ham.n):
        hx = ham._hx_arr[i].item()
        if hx == 0.0:
            continue
        angle = hx * tau
        c = math.cos(angle)
        s = math.sin(angle)
        flipped = out[ham._flip_indices[:, i]]
        out = c * out + 1j * s * flipped
    return out


def _trotter2_step(ham: IsingHamiltonian, psi: torch.Tensor, dt: float) -> torch.Tensor:
    """单步 Trotter-2 Strang: 半步 z → 整步 x → 半步 z。"""
    out = _apply_z_layer(ham, psi, dt / 2.0)
    out = _apply_x_layer(ham, out, dt)
    out = _apply_z_layer(ham, out, dt / 2.0)
    return out


def trotter_propagate(
    ham: IsingHamiltonian,
    psi: torch.Tensor,
    t: float,
    trotter_dt: float = 0.01,
) -> torch.Tensor:
    """Trotter-2 近似 exp(-i H t)|ψ⟩(O(dt²) 对称分解)。"""
    if abs(t) < 1e-15:
        return psi.clone()
    if trotter_dt <= 0:
        raise ValueError(f"trotter_dt 必须 > 0,得到 {trotter_dt}")
    n_steps = max(1, int(round(t / trotter_dt)))
    dt = t / n_steps
    out = psi.clone()
    for _ in range(n_steps):
        out = _trotter2_step(ham, out, dt)
    return out


class Propagator(Protocol):
    """传播子协议:``propagate(psi, t) -> psi_t``。"""

    def propagate(self, psi: torch.Tensor, t: float) -> torch.Tensor: ...


@dataclass
class KrylovPropagator:
    """Krylov/Lanczos 传播子(默认,任意 n ≤ 16)。"""

    ham: IsingHamiltonian
    krylov_tol: float = 1e-12
    max_iter: int | None = None

    def propagate(self, psi: torch.Tensor, t: float) -> torch.Tensor:
        return krylov_propagate(
            self.ham, psi, t, tol=self.krylov_tol, max_iter=self.max_iter
        )


@dataclass
class EigenPropagator:
    """本征分解传播子(n ≤ 12):U exp(-iEt) U†。"""

    ham: IsingHamiltonian
    _evals: torch.Tensor = None  # type: ignore[assignment]
    _evecs: torch.Tensor = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.ham.n > 12:
            raise ValueError(
                f"EigenPropagator 仅支持 n<=12,当前 n={self.ham.n}"
            )
        H = self.ham.dense_H()
        evals, evecs = torch.linalg.eigh(H)
        object.__setattr__(self, "_evals", evals)
        object.__setattr__(self, "_evecs", evecs)

    def propagate(self, psi: torch.Tensor, t: float) -> torch.Tensor:
        if abs(t) < 1e-15:
            return psi.clone()
        c = self._evecs.conj().T @ psi
        phases = torch.exp(-1j * self._evals.to(dtype=c.dtype) * t)
        return self._evecs @ (phases * c)


@dataclass
class TrotterPropagator:
    """Trotter-2 传播子(近似,用于对照)。"""

    ham: IsingHamiltonian
    trotter_dt: float = 0.01

    def propagate(self, psi: torch.Tensor, t: float) -> torch.Tensor:
        return trotter_propagate(self.ham, psi, t, trotter_dt=self.trotter_dt)


def make_propagator(
    ham: IsingHamiltonian,
    method: Literal["krylov", "eig", "trotter"] = "krylov",
    krylov_tol: float = 1e-12,
    trotter_dt: float = 0.01,
    max_iter: int | None = None,
) -> Propagator:
    """按 method 构造传播子。"""
    if method == "krylov":
        return KrylovPropagator(ham, krylov_tol=krylov_tol, max_iter=max_iter)
    if method == "eig":
        return EigenPropagator(ham)
    if method == "trotter":
        return TrotterPropagator(ham, trotter_dt=trotter_dt)
    raise ValueError(f"未知 method {method!r}")


def propagate(
    ham: IsingHamiltonian,
    psi: torch.Tensor,
    t: float,
    method: Literal["krylov", "eig", "trotter"] = "krylov",
    krylov_tol: float = 1e-12,
    trotter_dt: float = 0.01,
) -> torch.Tensor:
    """便捷函数:构造传播子并演化时长 t。"""
    prop = make_propagator(
        ham, method=method, krylov_tol=krylov_tol, trotter_dt=trotter_dt
    )
    return prop.propagate(psi, t)


@dataclass
class EvolutionMonitor:
    """演化数值监控(AGENTS.md 第一节第 5 条)。

    超阈值时 ``warnings.warn``,默认不中断(``raise_on_violation=False``)。
    """

    norm_tol: float = 1e-8
    energy_rel_tol: float = 1e-6
    energy_abs_floor: float = 1e-12
    raise_on_violation: bool = False

    @classmethod
    def from_config(cls, cfg: MonitorConfig) -> EvolutionMonitor:
        return cls(
            norm_tol=cfg.norm_tol,
            energy_rel_tol=cfg.energy_rel_tol,
            energy_abs_floor=cfg.energy_abs_floor,
            raise_on_violation=cfg.raise_on_violation,
        )

    def check(
        self,
        psi: torch.Tensor,
        ham: IsingHamiltonian,
        e0: float,
        t: float | None = None,
    ) -> None:
        """检查 ‖ψ‖ 与能量漂移;超阈值报警。"""
        norm = torch.linalg.vector_norm(psi).item()
        if abs(norm - 1.0) > self.norm_tol:
            msg = f"‖ψ‖−1|={abs(norm-1.0):.2e} > {self.norm_tol:.2e}"
            if t is not None:
                msg = f"t={t}: {msg}"
            if self.raise_on_violation:
                raise RuntimeError(msg)
            warnings.warn(msg, stacklevel=2)

        e = ham.expect_energy(psi).item()
        denom = max(abs(e0), self.energy_abs_floor)
        rel = abs(e - e0) / denom
        if rel > self.energy_rel_tol:
            msg = f"能量相对漂移 {rel:.2e} > {self.energy_rel_tol:.2e} (E={e:.6f}, E0={e0:.6f})"
            if t is not None:
                msg = f"t={t}: {msg}"
            if self.raise_on_violation:
                raise RuntimeError(msg)
            warnings.warn(msg, stacklevel=2)


def evolve_trajectory(
    ham: IsingHamiltonian,
    psi0: torch.Tensor,
    times: list[float],
    propagator: Propagator,
    monitor: EvolutionMonitor | None = None,
) -> list[torch.Tensor]:
    """沿测量时刻序列演化(增量传播,含 t=0 初态)。

    ``times`` 须单调非降,通常 ``t_k = k·dt, k=0..n_steps``。
    """
    if not times:
        return []
    states = [psi0]
    e0 = ham.expect_energy(psi0).item()
    current = psi0
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        if dt < 0:
            raise ValueError(f"times 须单调非降,得 times[{k-1}]={times[k-1]}, times[{k}]={times[k]}")
        if dt > 0:
            current = propagator.propagate(current, dt)
        if monitor is not None:
            monitor.check(current, ham, e0, t=times[k])
        states.append(current)
    return states


def rabi_analytical(n_sites: int, h_x: float, t: float, device: str = "cpu") -> torch.Tensor:
    """单比特 Rabi 解析解(n=1)或 n 格点独立 Rabi 直积(J=0,h_z=0)。

    初态 |0…0⟩,H = -h_x Σ σ^x_i:
        |ψ(t)⟩ = ⊗_i [cos(h_x t)|0⟩ + i sin(h_x t)|1⟩]
    """
    if n_sites == 1:
        c = math.cos(h_x * t)
        s = math.sin(h_x * t)
        return torch.tensor([c, 1j * s], device=device, dtype=torch_dtype_complex())
    psi = rabi_analytical(1, h_x, t, device)
    for _ in range(n_sites - 1):
        psi = torch.kron(psi, rabi_analytical(1, h_x, t, device))
    return psi
