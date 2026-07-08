"""初始态构造:直积态、Néel、|+⟩^n、基态、自定义振幅。

单格点态参数化(球坐标):
    |ψ(θ, φ)⟩ = cos(θ/2)|0⟩ + e^{iφ} sin(θ/2)|1⟩

直积态按 site 0 = 最高位顺序做 Kronecker 积(与 hamiltonian 比特序一致)。

基态:
- n ≤ 12: ``dense_H`` + ``torch.linalg.eigh``;
- n > 12: matrix-free Lanczos 求最低本征态(仅依赖 ``apply_H``)。
"""

from __future__ import annotations

import math
from typing import Literal

import torch

from .backend import get_device, torch_dtype_complex, torch_dtype_float
from .config import InitialStateConfig
from .hamiltonian import IsingHamiltonian


def _site_ket(theta: float, phi: float, device: torch.device) -> torch.Tensor:
    """单格点 spin-1/2 态 cos(θ/2)|0⟩ + e^{iφ} sin(θ/2)|1⟩。"""
    dtype = torch_dtype_complex()
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return torch.tensor(
        [c, complex(math.cos(phi), math.sin(phi)) * s],
        device=device,
        dtype=dtype,
    )


def product_state(
    n: int,
    thetas: float | list[float] | torch.Tensor,
    phis: float | list[float] | torch.Tensor | None = None,
    device: str | None = None,
) -> torch.Tensor:
    """构造 n 格点直积态 ⊗_{i=0}^{n-1} |ψ_i(θ_i, φ_i)⟩。

    ``thetas``/``phis`` 可为标量(所有格点相同)或长度 n 列表。
    """
    dev = torch.device(device or get_device())
    if isinstance(thetas, (int, float)):
        theta_list = [float(thetas)] * n
    elif isinstance(thetas, torch.Tensor):
        theta_list = thetas.reshape(-1).tolist()
    else:
        theta_list = list(thetas)
    if len(theta_list) != n:
        raise ValueError(f"thetas 长度必须为 n={n},得到 {len(theta_list)}")

    if phis is None:
        phi_list = [0.0] * n
    elif isinstance(phis, (int, float)):
        phi_list = [float(phis)] * n
    elif isinstance(phis, torch.Tensor):
        phi_list = phis.reshape(-1).tolist()
    else:
        phi_list = list(phis)
    if len(phi_list) != n:
        raise ValueError(f"phis 长度必须为 n={n},得到 {len(phi_list)}")

    psi = _site_ket(theta_list[0], phi_list[0], dev)
    for i in range(1, n):
        psi = torch.kron(psi, _site_ket(theta_list[i], phi_list[i], dev))
    return psi


def pattern_state(
    n: int,
    pattern: Literal["all_up", "all_down", "neel", "plus"],
    device: str | None = None,
) -> torch.Tensor:
    """常用直积态模式。

    - ``all_up``: |↑…↑⟩ = |0…0⟩
    - ``all_down``: |↓…↓⟩ = |1…1⟩
    - ``neel``: site i 为 ↑ 若 i 偶、↓ 若 i 奇
    - ``plus``: |+⟩^{⊗n}
    """
    if pattern == "all_up":
        return product_state(n, thetas=0.0, phis=0.0, device=device)
    if pattern == "all_down":
        return product_state(n, thetas=math.pi, phis=0.0, device=device)
    if pattern == "neel":
        thetas = [0.0 if i % 2 == 0 else math.pi for i in range(n)]
        return product_state(n, thetas=thetas, phis=0.0, device=device)
    if pattern == "plus":
        return product_state(n, thetas=math.pi / 2, phis=0.0, device=device)
    raise ValueError(f"未知 pattern {pattern!r}")


def custom_state(amplitudes: torch.Tensor | list[complex], device: str | None = None) -> torch.Tensor:
    """用户给定 2^n 复振幅;自动归一化。"""
    dev = torch.device(device or get_device())
    psi = torch.as_tensor(amplitudes, device=dev, dtype=torch_dtype_complex()).reshape(-1)
    norm = torch.linalg.vector_norm(psi)
    if norm == 0:
        raise ValueError("amplitudes 不能为零向量")
    return psi / norm


def _lanczos_ground(
    ham: IsingHamiltonian,
    max_iter: int | None = None,
    tol: float = 1e-12,
    seed: int = 0,
) -> torch.Tensor:
    """Lanczos 求 H 最低本征态(仅 ``apply_H``,n>12 用)。"""
    dim = ham.dim
    if max_iter is None:
        max_iter = min(dim, 500)

    gen = torch.Generator(device=ham._device)
    gen.manual_seed(seed)
    v = torch.randn(dim, device=ham._device, dtype=torch_dtype_complex(), generator=gen)
    v = v / torch.linalg.vector_norm(v)

    alphas: list[float] = []
    betas: list[float] = [0.0]
    basis: list[torch.Tensor] = []

    for j in range(max_iter):
        basis.append(v)
        w = ham.apply_H(v)
        if j > 0:
            w = w - betas[j] * basis[j - 1]
        alpha = torch.real(torch.vdot(v, w)).item()
        alphas.append(alpha)
        w = w - alpha * v
        beta = torch.linalg.vector_norm(w).item()
        betas.append(beta)
        if beta < tol:
            break
        v = w / beta

    m = len(alphas)
    T = torch.zeros(m, m, device=ham._device, dtype=torch_dtype_float())
    for i, a in enumerate(alphas):
        T[i, i] = a
    for i in range(m - 1):
        T[i, i + 1] = betas[i + 1]
        T[i + 1, i] = betas[i + 1]

    _, evecs = torch.linalg.eigh(T)
    y = evecs[:, 0]
    psi = torch.zeros(dim, device=ham._device, dtype=torch_dtype_complex())
    for k in range(m):
        psi = psi + y[k] * basis[k]
    return psi / torch.linalg.vector_norm(psi)


def ground_state(
    ham: IsingHamiltonian,
    seed: int = 0,
    lanczos_tol: float = 1e-12,
) -> torch.Tensor:
    """求 ``ham`` 的基态(归一化态矢量)。

    n ≤ 12 用稠密 ``eigh``;n > 12 用 Lanczos。
    """
    if ham.n <= 12:
        H = ham.dense_H()
        _, evecs = torch.linalg.eigh(H)
        psi = evecs[:, 0]
        return psi / torch.linalg.vector_norm(psi)
    return _lanczos_ground(ham, tol=lanczos_tol, seed=seed)


def ground_state_energy(
    ham: IsingHamiltonian,
    seed: int = 0,
    lanczos_tol: float = 1e-12,
) -> float:
    """基态能量 ⟨ψ_0|H|ψ_0⟩。"""
    psi = ground_state(ham, seed=seed, lanczos_tol=lanczos_tol)
    return ham.expect_energy(psi).item()


def build_initial_state(
    cfg: InitialStateConfig,
    ham: IsingHamiltonian,
    seed: int = 0,
) -> torch.Tensor:
    """按 ``InitialStateConfig`` 构造初态。"""
    n = ham.n
    device = str(ham._device)
    params = cfg.params or {}

    if cfg.type == "product":
        if "pattern" in params:
            return pattern_state(n, params["pattern"], device=device)
        theta = params.get("theta", 0.0)
        phi = params.get("phi", 0.0)
        return product_state(n, thetas=theta, phis=phi, device=device)

    if cfg.type == "ground":
        return ground_state(ham, seed=seed)

    if cfg.type == "eigenstate":
        if ham.n > 12:
            raise ValueError("eigenstate 初态仅支持 n<=12(需稠密 eigh)")
        index = int(params.get("index", 0))
        H = ham.dense_H()
        _, evecs = torch.linalg.eigh(H)
        if index < 0 or index >= ham.dim:
            raise ValueError(f"eigenstate index 越界: {index}")
        psi = evecs[:, index]
        return psi / torch.linalg.vector_norm(psi)

    if cfg.type == "custom":
        amps = params.get("amplitudes")
        if amps is None:
            raise ValueError("custom 初态需提供 params.amplitudes")
        return custom_state(amps, device=device)

    raise ValueError(f"未知初态类型 {cfg.type!r}")

