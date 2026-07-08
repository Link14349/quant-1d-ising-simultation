"""hamiltonian.py 单元测试与物理基准。

覆盖:
- apply_H vs dense_H 一致(n=4..10 随机态);
- dense_H 在 n>12 时拒绝;
- expect_energy 与 vdot 一致;
- OBC/PBC 与 QuTiP 矩阵逐元素一致(physics);
- n=10 基态能量 vs QuTiP 差 < 1e-10(physics, DoD)。
"""

from __future__ import annotations

import pytest
import torch

from ising_evo.backend import device_context
from ising_evo.hamiltonian import make_hamiltonian
from ising_evo.states import ground_state_energy

from conftest import HAVE_CUDA
from qutip_helpers import qutip_hamiltonian


def _random_state(dim: int, device: str, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    psi = torch.randn(dim, device=device, dtype=torch.complex128, generator=gen)
    return psi / torch.linalg.vector_norm(psi)


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8, 9, 10])
def test_apply_H_matches_dense_H_random_states(n: int):
    ham = make_hamiltonian(n, J=1.0, h_x=0.7, h_z=0.2, bc="obc", device="cpu")
    psi = _random_state(ham.dim, "cpu", seed=100 + n)
    Hpsi = ham.apply_H(psi)
    Hpsi_dense = ham.dense_H() @ psi
    assert torch.allclose(Hpsi, Hpsi_dense, atol=1e-12, rtol=0)


def test_dense_H_rejects_large_n():
    ham = make_hamiltonian(13, device="cpu")
    with pytest.raises(ValueError):
        ham.dense_H()


def test_expect_energy():
    ham = make_hamiltonian(4, device="cpu")
    psi = _random_state(ham.dim, "cpu", seed=42)
    e = ham.expect_energy(psi)
    e_ref = torch.real(torch.vdot(psi, ham.apply_H(psi)))
    assert torch.allclose(e, e_ref, atol=1e-14)


@pytest.mark.parametrize("bc", ["obc", "pbc"])
@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.physics
def test_dense_H_matches_qutip_elementwise(n: int, bc: str):
    J, hx, hz = 1.0, 0.8, 0.15
    ham = make_hamiltonian(n, J=J, h_x=hx, h_z=hz, bc=bc, device="cpu")
    H = ham.dense_H().cpu().numpy()
    H_qt = qutip_hamiltonian(n, J=J, h_x=hx, h_z=hz, bc=bc).full()
    assert abs(H - H_qt).max() < 1e-12


@pytest.mark.physics
def test_ground_state_energy_n10_vs_qutip():
    """DoD: n=10 基态 energy 与 QuTiP 相差 < 1e-10。"""
    n = 10
    J, hx, hz = 1.0, 1.0, 0.0
    ham = make_hamiltonian(n, J=J, h_x=hx, h_z=hz, bc="obc", device="cpu")
    E = ground_state_energy(ham, seed=0)
    H_qt = qutip_hamiltonian(n, J=J, h_x=hx, h_z=hz, bc="obc")
    E_qt = float(min(H_qt.eigenenergies()))
    assert abs(E - E_qt) < 1e-10


@pytest.mark.physics
@pytest.mark.skipif(not HAVE_CUDA, reason="CUDA 不可用")
def test_apply_H_gpu_matches_cpu():
    """physics 层在 cuda 上再跑一遍(AGENTS.md 测试 device 约定)。"""
    n = 6
    ham_cpu = make_hamiltonian(n, device="cpu")
    ham_dev = make_hamiltonian(n, device="cuda")
    psi_cpu = _random_state(ham_cpu.dim, "cpu", seed=99)
    with device_context("cuda"):
        psi_dev = psi_cpu.to("cuda")
        out_dev = ham_dev.apply_H(psi_dev).cpu()
    out_cpu = ham_cpu.apply_H(psi_cpu)
    assert torch.allclose(out_cpu, out_dev, atol=1e-12, rtol=0)
