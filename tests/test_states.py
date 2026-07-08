"""states.py 单元测试与物理基准。

覆盖:
- pattern_state: all_up/all_down/neel/plus 归一化与已知振幅;
- product_state 标量/列表 theta/phi;
- custom_state 归一化;
- ground_state 能量与 QuTiP 一致(n=8, physics);
- n>12 Lanczos 基态能量合理(n=13 smoke)。
"""

from __future__ import annotations

import math

import pytest
import torch

from ising_evo.hamiltonian import make_hamiltonian
from ising_evo.states import (
    custom_state,
    ground_state,
    ground_state_energy,
    pattern_state,
    product_state,
)

from qutip_helpers import qutip_hamiltonian


def test_all_up_is_basis_zero():
    psi = pattern_state(4, "all_up", device="cpu")
    assert psi.shape == (16,)
    assert abs(psi[0] - 1.0) < 1e-15
    assert torch.linalg.vector_norm(psi).item() == pytest.approx(1.0)


def test_all_down_is_last_basis():
    psi = pattern_state(4, "all_down", device="cpu")
    assert abs(psi[-1] - 1.0) < 1e-15


def test_neel_two_sites():
    psi = pattern_state(2, "neel", device="cpu")
    # site0 up (0), site1 down (1) -> |01> index 1
    assert abs(psi[1] - 1.0) < 1e-15


def test_plus_state_equal_superposition():
    psi = pattern_state(1, "plus", device="cpu")
    assert abs(psi[0] - 1 / math.sqrt(2)) < 1e-12
    assert abs(psi[1] - 1 / math.sqrt(2)) < 1e-12


def test_product_state_scalar_theta():
    psi = product_state(3, thetas=0.0, device="cpu")
    assert abs(psi[0] - 1.0) < 1e-15


def test_custom_state_normalizes():
    amps = [1.0, 2.0, 0.0, 0.0]
    psi = custom_state(amps, device="cpu")
    assert torch.linalg.vector_norm(psi).item() == pytest.approx(1.0)


def test_custom_state_zero_rejected():
    with pytest.raises(ValueError):
        custom_state([0.0, 0.0], device="cpu")


@pytest.mark.physics
def test_ground_state_energy_n8_vs_qutip():
    n = 8
    ham = make_hamiltonian(n, J=1.0, h_x=1.0, h_z=0.0, bc="obc", device="cpu")
    E = ground_state_energy(ham)
    H_qt = qutip_hamiltonian(n, J=1.0, h_x=1.0, h_z=0.0, bc="obc")
    E_qt = float(min(H_qt.eigenenergies()))
    assert abs(E - E_qt) < 1e-10


@pytest.mark.physics
def test_ground_state_normalized():
    ham = make_hamiltonian(6, device="cpu")
    psi = ground_state(ham)
    assert torch.linalg.vector_norm(psi).item() == pytest.approx(1.0)


@pytest.mark.physics
def test_lanczos_ground_state_n13():
    """n>12 走 Lanczos 路径,能量应接近 QuTiP。"""
    n = 13
    ham = make_hamiltonian(n, J=1.0, h_x=1.0, h_z=0.0, bc="obc", device="cpu")
    E = ground_state_energy(ham, seed=0)
    H_qt = qutip_hamiltonian(n, J=1.0, h_x=1.0, h_z=0.0, bc="obc")
    E_qt = float(min(H_qt.eigenenergies()))
    assert abs(E - E_qt) < 1e-8
