"""observables.py 单元测试。"""

from __future__ import annotations

import pytest
import torch

from ising_evo.hamiltonian import make_hamiltonian
from ising_evo.observables import expect_sx, expect_sz, expect_sx_all, expect_sz_all
from ising_evo.states import pattern_state


def test_all_up_sz():
    ham = make_hamiltonian(4, device="cpu")
    psi = pattern_state(4, "all_up", device="cpu")
    sz = expect_sz_all(ham, psi)
    assert torch.allclose(sz, torch.ones(4, dtype=torch.float64))


def test_all_up_sx_zero():
    ham = make_hamiltonian(4, h_x=1.0, device="cpu")
    psi = pattern_state(4, "all_up", device="cpu")
    sx = expect_sx_all(ham, psi)
    assert torch.allclose(sx, torch.zeros(4, dtype=torch.float64), atol=1e-12)


def test_plus_sx():
    ham = make_hamiltonian(1, h_x=1.0, device="cpu")
    psi = pattern_state(1, "plus", device="cpu")
    assert expect_sx(ham, psi, 0) == pytest.approx(1.0, abs=1e-12)
