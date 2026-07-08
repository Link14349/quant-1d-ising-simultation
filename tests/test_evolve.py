"""evolve.py 单元测试与物理基准。

覆盖:
- Krylov vs 本征分解(n=8, t=5) fidelity > 1-1e-10;
- Trotter vs 精确(n=8, trotter_dt=0.01, t=1) fidelity > 1-1e-3;
- Trotter 误差 dt² 标度(trotter_dt 减半误差约 1/4);
- n=1 单比特 Rabi 解析解;
- Krylov 能量守恒 < 1e-10;
- EvolutionMonitor 报警逻辑;
- DoD: n=16 GPU 201 测量点能量漂移 < 1e-8(physics, 需 CUDA)。
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch

from ising_evo.evolve import (
    EigenPropagator,
    EvolutionMonitor,
    KrylovPropagator,
    TrotterPropagator,
    evolve_trajectory,
    fidelity,
    make_propagator,
    propagate,
    rabi_analytical,
)
from ising_evo.hamiltonian import make_hamiltonian
from ising_evo.states import pattern_state

from conftest import HAVE_CUDA


def test_fidelity_identical_state():
    psi = torch.tensor([1.0, 0.0], dtype=torch.complex128)
    assert fidelity(psi, psi) == pytest.approx(1.0)


@pytest.mark.physics
def test_krylov_vs_eig_n8_t5():
    """Krylov vs 本征分解 fidelity 差 < 1e-10。"""
    ham = make_hamiltonian(8, J=1.0, h_x=0.8, h_z=0.1, bc="obc", device="cpu")
    psi0 = pattern_state(8, "plus", device="cpu")
    krylov = KrylovPropagator(ham, krylov_tol=1e-12)
    eig = EigenPropagator(ham)
    psi_k = krylov.propagate(psi0, 5.0)
    psi_e = eig.propagate(psi0, 5.0)
    assert 1.0 - fidelity(psi_k, psi_e) < 1e-10


@pytest.mark.physics
def test_trotter_vs_exact_n8_t1():
    """Trotter-2 vs 精确(n=8, trotter_dt=0.01, t=1) fidelity > 1-1e-3。"""
    ham = make_hamiltonian(8, J=1.0, h_x=1.0, h_z=0.0, bc="obc", device="cpu")
    psi0 = pattern_state(8, "neel", device="cpu")
    exact = KrylovPropagator(ham, krylov_tol=1e-12)
    trotter = TrotterPropagator(ham, trotter_dt=0.01)
    psi_ex = exact.propagate(psi0, 1.0)
    psi_tr = trotter.propagate(psi0, 1.0)
    assert 1.0 - fidelity(psi_ex, psi_tr) < 1e-3


@pytest.mark.physics
def test_trotter_error_scales_dt_squared():
    """Trotter 误差随 trotter_dt² 标度(dt 减半误差约 1/4)。"""
    ham = make_hamiltonian(8, J=1.0, h_x=1.0, h_z=0.0, bc="obc", device="cpu")
    psi0 = pattern_state(8, "neel", device="cpu")
    exact = KrylovPropagator(ham, krylov_tol=1e-12)
    psi_ex = exact.propagate(psi0, 1.0)

    dt1 = 0.05
    dt2 = 0.025
    err1 = 1.0 - fidelity(psi_ex, TrotterPropagator(ham, trotter_dt=dt1).propagate(psi0, 1.0))
    err2 = 1.0 - fidelity(psi_ex, TrotterPropagator(ham, trotter_dt=dt2).propagate(psi0, 1.0))
    assert err1 > 1e-6, "dt1 误差过小,无法检验标度"
    assert err2 < err1
    ratio = err2 / err1
    # O(dt²): halving dt 应显著减小误差;比值通常 ≤ (1/2)²=0.25,允许更陡
    assert ratio < 0.6
    assert ratio > 0.01


@pytest.mark.physics
def test_single_qubit_rabi_analytical():
    """n=1 单比特 Rabi 解析解 vs Krylov。"""
    h_x = 1.2
    t = 0.7
    ham = make_hamiltonian(1, J=0.0, h_x=h_x, h_z=0.0, device="cpu")
    psi0 = pattern_state(1, "all_up", device="cpu")
    psi_num = KrylovPropagator(ham).propagate(psi0, t)
    psi_ana = rabi_analytical(1, h_x, t, device="cpu")
    assert 1.0 - fidelity(psi_num, psi_ana) < 1e-12


@pytest.mark.physics
def test_krylov_energy_conservation():
    """Krylov 能量守恒:相对漂移 < 1e-10(默认 krylov_tol)。"""
    ham = make_hamiltonian(6, J=1.0, h_x=1.0, h_z=0.0, device="cpu")
    psi0 = pattern_state(6, "plus", device="cpu")
    e0 = ham.expect_energy(psi0).item()
    prop = KrylovPropagator(ham, krylov_tol=1e-12)
    psi_t = prop.propagate(psi0, 3.0)
    e_t = ham.expect_energy(psi_t).item()
    assert abs(e_t - e0) / max(abs(e0), 1e-12) < 1e-10


def test_evolution_monitor_warns_on_norm_drift():
    ham = make_hamiltonian(2, device="cpu")
    psi = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.complex128) * 1.01
    mon = EvolutionMonitor(norm_tol=1e-8, raise_on_violation=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mon.check(psi, ham, e0=0.0)
        assert any("‖ψ‖" in str(x.message) for x in w)


def test_evolve_trajectory_includes_t0():
    ham = make_hamiltonian(4, device="cpu")
    psi0 = pattern_state(4, "all_up", device="cpu")
    times = [0.0, 0.1, 0.2, 0.3]
    prop = KrylovPropagator(ham)
    states = evolve_trajectory(ham, psi0, times, prop)
    assert len(states) == 4
    assert torch.allclose(states[0], psi0)


def test_propagate_zero_time_identity():
    ham = make_hamiltonian(4, device="cpu")
    psi0 = pattern_state(4, "plus", device="cpu")
    psi = propagate(ham, psi0, 0.0, method="krylov")
    assert torch.allclose(psi, psi0)


def test_eigen_propagator_rejects_large_n():
    ham = make_hamiltonian(13, device="cpu")
    with pytest.raises(ValueError):
        EigenPropagator(ham)


@pytest.mark.physics
@pytest.mark.skipif(not HAVE_CUDA, reason="CUDA 不可用")
def test_dod_n16_gpu_trajectory_energy_drift():
    """DoD: n=16 GPU,t_max=20,200 步(201 点),能量漂移 < 1e-8。"""
    import time

    ham = make_hamiltonian(16, J=1.0, h_x=1.0, h_z=0.0, bc="obc", device="cuda")
    psi0 = pattern_state(16, "all_up", device="cuda")
    e0 = ham.expect_energy(psi0).item()
    t_max = 20.0
    n_steps = 200
    times = [k * t_max / n_steps for k in range(n_steps + 1)]
    prop = KrylovPropagator(ham, krylov_tol=1e-12)
    mon = EvolutionMonitor(raise_on_violation=True)

    t0 = time.perf_counter()
    states = evolve_trajectory(ham, psi0, times, prop, monitor=mon)
    elapsed = time.perf_counter() - t0

    assert len(states) == n_steps + 1
    e_final = ham.expect_energy(states[-1]).item()
    drift = abs(e_final - e0) / max(abs(e0), 1e-12)
    assert drift < 1e-8, f"能量漂移 {drift:.2e} >= 1e-8,耗时 {elapsed:.1f}s"
    # 记录耗时供 benchmark(测试通过即 DoD 达成)
    print(f"\n[DoD] n=16 GPU 演化 {n_steps+1} 点耗时 {elapsed:.2f}s,能量漂移 {drift:.2e}")
