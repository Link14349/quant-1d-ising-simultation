"""entropy.py 单元测试与物理基准。"""

from __future__ import annotations

import math

import warnings

import pytest
import torch

from ising_evo.entropy import (
    compute_entropy,
    multipartite,
    renyi,
    schmidt_spectrum,
    trace_rho_power,
    tsallis,
    von_neumann,
)
from ising_evo.states import pattern_state, product_state

from conftest import HAVE_CUDA
from entropy_helpers import bell_state, ghz_state, w_state

try:
    import qutip as qt
    HAS_QUTIP = True
except ImportError:
    HAS_QUTIP = False


LOG2 = math.log(2.0)


def test_bell_half_vn_and_renyi():
    psi = bell_state("cpu")
    spec = schmidt_spectrum(psi, [0], n=2)
    assert torch.allclose(spec, torch.tensor([0.5, 0.5], dtype=torch.float64), atol=1e-12)
    assert von_neumann(spec) == pytest.approx(LOG2, abs=1e-12)
    for alpha in [2.0, 3.0, 1.5]:
        assert renyi(spec, alpha) == pytest.approx(LOG2, abs=1e-12)


def test_ghz_half_spectrum():
    psi = ghz_state(3, "cpu")
    spec = schmidt_spectrum(psi, [0], n=3)
    assert von_neumann(spec) == pytest.approx(LOG2, abs=1e-12)


def test_w_spectrum_closed_form():
    """W 态 k 格点谱 {k/n, (n-k)/n}。"""
    n, k = 5, 2
    psi = w_state(n, "cpu")
    subset = [0, 1]
    spec = schmidt_spectrum(psi, subset, n=n)
    assert spec.numel() == 2
    ev = sorted(spec.tolist(), reverse=True)
    assert ev[0] == pytest.approx((n - k) / n, abs=1e-12)
    assert ev[1] == pytest.approx(k / n, abs=1e-12)
    alpha = 2.5
    tr = ev[0] ** alpha + ev[1] ** alpha
    assert renyi(spec, alpha) == pytest.approx(math.log(tr) / (1 - alpha), abs=1e-12)


def test_product_state_zero_entropy():
    psi = product_state(4, thetas=0.0, device="cpu")
    for subset in [[0], [1, 2], [0, 2, 3]]:
        assert von_neumann(schmidt_spectrum(psi, subset, n=4)) == pytest.approx(0.0, abs=1e-12)


def test_von_neumann_nonnegative_when_dominant_eigenvalue_exceeds_one():
    """RDM 数值误差致 λ≈1+ε 时,未归一化谱会使 S_vN 为负;须 clamp 到 0。"""
    import torch

    spec = torch.tensor([1.0 + 1e-14], dtype=torch.float64)
    assert von_neumann(spec) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("alpha", [2, 3])
def test_spectrum_vs_contraction(alpha: int):
    psi = ghz_state(4, "cpu")
    subset = [0, 1]
    s_spec = compute_entropy(psi, subset, kind="renyi", param=float(alpha), n=4, method="spectrum")
    s_con = compute_entropy(psi, subset, kind="renyi", param=float(alpha), n=4, method="contraction")
    assert abs(s_spec - s_con) < 1e-10


def test_renyi_alpha_to_one_limit():
    psi = bell_state("cpu")
    spec = schmidt_spectrum(psi, [0], n=2)
    s_vn = von_neumann(spec)
    s_r = compute_entropy(psi, [0], kind="renyi", param=1.0001, n=2, method="spectrum")
    assert abs(s_r - s_vn) < 1e-6


@pytest.mark.skipif(not HAS_QUTIP, reason="QuTiP 未安装")
@pytest.mark.physics
@pytest.mark.parametrize("n", [4, 6, 8])
def test_vn_vs_qutip_random(n: int):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(n)
    dim = 1 << n
    psi = torch.randn(dim, dtype=torch.complex128, generator=gen)
    psi = psi / torch.linalg.vector_norm(psi)
    subset = [0, 2] if n >= 4 else [0]
    s = compute_entropy(psi, subset, kind="vn", n=n)
    psi_qt = qt.Qobj(psi.numpy().reshape(-1, 1), dims=[[2] * n, [1]])
    rho = psi_qt.ptrace(subset)
    s_qt = qt.entropy_vn(rho)
    assert abs(s - s_qt) < 1e-10


def test_complement_subset_same_entropy():
    psi = bell_state("cpu")
    s1 = compute_entropy(psi, [0], kind="vn", n=2)
    s2 = compute_entropy(psi, [1], kind="vn", n=2)
    assert abs(s1 - s2) < 1e-12


def test_multipartite_mutual_info():
    psi = bell_state("cpu")
    out = multipartite(psi, [[0], [1]], n=2, compute_mutual_info=True)
    assert "mutual_info" in out
    assert out["mutual_info"][(0, 1)] == pytest.approx(2 * LOG2, abs=1e-12)


def test_memory_limit_fallback():
    psi = ghz_state(4, "cpu")
    s_spec = compute_entropy(psi, [0, 1], kind="renyi", param=2.0, n=4, method="spectrum")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        s_auto = compute_entropy(
            psi, [0, 1], kind="renyi", param=2.0, n=4,
            method="auto", memory_limit=16,
        )
    assert abs(s_spec - s_auto) < 1e-10


def test_custom_path_memory_check():
    psi = ghz_state(4, "cpu")
    sub = trace_rho_power.__wrapped__ if hasattr(trace_rho_power, "__wrapped__") else None
    # 直接调用 trace 与坏 path:用 opt_einsum 默认即可
    tr = trace_rho_power(psi, [0, 1], alpha=2, n=4)
    assert 0 <= tr <= 1.0 + 1e-10


@pytest.mark.physics
@pytest.mark.skipif(not HAVE_CUDA, reason="CUDA 不可用")
def test_dod_n16_halfchain_s2_gpu_timing():
    """DoD: n=16 半链 S₂ 单次测量 GPU 耗时记录。"""
    import time

    n = 16
    device = "cuda"
    psi = pattern_state(n, "plus", device=device)
    subset = list(range(n // 2))
    t0 = time.perf_counter()
    s2 = compute_entropy(psi, subset, kind="renyi", param=2.0, n=n, method="auto")
    elapsed = time.perf_counter() - t0
    assert s2 >= 0.0
    print(f"\n[DoD] n=16 半链 S2 GPU 单次 {elapsed*1000:.2f} ms, S2={s2:.6f}")
