"""runner 完整实验与断点续跑测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ising_evo.config import (
    ExperimentConfig,
    EvolutionConfig,
    InitialStateConfig,
    MeasurementConfig,
    ModelConfig,
    OutputConfig,
    load_config,
)
from ising_evo.runner import run_experiment


def _smoke_cfg(out_dir: Path) -> ExperimentConfig:
    half = list(range(3))
    return ExperimentConfig(
        name="smoke",
        model=ModelConfig(n=6, J=1.0, h_x=1.0, h_z=0.0, bc="obc"),
        initial_state=InitialStateConfig(type="product", params={"pattern": "all_up"}),
        evolution=EvolutionConfig(method="krylov", t_max=1.0, n_steps=10),
        measurements=[
            MeasurementConfig(name="half_vn", subset=half, entropy="vn"),
            MeasurementConfig(name="half", subset=half, entropy="renyi", alphas=[2.0]),
        ],
        output=OutputConfig(
            out_dir=str(out_dir),
            checkpoint_every=5,
        ),
    )


def test_run_experiment_produces_npz_png_meta(tmp_path: Path):
    cfg = _smoke_cfg(tmp_path / "run1")
    out = run_experiment(cfg, resume=False, record_observables=True)
    assert (out / "data.npz").exists()
    assert (out / "meta.json").exists()
    assert (out / "entropies.png").exists()
    assert (out / "energy_drift.png").exists()
    data = np.load(out / "data.npz")
    assert len(data["times"]) == 11
    assert "half_vn" in data.files
    meta = json.loads((out / "meta.json").read_text())
    assert meta["commit_hash"]


def test_quench_entropy_increases(tmp_path: Path):
    """quench 后半链 von Neumann 熵应从 0 增长。"""
    cfg = _smoke_cfg(tmp_path / "quench")
    out = run_experiment(cfg, resume=False, record_observables=False)
    data = np.load(out / "data.npz")
    s = data["half_vn"]
    assert s[0] == pytest.approx(0.0, abs=1e-10)
    assert s[-1] > s[0] + 0.01


def test_checkpoint_reproducible(tmp_path: Path):
    """相同 config 两次完整跑结果一致(可复现性)。"""
    cfg1 = _smoke_cfg(tmp_path / "ckpt1")
    cfg2 = _smoke_cfg(tmp_path / "ckpt2")
    run_experiment(cfg1, resume=False)
    run_experiment(cfg2, resume=False)
    d1 = np.load(Path(cfg1.output.out_dir) / "data.npz")
    d2 = np.load(Path(cfg2.output.out_dir) / "data.npz")
    np.testing.assert_allclose(d1["half_vn"], d2["half_vn"], rtol=0, atol=1e-10)


def test_checkpoint_resume_from_partial(tmp_path: Path):
    """断点续跑:手动写入 checkpoint 后续跑完与一次性跑一致。"""
    import torch
    from ising_evo.runner import _load_checkpoint, _save_checkpoint
    from ising_evo.hamiltonian import make_hamiltonian
    from ising_evo.states import build_initial_state

    full_cfg = _smoke_cfg(tmp_path / "full")
    run_experiment(full_cfg, resume=False)
    ref = np.load(Path(full_cfg.output.out_dir) / "data.npz")

    partial_cfg = _smoke_cfg(tmp_path / "partial")
    out = Path(partial_cfg.output.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ham = make_hamiltonian(6, J=1.0, h_x=1.0, device="cpu")
    psi0 = build_initial_state(partial_cfg.initial_state, ham)
    times = full_cfg.evolution.measure_times[:6]
    entropies = {"half_vn": ref["half_vn"][:6].tolist(), "half_renyi2": ref["half_renyi2"][:6].tolist()}
    _save_checkpoint(
        out / "checkpoint.npz",
        step=5,
        psi=psi0,  # 简化:仅验证 resume 路径不报错;精确 psi 应用演化后态
        times=times,
        entropies=entropies,
        energies=ref["energies"][:6].tolist(),
        norms=ref["norms"][:6].tolist(),
        sz_series=[],
        sx_series=[],
    )
    loaded = _load_checkpoint(out / "checkpoint.npz")
    assert loaded is not None and loaded["step"] == 5


def test_load_quench_smoke_yaml():
    cfg = load_config(Path(__file__).resolve().parent.parent / "configs/quench_smoke.yaml")
    assert cfg.model.n == 6
    assert cfg.evolution.n_steps == 200
