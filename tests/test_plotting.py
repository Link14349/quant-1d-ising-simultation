"""plotting.py 单元测试。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from ising_evo.plotting import (
    plot_all_from_run,
    plot_energy_drift,
    plot_entropy_timeseries,
    plot_observables,
)


def test_plot_entropy_timeseries(tmp_path: Path):
    times = [0.0, 0.5, 1.0]
    series = {"S_vN": [0.0, 0.5, 0.8]}
    p = plot_entropy_timeseries(times, series, tmp_path / "s.png")
    assert p.exists() and p.stat().st_size > 0


def test_plot_energy_drift(tmp_path: Path):
    p = plot_energy_drift([0, 1], [-1.0, -1.0001], -1.0, tmp_path / "e.png")
    assert p.exists()


def test_plot_observables(tmp_path: Path):
    times = [0.0, 1.0]
    # time-major: 每行一个时刻的全部格点
    sz = [[1.0, -1.0], [0.9, -0.9]]
    sx = [[0.0, 0.0], [0.1, 0.2]]
    p = plot_observables(times, sz, sx, tmp_path / "o.png")
    assert p.exists()


def test_plot_all_from_run(tmp_path: Path):
    data = {
        "times": [0.0, 1.0, 2.0],
        "entropies": {"half": [0.0, 0.3, 0.5]},
        "energies": [-1.0, -1.0, -1.0],
        "e0": -1.0,
        "sz": [[1.0, -1.0], [0.5, -0.5], [0.0, 0.0]],
        "sx": [[0.0, 0.0], [0.1, -0.1], [0.2, -0.2]],
        "title": "test",
    }
    paths = plot_all_from_run(data, tmp_path)
    assert len(paths) >= 2
    for p in paths:
        assert p.exists()
