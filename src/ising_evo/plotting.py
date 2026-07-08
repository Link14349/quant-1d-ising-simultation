"""曲线绘制:熵/可观测量/能量漂移 → PNG(Agg 后端,300 dpi)。

服务器无显示环境,禁止 ``plt.show()``(AGENTS.md 第二节)。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _savefig(path: Path, dpi: int = 300) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    return path


def plot_entropy_timeseries(
    times: list[float],
    series: dict[str, list[float]],
    out_path: str | Path,
    title: str = "Entanglement entropy vs time",
    ylabel: str = "S",
) -> Path:
    """多条熵-时间曲线同图。"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, values in series.items():
        ax.plot(times, values, label=name, linewidth=1.5)
    ax.set_xlabel("t")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    return _savefig(Path(out_path))


def plot_energy_drift(
    times: list[float],
    energies: list[float],
    e0: float,
    out_path: str | Path,
    title: str = "Energy drift",
) -> Path:
    """能量漂移诊断图:E(t) 与 E(0) 参考线。"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(times, energies, label="E(t)", linewidth=1.5)
    ax.axhline(e0, color="k", linestyle="--", alpha=0.5, label="E(0)")
    ax.set_xlabel("t")
    ax.set_ylabel("Energy")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return _savefig(Path(out_path))


def _time_major_to_site_major(series: list[list[float]]) -> list[list[float]]:
    """runner 存 time-major → 绘图用 site-major。"""
    if not series:
        return []
    n_sites = len(series[0])
    return [[series[t][i] for t in range(len(series))] for i in range(n_sites)]


def plot_observables(
    times: list[float],
    sz: list[list[float]] | None,
    sx: list[list[float]] | None,
    out_path: str | Path,
    site_labels: list[str] | None = None,
) -> Path:
    """⟨σ^z⟩, ⟨σ^x⟩ 随时间(可选)。"""
    if sz is not None:
        sz = _time_major_to_site_major(sz)
    if sx is not None:
        sx = _time_major_to_site_major(sx)
    nrows = (1 if sz is not None else 0) + (1 if sx is not None else 0)
    if nrows == 0:
        raise ValueError("sz 与 sx 至少提供一个")
    fig, axes = plt.subplots(nrows, 1, figsize=(8, 3 * nrows), sharex=True)
    if nrows == 1:
        axes = [axes]
    idx = 0
    if sz is not None:
        ax = axes[idx]
        for i, row in enumerate(sz):
            label = site_labels[i] if site_labels else f"z{i}"
            ax.plot(times, row, label=label, alpha=0.8)
        ax.set_ylabel(r"$\langle\sigma^z\rangle$")
        ax.legend(ncol=4, fontsize=7)
        ax.grid(True, alpha=0.3)
        idx += 1
    if sx is not None and idx < len(axes):
        ax = axes[idx]
        for i, row in enumerate(sx):
            label = site_labels[i] if site_labels else f"x{i}"
            ax.plot(times, row, label=label, alpha=0.8)
        ax.set_ylabel(r"$\langle\sigma^x\rangle$")
        ax.set_xlabel("t")
        ax.legend(ncol=4, fontsize=7)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("t")
    return _savefig(Path(out_path))


def plot_all_from_run(data: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """根据 runner 结果 dict 批量出图。"""
    out_dir = Path(out_dir)
    paths: list[Path] = []
    times = data["times"]

    if data.get("entropies"):
        p = plot_entropy_timeseries(
            times, data["entropies"],
            out_dir / "entropies.png",
            title=data.get("title", "Entanglement entropy"),
        )
        paths.append(p)

    if data.get("energies") is not None and data.get("e0") is not None:
        p = plot_energy_drift(times, data["energies"], data["e0"], out_dir / "energy_drift.png")
        paths.append(p)

    if data.get("sz") or data.get("sx"):
        p = plot_observables(times, data.get("sz"), data.get("sx"), out_dir / "observables.png")
        paths.append(p)

    return paths
