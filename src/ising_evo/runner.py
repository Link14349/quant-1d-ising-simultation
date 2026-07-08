"""实验主循环(演化 + 测量 + 存盘 + 断点续跑 + 绘图)。

结果输出(AGENTS.md 第四节):
- ``results/<实验名>/data.npz``: 时间序列数据;
- ``meta.json``: commit hash + 完整 config;
- ``*.png``: 熵/能量/可观测量曲线(Agg,300 dpi)。
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ExperimentConfig, MeasurementConfig, config_to_dict
from .entropy import compute_entropy, multipartite
from .evolve import EvolutionMonitor, make_propagator
from .hamiltonian import make_hamiltonian
from .observables import expect_sx_all, expect_sz_all
from .plotting import plot_all_from_run
from .states import build_initial_state


def get_commit_hash() -> str:
    """返回当前 HEAD 的 commit hash;若不在 git 仓库则返回 'unknown'。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=Path(__file__).resolve().parent,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (FileNotFoundError, OSError):
        pass
    return "unknown"


def build_metadata(cfg: ExperimentConfig, extra: dict[str, Any] | None = None) -> dict:
    """构造结果元数据:config 序列化 + commit hash + 版本。"""
    from . import __version__

    meta = {
        "name": cfg.name,
        "ising_evo_version": __version__,
        "commit_hash": get_commit_hash(),
        "config": config_to_dict(cfg),
    }
    if extra:
        meta.update(extra)
    return meta


def ensure_output_dir(out_dir: str) -> Path:
    """创建输出目录(含父目录),返回 Path。``results/`` 不入库。"""
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_metadata(out_dir: Path, meta: dict) -> Path:
    """将元数据写入 ``<out_dir>/meta.json``。"""
    f = out_dir / "meta.json"
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False, default=str)
    return f


def dry_run(cfg: ExperimentConfig) -> Path:
    """空跑:仅生成输出目录与 meta.json(阶段 0 DoD)。"""
    out = ensure_output_dir(cfg.output.out_dir)
    meta = build_metadata(cfg)
    write_metadata(out, meta)
    return out


def _measurement_keys(m: MeasurementConfig) -> list[str]:
    """展开测量项为结果 dict 键(vn 一条;renyi/tsallis 按 alphas 列表)。"""
    if m.entropy == "vn":
        return [m.name]
    if not m.alphas:
        return [f"{m.name}_{m.entropy}"]
    return [f"{m.name}_{m.entropy}{a:g}" for a in m.alphas]


def _run_measurement(
    psi: torch.Tensor,
    m: MeasurementConfig,
    n: int,
    memory_limit: int,
) -> dict[str, float]:
    """执行单条测量,返回 {key: value}。"""
    out: dict[str, float] = {}
    if m.entropy == "vn":
        out[m.name] = compute_entropy(
            psi, m.subset, kind="vn", n=n, memory_limit=memory_limit,
        )
        return out
    alphas = m.alphas or [2.0]
    for a in alphas:
        key = f"{m.name}_{m.entropy}{a:g}"
        out[key] = compute_entropy(
            psi, m.subset, kind=m.entropy, param=a, n=n, memory_limit=memory_limit,
        )
    return out


def _checkpoint_path(out_dir: Path) -> Path:
    return out_dir / "checkpoint.npz"


def _save_checkpoint(
    path: Path,
    step: int,
    psi: torch.Tensor,
    times: list[float],
    entropies: dict[str, list[float]],
    energies: list[float],
    norms: list[float],
    sz_series: list[list[float]],
    sx_series: list[list[float]],
) -> None:
    """增量落盘断点(含当前态矢量)。"""
    np.savez(
        path,
        step=step,
        psi_real=psi.real.cpu().numpy(),
        psi_imag=psi.imag.cpu().numpy(),
        times=np.array(times, dtype=np.float64),
        energies=np.array(energies, dtype=np.float64),
        norms=np.array(norms, dtype=np.float64),
        **{f"entropy_{k}": np.array(v, dtype=np.float64) for k, v in entropies.items()},
        sz=np.array(sz_series, dtype=np.float64) if sz_series else np.empty((0, 0)),
        sx=np.array(sx_series, dtype=np.float64) if sx_series else np.empty((0, 0)),
    )


def _load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=False)
    entropies = {
        k[len("entropy_") :]: data[k].tolist()
        for k in data.files
        if k.startswith("entropy_")
    }
    psi = data["psi_real"] + 1j * data["psi_imag"]
    return {
        "step": int(data["step"]),
        "psi": psi,
        "times": data["times"].tolist(),
        "energies": data["energies"].tolist(),
        "norms": data["norms"].tolist(),
        "entropies": entropies,
        "sz": data["sz"].tolist() if data["sz"].size else [],
        "sx": data["sx"].tolist() if data["sx"].size else [],
    }


def run_experiment(
    cfg: ExperimentConfig,
    resume: bool = True,
    record_observables: bool = True,
) -> Path:
    """执行完整实验:演化—测量—存盘—绘图。

    Args:
        cfg: 实验配置。
        resume: 若存在 checkpoint 则从断点继续。
        record_observables: 是否记录 ⟨σ^z⟩, ⟨σ^x⟩ 时间序列。

    Returns:
        输出目录 Path。
    """
    out = ensure_output_dir(cfg.output.out_dir)
    n = cfg.model.n
    ham = make_hamiltonian(
        n=n,
        J=cfg.model.J,
        h_x=cfg.model.h_x,
        h_z=cfg.model.h_z,
        bc=cfg.model.bc,  # type: ignore[arg-type]
    )
    propagator = make_propagator(
        ham,
        method=cfg.evolution.method,  # type: ignore[arg-type]
        krylov_tol=cfg.evolution.krylov_tol,
        trotter_dt=cfg.evolution.trotter_dt,
    )
    monitor = EvolutionMonitor.from_config(cfg.monitor)
    times_all = cfg.evolution.measure_times
    mem = cfg.memory_limit_elements

    # 初始化结果容器
    entropy_keys: list[str] = []
    for m in cfg.measurements:
        entropy_keys.extend(_measurement_keys(m))
    entropies: dict[str, list[float]] = {k: [] for k in entropy_keys}

    ckpt = _checkpoint_path(out)
    start_step = 0
    psi: torch.Tensor
    times: list[float] = []
    energies: list[float] = []
    norms: list[float] = []
    sz_series: list[list[float]] = []
    sx_series: list[list[float]] = []

    if resume and ckpt.exists():
        loaded = _load_checkpoint(ckpt)
        if loaded is not None:
            start_step = loaded["step"] + 1
            psi = torch.tensor(
                loaded["psi"], device=ham._device, dtype=torch.complex128
            )
            times = loaded["times"]
            energies = loaded["energies"]
            norms = loaded["norms"]
            for k in entropies:
                if k in loaded["entropies"]:
                    entropies[k] = loaded["entropies"][k]
            sz_series = loaded["sz"]
            sx_series = loaded["sx"]

    if start_step == 0:
        psi = build_initial_state(cfg.initial_state, ham, seed=cfg.seed)

    e0_val = ham.expect_energy(psi).item() if start_step == 0 else energies[0]

    for step in range(start_step, len(times_all)):
        t = times_all[step]
        if step > 0:
            dt = times_all[step] - times_all[step - 1]
            psi = propagator.propagate(psi, dt)

        if step % cfg.monitor.check_every == 0:
            monitor.check(psi, ham, e0_val, t=t)

        times.append(t)
        norms.append(torch.linalg.vector_norm(psi).item())
        energies.append(ham.expect_energy(psi).item())

        for m in cfg.measurements:
            vals = _run_measurement(psi, m, n, mem)
            for k, v in vals.items():
                entropies[k].append(v)

        if record_observables:
            sz_series.append(expect_sz_all(ham, psi).cpu().tolist())
            sx_series.append(expect_sx_all(ham, psi).cpu().tolist())

        if cfg.multipartite is not None and cfg.multipartite.partition:
            mp = multipartite(
                psi,
                cfg.multipartite.partition,
                n=n,
                compute_mutual_info=cfg.multipartite.compute_mutual_info,
                memory_limit=mem,
            )
            for bk, bv in mp.get("blocks", {}).items():
                key = f"mp_{bk}"
                if key not in entropies:
                    entropies[key] = []
                entropies[key].append(float(bv))  # type: ignore[arg-type]
            if "mutual_info" in mp:
                for (i, j), val in mp["mutual_info"].items():  # type: ignore[union-attr]
                    key = f"mi_{i}_{j}"
                    if key not in entropies:
                        entropies[key] = []
                    entropies[key].append(val)

        if cfg.output.checkpoint_every > 0 and (step + 1) % cfg.output.checkpoint_every == 0:
            _save_checkpoint(
                ckpt, step, psi, times, entropies, energies, norms, sz_series, sx_series
            )

    # 最终落盘
    if cfg.output.save_npz:
        np.savez(
            out / "data.npz",
            times=np.array(times, dtype=np.float64),
            energies=np.array(energies, dtype=np.float64),
            norms=np.array(norms, dtype=np.float64),
            **{k: np.array(v, dtype=np.float64) for k, v in entropies.items()},
            sz=np.array(sz_series, dtype=np.float64) if sz_series else np.empty((0, 0)),
            sx=np.array(sx_series, dtype=np.float64) if sx_series else np.empty((0, 0)),
        )

    meta_extra = {
        "n_steps_completed": len(times) - 1,
        "e0": e0_val,
        "final_energy": energies[-1] if energies else None,
    }
    if cfg.output.save_json_meta:
        write_metadata(out, build_metadata(cfg, extra=meta_extra))

    if cfg.output.save_png:
        plot_data = {
            "times": times,
            "entropies": entropies,
            "energies": energies,
            "e0": e0_val,
            "sz": sz_series if record_observables else None,
            "sx": sx_series if record_observables else None,
            "title": cfg.name,
        }
        plot_all_from_run(plot_data, out)

    # 完成后删除 checkpoint
    if ckpt.exists():
        ckpt.unlink()

    return out
