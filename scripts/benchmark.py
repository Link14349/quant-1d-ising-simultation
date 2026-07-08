#!/usr/bin/env python3
"""传播子单步耗时基准:n = 12/14/16 × krylov / eig / trotter。

输出 Markdown 表格到 stdout，并写入 results/benchmark/propagator_timing.md。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import torch

from ising_evo.backend import get_device
from ising_evo.evolve import EigenPropagator, KrylovPropagator, TrotterPropagator
from ising_evo.hamiltonian import make_hamiltonian
from ising_evo.states import pattern_state

NS = [12, 14, 16]
N_REPEAT = 5
DT = 0.1


def _time_step(prop, psi, dt: float, warmup: int = 2, repeat: int = N_REPEAT) -> float:
    for _ in range(warmup):
        psi = prop.propagate(psi, dt)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    cur = psi
    for _ in range(repeat):
        cur = prop.propagate(cur, dt)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat * 1000.0  # ms


def main() -> int:
    device = get_device()
    print(f"# 传播子单步耗时基准 (device={device}, dt={DT}, repeat={N_REPEAT})\n")
    print("| n | krylov (ms) | eig (ms) | trotter (ms) |")
    print("|---|-------------|----------|--------------|")

    rows: list[str] = []
    for n in NS:
        ham = make_hamiltonian(n, J=1.0, h_x=1.0, h_z=0.0, device=device)
        psi = pattern_state(n, "plus", device=device)
        krylov_ms = _time_step(KrylovPropagator(ham), psi.clone(), DT)
        eig_ms = "—"
        if n <= 12:
            eig_ms = f"{_time_step(EigenPropagator(ham), psi.clone(), DT):.2f}"
        trotter_ms = _time_step(TrotterPropagator(ham, trotter_dt=0.01), psi.clone(), DT)
        line = f"| {n} | {krylov_ms:.2f} | {eig_ms} | {trotter_ms:.2f} |"
        print(line)
        rows.append(line)

    out_dir = _ROOT / "results" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = (
        f"# 传播子单步耗时基准\n\n"
        f"device={device}, dt={DT}, repeat={N_REPEAT}\n\n"
        "| n | krylov (ms) | eig (ms) | trotter (ms) |\n"
        "|---|-------------|----------|--------------|\n"
        + "\n".join(rows)
        + "\n"
    )
    (out_dir / "propagator_timing.md").write_text(md, encoding="utf-8")
    print(f"\n已写入 {out_dir / 'propagator_timing.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
