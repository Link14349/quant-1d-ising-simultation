"""ising_evo: 一维量子 Ising 模型精确态矢量演化与纠缠熵测量。

后端约定(见 AGENTS.md 第一节、第二节):
- 全程 complex128 / float64;
- device 自动选择(cuda 可用则 cuda,否则 cpu),全项目 device/dtype
  统一从 `ising_evo.backend` 获取,不得写死 `.cuda()`。
"""

from .backend import DEFAULT_DTYPE, get_device, get_dtype, set_device
from .entropy import (
    compute_entropy,
    multipartite,
    reduced_density_matrix,
    renyi,
    schmidt_spectrum,
    trace_rho_power,
    tsallis,
    von_neumann,
)
from .evolve import (
    EigenPropagator,
    EvolutionMonitor,
    KrylovPropagator,
    TrotterPropagator,
    evolve_trajectory,
    fidelity,
    make_propagator,
    propagate,
)
from .hamiltonian import IsingHamiltonian, make_hamiltonian
from .states import (
    custom_state,
    ground_state,
    ground_state_energy,
    pattern_state,
    product_state,
)

__all__ = [
    "DEFAULT_DTYPE",
    "get_device",
    "get_dtype",
    "set_device",
    "IsingHamiltonian",
    "make_hamiltonian",
    "custom_state",
    "ground_state",
    "ground_state_energy",
    "pattern_state",
    "product_state",
    "compute_entropy",
    "multipartite",
    "reduced_density_matrix",
    "renyi",
    "schmidt_spectrum",
    "trace_rho_power",
    "tsallis",
    "von_neumann",
    "EigenPropagator",
    "EvolutionMonitor",
    "KrylovPropagator",
    "TrotterPropagator",
    "evolve_trajectory",
    "fidelity",
    "make_propagator",
    "propagate",
]

__version__ = "0.0.1"
