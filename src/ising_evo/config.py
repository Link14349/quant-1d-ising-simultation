"""YAML 实验配置 schema(dataclass)。

一份配置文件描述一次完整实验:模型参数、初始态、演化、测量列表、
监控阈值、输出目录。字段与推荐默认值见 plan.md 阶段 0。

约定(AGENTS.md 第一节、第二节):
- 模型参数 J/h_x/h_z 本期为标量;接口按"可广播为长度 n 数组"设计
  预留落点(见 hamiltonian.py),但本 schema 仅接受标量;
- 演化的 Krylov 容差与 Trotter 步长是不同概念,分开字段;
- 一切随机性从 `seed` 派生(可复现性要求);
- 测量点 `t_k = k·dt, k=0..n_steps`(含 t=0 初态,共 n_steps+1 个点)。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Sequence

import yaml


# ---------------------------------------------------------------------------
# 子结构
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Ising 模型参数。

    H = -J Σ_i σ^z_i σ^z_{i+1}  -  h_x Σ_i σ^x_i  -  h_z Σ_i σ^z_i
    比特序:site 0 = 最高位(reshape 后第 0 轴)。符号约定固定(AGENTS.md 第6条)。
    """

    n: int
    J: float = 1.0
    h_x: float = 1.0
    h_z: float = 0.0
    bc: str = "obc"  # "obc" 或 "pbc"

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"n 必须 >= 1,得到 {self.n}")
        if self.n > 16:
            raise ValueError(f"n 必须 <= 16(AGENTS.md 第一节第 2 条),得到 {self.n}")
        if self.bc not in ("obc", "pbc"):
            raise ValueError(f"bc 必须为 'obc'/'pbc',得到 {self.bc!r}")


@dataclass
class InitialStateConfig:
    """初始态描述。

    type 取值:
    - "product": 直积态,每格点 (theta, phi) 参数化;`params={"pattern": "all_up"|"all_down"|"neel"|"plus"|"custom", "theta": float|list, "phi": float|list}`
    - "ground": 当前 H 的基态(小 n 稠密 eigh;n>12 Lanczos);
    - "eigenstate": 指定本征态索引,`params={"index": int}`;
    - "custom": 用户给定 2^n 复振幅,`params={"amplitudes": list}`(暂由脚本注入)。
    """

    type: str = "product"
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in ("product", "ground", "eigenstate", "custom"):
            raise ValueError(f"未知初始态类型 {self.type!r}")


@dataclass
class EvolutionConfig:
    """时间演化参数。

    测量点:`t_k = k·dt, k=0..n_steps`,dt = t_max / n_steps(含 t=0,共 n_steps+1 点)。
    Krylov 容差与 Trotter 步长分开:
    - `krylov_tol`:每步 Krylov 传播的误差容差(method="krylov" 时用);
    - `trotter_dt`:Trotter-2 内部子步长(method="trotter" 时用;从一个测量点
      到下一个需 dt/trotter_dt 个子步)。
    """

    method: str = "krylov"
    t_max: float = 20.0
    n_steps: int = 200
    krylov_tol: float = 1e-12
    trotter_dt: float = 0.01

    def __post_init__(self) -> None:
        if self.method not in ("krylov", "eig", "trotter"):
            raise ValueError(f"method 必须为 'krylov'/'eig'/'trotter',得到 {self.method!r}")
        if self.t_max <= 0:
            raise ValueError(f"t_max 必须 > 0,得到 {self.t_max}")
        if self.n_steps < 1:
            raise ValueError(f"n_steps 必须 >= 1,得到 {self.n_steps}")
        if self.method == "eig" and self._model_n is not None and self._model_n > 12:
            raise ValueError(
                f"method='eig' 仅支持 n<=12(AGENTS.md 第一节第 2 条),当前 n={self._model_n}"
            )

    # 用于 eig 方法与 n 的交叉校验;由 ExperimentConfig.__post_init__ 注入
    _model_n: int | None = field(default=None, repr=False, compare=False)

    @property
    def dt(self) -> float:
        """测量间隔(= 一个 Krylov 传播步长)。"""
        return self.t_max / self.n_steps

    @property
    def measure_times(self) -> list[float]:
        """测量时刻 t_k = k·dt, k=0..n_steps(含 t=0,共 n_steps+1 个点)。"""
        return [k * self.dt for k in range(self.n_steps + 1)]


@dataclass
class MeasurementConfig:
    """单条测量项:在某划分上测某类熵(含 α/q 列表)。"""

    name: str
    subset: list[int]  # 子系统 A 的格点索引(任意子集,不要求连续)
    entropy: str = "vn"  # "vn"|"renyi"|"tsallis"
    alphas: list[float] = field(default_factory=list)  # Rényi α 列表 / Tsallis q 列表

    def __post_init__(self) -> None:
        if self.entropy not in ("vn", "renyi", "tsallis"):
            raise ValueError(f"entropy 必须为 'vn'/'renyi'/'tsallis',得到 {self.entropy!r}")


@dataclass
class MonitorConfig:
    """数值监控阈值(AGENTS.md 第一节第 5 条、plan.md 阶段 2)。"""

    norm_tol: float = 1e-8  # |‖ψ‖−1| 超此报警
    energy_rel_tol: float = 1e-6  # |E(t)−E(0)|/max(|E(0)|,1e-12) 超此报警
    energy_abs_floor: float = 1e-12  # 相对漂移分母下限,防 E(0)=0
    check_every: int = 1  # 每 N 个测量点检查一次(降频用)
    raise_on_violation: bool = False  # 报警是否中断(默认仅 warning)


@dataclass
class MultipartiteConfig:
    """多分测量选项(plan.md 阶段 3)。"""

    partition: list[list[int]] = field(default_factory=list)  # {A_1,...,A_k}
    compute_mutual_info: bool = True  # 两两互信息 I(A_i:A_j) 开关


@dataclass
class OutputConfig:
    """输出目录与元数据。"""

    out_dir: str = "results/default"
    save_npz: bool = True
    save_png: bool = True
    save_json_meta: bool = True
    checkpoint_every: int = 20  # 每 N 个测量点增量落盘(断点续跑)


@dataclass
class ExperimentConfig:
    """一份完整实验配置(顶层 dataclass)。"""

    name: str = "default"
    model: ModelConfig = field(default_factory=lambda: ModelConfig(n=8))
    initial_state: InitialStateConfig = field(default_factory=InitialStateConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    measurements: list[MeasurementConfig] = field(default_factory=list)
    multipartite: MultipartiteConfig | None = None
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    seed: int = 0  # 一切随机性从 seed 派生(可复现性要求)
    # einsum 收缩途径中间张量规模上限(元素数,非字节;AGENTS.md 第一节第 3 条)
    memory_limit_elements: int = (1 << 26)  # 2^26 ≈ 67M 元素 ≈ 1 GB complex128

    def __post_init__(self) -> None:
        # 注入 n 给 evolution 做 eig 交叉校验
        object.__setattr__(self.evolution, "_model_n", self.model.n)
        # 重新触发 evolution 校验(若已在构造时跳过 eig 校验,这里再补一次)
        self.evolution.__post_init__()
        # 校验测量 subset 索引范围
        n = self.model.n
        for m in self.measurements:
            if not m.subset:
                raise ValueError(f"测量 {m.name!r} 的 subset 为空")
            if any(not (0 <= i < n) for i in m.subset):
                raise ValueError(
                    f"测量 {m.name!r} 的 subset {m.subset} 含越界索引(合法范围 0..{n-1})"
                )
            if len(set(m.subset)) != len(m.subset):
                raise ValueError(f"测量 {m.name!r} 的 subset 含重复索引: {m.subset}")
        if self.multipartite is not None:
            all_idx: list[int] = []
            for block in self.multipartite.partition:
                all_idx.extend(block)
            if len(set(all_idx)) != len(all_idx):
                raise ValueError("multipartite.partition 各块之间不应重叠")
            if any(not (0 <= i < n) for i in all_idx):
                raise ValueError(f"multipartite.partition 含越界索引(合法范围 0..{n-1})")


# ---------------------------------------------------------------------------
# YAML 加载
# ---------------------------------------------------------------------------
def _model_from_dict(d: dict[str, Any]) -> ModelConfig:
    return ModelConfig(**d)


def _evolution_from_dict(d: dict[str, Any], model_n: int) -> EvolutionConfig:
    ev = EvolutionConfig(**{k: v for k, v in d.items() if k != "_model_n"})
    object.__setattr__(ev, "_model_n", model_n)
    ev.__post_init__()
    return ev


def load_config(path: str | Path) -> ExperimentConfig:
    """从 YAML 文件加载一份完整实验配置。

    YAML 顶层键对应 ExperimentConfig 字段;`measurements` 为列表,
    每项是 MeasurementConfig 的字段映射。
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件 {path} 顶层必须是映射(dict),得到 {type(raw)}")

    model = _model_from_dict(raw.get("model", {}))
    evolution = _evolution_from_dict(raw.get("evolution", {}), model.n)
    initial_state = InitialStateConfig(**raw.get("initial_state", {}))
    measurements = [MeasurementConfig(**m) for m in raw.get("measurements", [])]
    multipartite_raw = raw.get("multipartite")
    multipartite = MultipartiteConfig(**multipartite_raw) if multipartite_raw else None
    monitor = MonitorConfig(**raw.get("monitor", {}))
    output = OutputConfig(**raw.get("output", {}))

    return ExperimentConfig(
        name=raw.get("name", "default"),
        model=model,
        initial_state=initial_state,
        evolution=evolution,
        measurements=measurements,
        multipartite=multipartite,
        monitor=monitor,
        output=output,
        seed=raw.get("seed", 0),
        memory_limit_elements=raw.get("memory_limit_elements", 1 << 26),
    )


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """将配置序列化为可写 JSON/YAML 的 dict(用于结果元数据)。"""
    return asdict(cfg)


def default_config() -> ExperimentConfig:
    """返回一份可用于"空跑 DoD"的最小默认配置(n=4, 一个半链测量)。"""
    return ExperimentConfig(
        name="default",
        model=ModelConfig(n=4, J=1.0, h_x=1.0, h_z=0.0, bc="obc"),
        initial_state=InitialStateConfig(type="product", params={"pattern": "all_up"}),
        evolution=EvolutionConfig(method="krylov", t_max=1.0, n_steps=4),
        measurements=[
            MeasurementConfig(name="half", subset=[0, 1], entropy="vn"),
        ],
        output=OutputConfig(out_dir="results/default"),
    )
