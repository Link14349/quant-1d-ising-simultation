"""config.py 单元测试:YAML schema、dataclass 校验、测量点定义。

覆盖:
- 默认值与 plan.md 阶段 0 推荐默认一致;
- ModelConfig 边界(n<1, n>16, bc 非法);
- EvolutionConfig method 非法、t_max<=0、n_steps<1;
- EvolutionConfig.method='eig' 与 n>12 交叉校验拒绝;
- measure_times 含 t=0 且长度 n_steps+1(消歧 off-by-one);
- MeasurementConfig subset 越界/重复/空;
- MultipartiteConfig 重叠/越界;
- load_config 从 YAML 加载与字段映射;
- config_to_dict 可序列化(asdict);
- default_config 可构造并通过校验。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ising_evo.config import (
    ExperimentConfig,
    EvolutionConfig,
    InitialStateConfig,
    MeasurementConfig,
    ModelConfig,
    default_config,
    load_config,
    config_to_dict,
)


# ---------------------------------------------------------------------------
# 默认值
# ---------------------------------------------------------------------------
def test_default_values_match_plan():
    ev = EvolutionConfig()
    assert ev.method == "krylov"
    assert ev.t_max == 20.0
    assert ev.n_steps == 200
    assert ev.krylov_tol == 1e-12
    assert ev.trotter_dt == 0.01


def test_model_defaults():
    m = ModelConfig(n=8)
    assert m.J == 1.0 and m.h_x == 1.0 and m.h_z == 0.0 and m.bc == "obc"


# ---------------------------------------------------------------------------
# measure_times:消歧 off-by-one(含 t=0,共 n_steps+1 个点)
# ---------------------------------------------------------------------------
def test_measure_times_includes_zero_and_has_n_steps_plus_one():
    ev = EvolutionConfig(t_max=1.0, n_steps=4)
    times = ev.measure_times
    assert times[0] == 0.0
    assert len(times) == ev.n_steps + 1
    assert times[-1] == pytest.approx(ev.t_max)
    assert ev.dt == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# ModelConfig 边界
# ---------------------------------------------------------------------------
def test_model_n_too_small():
    with pytest.raises(ValueError):
        ModelConfig(n=0)


def test_model_n_too_large():
    with pytest.raises(ValueError):
        ModelConfig(n=17)


def test_model_bc_invalid():
    with pytest.raises(ValueError):
        ModelConfig(n=4, bc="apbc")


# ---------------------------------------------------------------------------
# EvolutionConfig 校验
# ---------------------------------------------------------------------------
def test_evolution_method_invalid():
    with pytest.raises(ValueError):
        EvolutionConfig(method="rk4")


def test_evolution_t_max_nonpositive():
    with pytest.raises(ValueError):
        EvolutionConfig(t_max=0.0)


def test_evolution_n_steps_too_small():
    with pytest.raises(ValueError):
        EvolutionConfig(n_steps=0)


def test_evolution_eig_with_large_n_rejected():
    # eig 仅支持 n<=12;通过 ExperimentConfig 构造时触发交叉校验拒绝
    with pytest.raises(ValueError):
        ExperimentConfig(
            model=ModelConfig(n=14),
            evolution=EvolutionConfig(method="eig"),
        )
    # 直接对 EvolutionConfig 注入 _model_n 也应拒绝
    ev = EvolutionConfig(method="eig")
    object.__setattr__(ev, "_model_n", 14)
    with pytest.raises(ValueError):
        ev.__post_init__()


def test_evolution_eig_with_small_n_ok():
    ev = EvolutionConfig(method="eig")
    object.__setattr__(ev, "_model_n", 10)
    ev.__post_init__()  # 不应抛


# ---------------------------------------------------------------------------
# MeasurementConfig subset 校验
# ---------------------------------------------------------------------------
def test_measurement_subset_out_of_range():
    with pytest.raises(ValueError):
        ExperimentConfig(
            model=ModelConfig(n=4),
            measurements=[MeasurementConfig(name="x", subset=[4], entropy="vn")],
        )


def test_measurement_subset_duplicate():
    with pytest.raises(ValueError):
        ExperimentConfig(
            model=ModelConfig(n=4),
            measurements=[MeasurementConfig(name="x", subset=[0, 0], entropy="vn")],
        )


def test_measurement_subset_empty():
    with pytest.raises(ValueError):
        ExperimentConfig(
            model=ModelConfig(n=4),
            measurements=[MeasurementConfig(name="x", subset=[], entropy="vn")],
        )


def test_measurement_entropy_invalid():
    with pytest.raises(ValueError):
        MeasurementConfig(name="x", subset=[0], entropy="weird")


# ---------------------------------------------------------------------------
# MultipartiteConfig 校验
# ---------------------------------------------------------------------------
def test_multipartite_overlap_rejected():
    from ising_evo.config import MultipartiteConfig

    with pytest.raises(ValueError):
        ExperimentConfig(
            model=ModelConfig(n=4),
            multipartite=MultipartiteConfig(partition=[[0, 1], [1, 2]]),
        )


def test_multipartite_out_of_range_rejected():
    from ising_evo.config import MultipartiteConfig

    with pytest.raises(ValueError):
        ExperimentConfig(
            model=ModelConfig(n=4),
            multipartite=MultipartiteConfig(partition=[[0, 1], [2, 5]]),
        )


# ---------------------------------------------------------------------------
# InitialStateConfig
# ---------------------------------------------------------------------------
def test_initial_state_type_invalid():
    with pytest.raises(ValueError):
        InitialStateConfig(type="bogus")


# ---------------------------------------------------------------------------
# YAML 加载
# ---------------------------------------------------------------------------
def test_load_config_smoke_yaml(tmp_path: Path):
    yaml_text = """
name: smoke
seed: 7
model:
  n: 6
  J: 1.0
  h_x: 0.5
  h_z: 0.0
  bc: pbc
evolution:
  method: krylov
  t_max: 2.0
  n_steps: 10
measurements:
  - name: half
    subset: [0, 1, 2]
    entropy: renyi
    alphas: [2.0, 3.0]
output:
  out_dir: results/smoke
"""
    p = tmp_path / "smoke.yaml"
    p.write_text(yaml_text, encoding="utf-8")
    cfg = load_config(p)
    assert cfg.name == "smoke"
    assert cfg.seed == 7
    assert cfg.model.n == 6 and cfg.model.bc == "pbc"
    assert cfg.model.h_x == 0.5
    assert cfg.evolution.t_max == 2.0 and cfg.evolution.n_steps == 10
    assert len(cfg.measurements) == 1
    m = cfg.measurements[0]
    assert m.entropy == "renyi" and m.alphas == [2.0, 3.0]
    # 默认 monitor/output 字段被填充
    assert cfg.monitor.norm_tol == 1e-8
    assert cfg.output.out_dir == "results/smoke"


def test_load_config_top_level_not_dict_rejected(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


# ---------------------------------------------------------------------------
# 序列化 + default_config
# ---------------------------------------------------------------------------
def test_config_to_dict_serializable():
    cfg = default_config()
    d = config_to_dict(cfg)
    assert isinstance(d, dict)
    assert d["model"]["n"] == 4
    assert "evolution" in d and "measurements" in d


def test_default_config_valid():
    cfg = default_config()
    # 触发所有校验
    cfg.__post_init__()
    assert cfg.model.n == 4
    assert len(cfg.evolution.measure_times) == cfg.evolution.n_steps + 1
