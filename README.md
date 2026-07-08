# ising_evo

一维横场 Ising 模型精确态矢量时间演化与纠缠熵测量（n ≤ 16，PyTorch + CUDA）。

详细需求见 [introduction.md](introduction.md)，实施计划见 [plan.md](plan.md)，agent 约束见 [AGENTS.md](AGENTS.md)。

## 环境要求

- Python ≥ 3.10
- NVIDIA GPU + CUDA（推荐 A100；CPU 可跑小 n 开发验证）
- Linux 服务器（无显示器，matplotlib 使用 Agg 后端）

### 本仓库测试环境（A100 服务器）

| 组件 | 版本 |
|------|------|
| GPU | NVIDIA A100-PCIE-40GB |
| 驱动 | 570.x |
| CUDA（nvcc） | 12.8 |
| Python | 3.10（conda env `ising`） |
| PyTorch | 2.5.1+cu124 |

## 安装

```bash
# 创建环境（示例）
conda create -n ising python=3.10 -y
conda activate ising

# PyTorch（CUDA 12.x，按 https://pytorch.org 选择与驱动匹配的轮子）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 项目依赖
cd /path/to/ising
pip install -e ".[dev]"

# 或手动安装
pip install numpy opt-einsum pyyaml matplotlib pytest "qutip>=5,<6"
pip install -e .
```

开发/测试依赖 QuTiP 5.x（`qutip>=5,<6`），运行时代码不 import qutip。

## 快速开始

```bash
# 运行实验（YAML 配置驱动）
python scripts/run.py configs/quench_critical.yaml

# 空跑（仅生成 meta.json）
python scripts/run.py configs/dry_run_smoke.yaml --dry-run

# 性能基准（各 n × 传播子单步耗时）
python scripts/benchmark.py

# n=16 完整 DoD 实验（200 测量点 + 半链熵）
python scripts/run.py configs/benchmark_n16.yaml

# 测试
pytest tests/ -q
pytest tests/ -m physics -q   # 物理基准（有 CUDA 时 GPU 双通）
```

## 输出

结果写入 `results/<实验名>/`（**不入库**）：

| 文件 | 内容 |
|------|------|
| `data.npz` | times、entropies、energies、norms、sz、sx |
| `meta.json` | commit hash + 完整 config（可复现） |
| `entropies.png` | 熵-时间曲线 |
| `energy_drift.png` | 能量漂移诊断 |
| `observables.png` | ⟨σ^z⟩、⟨σ^x⟩ |

## 示例配置

| 文件 | 说明 |
|------|------|
| `configs/quench_critical.yaml` | 临界 quench，n=12，半链熵 |
| `configs/neel_quench.yaml` | Néel 初态 quench |
| `configs/multipartite_demo.yaml` | 四分划分 + 互信息 |
| `configs/benchmark_n16.yaml` | n=16 完整性能/DoD 实验 |

## 项目结构

```
src/ising_evo/
  backend.py      # device/dtype 单一配置点
  config.py       # YAML schema
  hamiltonian.py  # matrix-free H
  states.py       # 初态
  evolve.py       # Krylov / eig / Trotter
  entropy.py      # 纠缠熵
  observables.py  # ⟨σ^x/z⟩
  runner.py       # 实验主循环
  plotting.py     # PNG 导出
scripts/
  run.py
  benchmark.py
tests/
configs/
results/          # 输出（gitignore）
```
