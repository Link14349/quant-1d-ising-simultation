# 一维量子 Ising 模型时间演化与纠缠熵测量

## 项目概述

对一维横场 Ising 模型(可选纵场)做精确的态矢量(exact state-vector)时间演化,并沿演化轨迹测量各类纠缠熵。系统规模 n ≤ 16 个格点,每格点为 spin-1/2,Hilbert 空间维度 2^n ≤ 65536,可完全放入显存做精确计算(无截断、无近似,Trotter 仅作为可选方案)。

目标运行环境:服务器 NVIDIA A100 + CUDA,Python;本地 CPU 可跑小规模(n ≤ 12)用于开发与验证。

## 物理模型

哈密顿量(约定可配置):

```
H = -J Σ_i σ^z_i σ^z_{i+1}  -  h_x Σ_i σ^x_i  -  h_z Σ_i σ^z_i
```

- 边界条件:开边界(OBC)/ 周期边界(PBC)可选。
- 耦合 J、横场 h_x、纵场 h_z 均可配置(支持逐格点不均匀,作为扩展项)。
- 临界点参考:h_z = 0 时,|h_x/J| = 1 为量子临界点,可用于 quench 实验的基准。

## 核心功能

1. **初始态自由设置**
   - 直积态:任意每格点自旋方向(如全上 |↑…↑⟩、Néel 态 |↑↓↑↓…⟩、全 |+⟩ 等);
   - 哈密顿量(可以是另一组参数下的 H)的基态 / 任意本征态 → 实现 quench 协议;
   - 用户直接给定的任意 2^n 复振幅矢量。

2. **时间演化**
   - 默认:matrix-free Krylov(Lanczos)传播子,精确到指定容差,n = 16 也无需构造稠密矩阵;
   - n ≤ 12 可选:一次性本征分解 H,之后任意时刻演化为矩阵乘法;
   - 可选:二阶 Trotter 分解(用于与精确结果对比、或未来接大 n 的张量网络方法)。

3. **纠缠熵测量**(沿时间轨迹逐点测量)
   - **Hilbert 空间任意切分**:子系统 A 为任意格点子集(不要求连续),二分(bipartite)与多分(multi-partite,给定划分 {A₁, …, A_k})均支持;
   - **Rényi 熵** S_α = log(Tr ρ_A^α) / (1−α),支持任意 α(α→1 极限即 von Neumann 熵);
   - **Tsallis 熵** S_q = (1 − Tr ρ_A^q) / (q−1);
   - 多分情形:各块的熵、互信息 I(A:B)、以及基于用户自定义收缩的组合量;
   - **张量网络收缩方式可自定义**:态矢量 reshape 为 (2,)^n 张量,约化密度矩阵 / Tr ρ^α 通过 einsum 表达式收缩,收缩路径可由用户指定或交给 opt_einsum 优化。

4. **可观测量**(附带):⟨σ^x⟩、⟨σ^z⟩、两点关联、能量守恒检查(数值精度监控)。

5. **可视化**:各类熵及可观测量随时间的演化曲线,matplotlib 生成并导出 PNG(服务器无显示环境,使用 Agg 后端)。

## 技术栈

| 组件 | 选择 | 说明 |
|------|------|------|
| 数组/GPU 后端 | PyTorch (CUDA) | complex128 全流程;CPU 后端自动回退,便于本地开发 |
| 收缩路径优化 | opt_einsum | 自定义 einsum 表达式 + 路径 |
| 可视化 | matplotlib (Agg) | 导出 PNG |
| 配置 | YAML + dataclass | 一份配置文件描述一次完整实验 |
| 验证 | QuTiP(仅开发依赖,`>=5,<6`) | 小 n 交叉验证,5.x API |
| 版本控制 | git | 主分支 `main`,阶段完成打 `stage-N` tag;工作流约定见 AGENTS.md |

结果可复现性约定:`results/` 下的数据与图不入库,每次实验的 json 元数据记录所用代码的 commit hash + 配置文件,配置 YAML 入库,由此可精确复现任意一张图。

精度约定:全程 complex128 / float64。

## 目录结构(规划)

```
ising/
├── introduction.md      # 本文件(项目说明)
├── plan.md              # 实施计划
├── AGENTS.md            # 后续 agent 的约束文件
├── configs/             # 实验配置 (YAML)
├── src/ising_evo/
│   ├── __init__.py
│   ├── backend.py       # device/dtype 单一配置点(全项目唯一来源)
│   ├── config.py        # YAML 实验配置 schema (dataclass)
│   ├── hamiltonian.py   # matrix-free H 作用、稠密构造(小 n)
│   ├── states.py        # 初始态构造
│   ├── evolve.py        # Krylov / 本征分解 / Trotter 传播子
│   ├── entropy.py       # RDM、Rényi/Tsallis、自定义收缩
│   ├── observables.py   # 可观测量
│   ├── runner.py        # 实验主循环(演化 + 测量 + 存盘)
│   └── plotting.py      # 曲线绘制 → PNG
├── scripts/             # 命令行入口
├── tests/               # 单元测试与物理基准测试
└── results/             # 输出:数据 (npz) + 图 (png)
```

## 使用方式(预期)

```bash
python scripts/run.py configs/quench_critical.yaml
# → results/quench_critical/entropies.npz, renyi_S2_halfchain.png, ...
```

## 关键规模估算(n = 16)

- 态矢量:2^16 × complex128 = 1 MB —— 极小;
- 稠密 H:65536² × complex128 ≈ 69 GB —— **不构造**,一律 matrix-free;
- 二分 RDM(半链 8 格点):256 × 256 —— 谱分解开销可忽略;
- 纯态性质:ρ_A 与 ρ_Ā 谱相同,任意子集只需处理较小一侧,RDM 维度 ≤ 2^8。

瓶颈在时间步数 × Krylov 迭代的矩阵-矢量乘,A100 上单步毫秒级,完整实验秒~分钟级。
