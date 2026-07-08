# 实施计划 (plan.md)

按阶段推进,每阶段有明确的完成标准(Definition of Done)。物理正确性验证贯穿始终:每个物理组件必须先通过与解析结果 / QuTiP 小 n 交叉验证,才能进入下一阶段。需求见 [introduction.md](introduction.md),硬性约束见 [AGENTS.md](AGENTS.md)。

## 阶段 0:项目骨架与后端抽象

- [x] `git init`,建立 `.gitignore`(results/、__pycache__/、.venv/ 等,清单见 AGENTS.md 第四节),首个 commit 提交三份文档;此后按 AGENTS.md 的 git 约定小步提交,每完成一个阶段打 `stage-N` tag。
- [x] 建立目录结构(见 introduction.md),`pyproject.toml`(包名 `ising_evo`;QuTiP 为可选 dev 依赖并**锁定大版本** `qutip>=5,<6`,测试代码按 5.x API 编写),pytest 配置。
- [x] `backend.py` 后端单一配置点:`device = "cuda" if available else "cpu"`,dtype 统一 complex128;**全项目 device/dtype 只从此处获取**。
- [x] `config.py` YAML 配置 schema(dataclass),字段与推荐默认值:
  - 模型:`n, J=1.0, h_x=1.0, h_z=0.0, bc="obc"`(本期 J/h_x/h_z 为标量,见阶段 1);
  - 初始态:类型 + 参数;
  - 演化:`method="krylov"`, `t_max=20.0`, `n_steps=200`(测量间隔数,测量间隔 dt=t_max/n_steps=0.1);**测量点定义为 `t_k = k·dt, k=0..n_steps`(含 t=0 初态,共 n_steps+1 个点)**——quench 实验需要 t=0 初值,且 npz 时间轴长度固定为 n_steps+1;**Krylov 容差与 Trotter 步长是不同概念,分开字段**:`krylov_tol=1e-12`(每步传播误差)、`trotter_dt=0.01`(仅 method="trotter" 时使用,内部细分步长,从一测量点到下一测量点需 dt/trotter_dt 个子步);
  - `seed: int = 0`:随机初态、Lanczos 起始向量等一切随机性从 seed 派生(可复现性要求);
  - 测量列表(每项 = 划分 + 熵类型 + α/q 列表)、监控阈值(默认见阶段 2)、输出目录。
- [x] 测试 device 约定:默认在 CPU 上跑全部测试;检测到 CUDA 时物理基准测试(`-m physics`)在 cuda 上再跑一遍,保证双通。

**DoD**:空跑一个 config,生成输出目录与元数据 json。

## 阶段 1:哈密顿量与初始态

- [x] `hamiltonian.py`:
  - matrix-free `apply_H(psi)`:σ^z σ^z 与 h_z σ^z 项均为对角,**合并预计算为单一对角向量**(diag = diag_zz + diag_z,一次逐元素乘);σ^x 项为比特翻转(index 位运算 / gather 实现,GPU 友好);
  - 耦合范围:**本期 J/h_x/h_z 为标量**;接口按"可广播为长度 n 的数组"设计(参数进函数后立即 broadcast 成数组再用),为逐格点不均匀留好落点,但不在本期实现/测试数组输入;
  - 小 n (≤12) 稠密构造 `dense_H()`,仅用于验证与本征分解演化。
- [x] `states.py`:直积态(任意单格点方向,θ/φ 参数化)、Néel、|+⟩^n、基态(小 n 稠密 eigh;n>12 用 Lanczos 求最低本征态)、用户自定义振幅数组。
- [x] 测试:apply_H 与 dense_H 一致(n=4..10 随机态);与 QuTiP 的 H 矩阵逐元素一致;OBC/PBC 各自验证。

**DoD**:n=10 基态能量与 QuTiP 相差 < 1e-10。

## 阶段 2:时间演化

- [x] `evolve.py` 三种传播子,统一接口 `propagate(psi, t) -> psi_t`:
  1. **Krylov/Lanczos**(默认):自适应子空间维数,容差可配;只依赖 apply_H;
  2. **本征分解**(n ≤ 12):`U exp(-iEt) U†`,一次分解、任意时刻;
  3. **Trotter-2**(可选):**两层结构,不是三层**——σ^z σ^z 与 h_z σ^z 合并为一个 z-对角层;Σ σ^x_i 各项互相对易,在 x 基底下也是单一对角层(Hadamard 变换进出,或逐位 2×2 混合)。对称分解:半步 z 层 → 整步 x 层 → 半步 z 层。
- [x] 数值监控:每个测量时刻检查 ‖psi‖ 与 ⟨H⟩ 漂移,超阈值报警(warning,不中断)。默认阈值(写入 config,可调):|‖ψ‖−1| > 1e-8 报警;能量相对漂移 |E(t)−E(0)|/max(|E(0)|, 1e-12) > 1e-6 报警(分母取 max 防止 E(0)=0 退化)。
- [x] 测试(注意精确方法与近似方法容差不同,不得混用一个标准):
  - Krylov vs 本征分解(n=8, t=5):态 fidelity 差 < 1e-10;
  - Trotter-2 vs 精确(n=8, **固定 `trotter_dt=0.01`, 演化到终态 t_max=1, 只比较 t=1 终态 fidelity**):fidelity 差 < 1e-3 —— Trotter 是 O(dt²·t) 近似,**不可能也不应该要求 1e-8**(注意此处 dt 是 `trotter_dt` 内部子步长,不是测量间隔 dt=0.1);另验证误差随 dt² 标度(trotter_dt 减半误差约 1/4);
  - n=2 单比特 Rabi 解析解对照;能量守恒 < 1e-10(Krylov, 默认 krylov_tol)。

**DoD**:n=16 在 GPU 上完成 t_max=20、200 个测量点的演化,能量漂移 < 1e-8,并记录耗时。

## 阶段 3:纠缠熵(核心)

- [x] `entropy.py`:
  - `reduced_density_matrix(psi, subset)`:psi reshape 为 (2,)^n,子集轴前置,合并为 (2^|A|, 2^|B|) 矩阵 M,ρ_A = M M†;**|A| > n/2 时自动换用补集**(纯态谱相同,Rényi/Tsallis 只依赖谱);
  - 谱途径:对 M 做 SVD → 奇异值平方 = ρ_A 谱 → 任意 α 的 Rényi / Tsallis 一次谱多次求值;
  - 收缩途径(整数 α ≥ 2):Tr ρ_A^α 直接写成 psi 的 2α 副本 einsum,由 opt_einsum 求路径;**收缩表达式与路径暴露为用户可自定义接口**(默认自动,允许传入 einsum 串 + path);
  - **收缩途径规模防线**:好的路径(先缩掉补集指标得 ρ_A 再链乘)中间张量 ≤ 2^(2·min(|A|,|Ā|)) 元素,本身安全;危险在坏路径——naive 全外积是 2^(αn) 元素(α=2, n=16 即 68 GB)。因此:默认路径一律经 opt_einsum 并设 `memory_limit`(**单位为元素数,非字节**;默认 CPU 2^26 ≈ 1 GB complex128,有 CUDA 时 config 可上调到 2^28~2^29);**用户自定义 path 也过同一中间张量规模检查**,超限报错并提示回退;非整数 α 或超限时自动回退谱途径;
  - 熵函数:`renyi(spectrum_or_trace, alpha)`(α→1 用 von Neumann 分支)、`tsallis(..., q)`;
  - 多分:`multipartite(psi, partition)` → 各块熵;两两互信息 I(A_i:A_j) = S_i + S_j − S_ij 作为**config 开关项**(默认开启;S_ij 的并集若超半链自动用补集,n≤16 下成本可忽略);其它组合量允许用户注册回调。
- [x] 测试(关键正确性关卡):
  - Bell 态 / GHZ / W 态的各熵解析值。注:三者纠缠谱都有简单闭式,任意 α 都可直接对照——Bell/GHZ 半切谱 {1/2, 1/2};W 态任意 k 格点子集谱 {k/n, (n−k)/n}(因 ρ_A = (k/n)|W_k⟩⟨W_k| + ((n−k)/n)|0…0⟩⟨0…0|),不需要找多项式根;
  - 直积态一切划分熵 = 0;
  - 谱途径 vs 收缩途径一致(整数 α);
  - 随机态下与 QuTiP `entropy_vn` / ptrace 一致(n ≤ 10,含非连续子集);
  - Rényi α→1 收敛到 von Neumann。

**DoD**:上述测试全绿,n=16 半链 S₂ 单次测量 GPU 耗时记录在案。

## 阶段 4:实验主循环与可视化

- [x] `runner.py`:演化—测量循环;结果(时间格点 × 各测量量)存 npz + 元数据 json;**断点续跑建议实现**(每 N 个测量点增量落盘,重跑时从最后落盘点继续——调试期反复跑同一 config 时收益明显)。
- [x] `plotting.py`:熵-时间曲线(多划分/多 α 同图或分图)、可观测量曲线、能量漂移诊断图;Agg 后端,导出 PNG(300 dpi)。
- [x] `scripts/run.py` CLI 入口。
- [x] 示例配置:
  - `quench_critical.yaml`:全上态 quench 到 h_x = J(临界),看半链熵线性增长→饱和;
  - `neel_quench.yaml`:Néel 态 quench;
  - `multipartite_demo.yaml`:四分划分 + 互信息。

**DoD**:一条命令跑完 quench 实验并产出 PNG;半链熵曲线呈现教科书式线性增长 + 饱和。

## 阶段 5:A100 部署与性能

- [x] 服务器环境说明(CUDA 版本、`pip install` 步骤)写入 README 小节;
- [x] 基准脚本:n = 12/14/16 × 各传播子的 step 耗时表;
- [x] 若 apply_H 成为瓶颈:σ^x 翻转向量化为一次 gather(预计算 index 表),避免 Python 循环逐项。**本期 profiling 未触发**:n=16 Krylov ~27ms/步,完整实验 44s ≪ 5min DoD,暂不优化。

**DoD**:n=16 完整实验(200 测量点 + 半链 S₂/S_vN)在 A100 上 < 5 分钟。✅ 实测 **~44s**(201 点,能量漂移 ~6e-15)。

## 风险与备注

- **不构造 n>12 的稠密 H**(n=16 需 69 GB),一切经 apply_H;
- Tr ρ^α 的收缩途径在非整数 α、或中间张量超过 memory_limit 时不可用,自动回退谱途径(规模防线见阶段 3);
- Trotter 只用于对照,精确曲线一律 Krylov / 本征分解;
- 未来扩展(不在本期):n > 16 的 MPS/TEBD、开放系统 Lindblad、负性 (negativity)。
