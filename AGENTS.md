# AGENTS.md — 后续 agent 工作约束

本文件对所有在本仓库工作的 agent 有约束力。开工前先读 `introduction.md`(需求)与 `plan.md`(路线图与当前进度),完成阶段后更新 plan.md 的勾选状态。

## 一、硬性约束(不得违反)

1. **精度**:全程 complex128 / float64。禁止为了速度降为 complex64,除非用户明确要求并在结果中标注。
2. **规模**:n ≤ 16。**禁止构造 n > 12 的稠密哈密顿量**(n=16 稠密矩阵 ≈ 69 GB);n > 12 一律通过 matrix-free `apply_H` + Krylov。
3. **RDM 一侧原则**:计算任意子集 A 的熵时,若 |A| > n/2,必须换用补集(纯态下谱相同)。禁止构造维度超过 2^⌈n/2⌉ 的约化密度矩阵。
   同一原则适用于 einsum 收缩途径:**任何收缩(含用户自定义 path)的中间张量不得超过 memory_limit——单位是"元素数"非字节**(默认 CPU 2^26 元素 ≈ 1 GB complex128;检测到 CUDA 时 config 可上调到 2^28~2^29,A100 上跑大 n 时避免被过低默认值误伤回退谱途径而失去收缩途径的交叉校验价值)——naive 全外积在 α=2、n=16 时是 2^32 元素 ≈ 68 GB,必须由路径检查挡住;超限或非整数 α 一律自动回退谱途径。
4. **物理正确性优先**:任何触及 `hamiltonian.py` / `evolve.py` / `entropy.py` 的改动,必须在提交前跑通 `tests/` 中对应的物理基准测试(解析值、QuTiP 交叉验证)。测试失败时修代码,**禁止放宽测试容差来让测试通过**(容差调整需在 commit message 中说明物理理由)。
5. **数值监控不可移除**:演化过程中的 ‖ψ‖ 与能量守恒检查是正确性防线,不得为性能删除(可降频)。默认报警阈值:|‖ψ‖−1| > 1e-8、能量相对漂移 |E(t)−E(0)|/max(|E(0)|, 1e-12) > 1e-6(分母取 max 防止 E(0)=0 退化;config 可调,报警不中断)。
6. **约定固定**:哈密顿量符号约定 `H = -J Σ σ^z σ^z - h_x Σ σ^x - h_z Σ σ^z`,比特序为 site 0 = 最高位(reshape 后第 0 轴)。改约定 = 破坏所有已有结果与测试,禁止单方面更改。
7. **Rényi/Tsallis 定义**(以此为准,不采用其它归一化):
   - Rényi: `S_α = log(Tr ρ^α)/(1−α)`,自然对数;α=1 取 von Neumann 极限 `−Tr ρ log ρ`;
   - Tsallis: `S_q = (1 − Tr ρ^q)/(q−1)`。

## 二、技术栈约定

- 后端:PyTorch;device 自动选择(cuda 可用则 cuda,否则 cpu),**所有代码必须 CPU/GPU 双通**,不得写死 `.cuda()`;device/dtype 统一从 `ising_evo` 的单一配置点获取。
- 收缩:einsum + opt_einsum;用户自定义收缩(表达式 + 路径)是需求的一部分,`entropy.py` 的收缩接口必须保留 `subscripts`/`path` 参数。
- 绘图:matplotlib **Agg 后端**(服务器无显示),输出 PNG;绘图代码不得 `plt.show()`。
- 配置驱动:实验一律通过 YAML config 描述,不在脚本里硬编码参数。
- QuTiP 仅作为开发/测试依赖(CPU、小 n 验证),运行时代码不得 import qutip;版本锁定 `qutip>=5,<6`(4.x/5.x API 不兼容,测试按 5.x 编写)。
- 依赖管理:`pyproject.toml`;新增依赖需有明确理由。
- 测试 device:默认全部在 CPU 上跑;检测到 CUDA 时,物理基准层(`-m physics`)在 cuda 上再跑一遍(保证 CPU/GPU 双通不是空话)。

## 三、工程约定

- 包代码在 `src/ising_evo/`,入口在 `scripts/`,测试在 `tests/`(pytest),结果输出到 `results/<实验名>/`(npz 数据 + json 元数据 + png)。
- `results/` 不入库(见第四节 .gitignore)。
- 每个物理函数的 docstring 必须写明数学定义与约定(公式、比特序、归一化),不确定时以本文件第一节为准。
- 测试分两层:单元(接口/形状/边界)与物理基准(解析值对照,标记 `@pytest.mark.physics`);改物理代码两层都要过。
- 性能优化必须先有基准数字(before/after),不得凭感觉重写。

## 四、git 版本控制约定

本项目使用 git 做版本控制(阶段 0 初始化,`main` 为主分支)。

**提交纪律**
- 提交粒度:一个 commit = 一个自洽的改动(一个功能/一个修复/一份文档),不把无关改动混在一个 commit 里;每完成 plan.md 中的一个勾选项至少提交一次。
- **提交前必须通过测试**:触及物理核心(`hamiltonian.py` / `evolve.py` / `entropy.py`)的 commit,提交前跑 `pytest`(含 `-m physics`);其余改动至少跑单元层。不允许提交已知红的测试(确需分步实现时用 `@pytest.mark.xfail` 标注并在 message 中说明)。
- Commit message 格式:首行 `<模块>: <做了什么>`(如 `entropy: 增加 Tsallis 熵谱途径实现`),中英文均可;若调整了测试容差或物理约定,必须在 message 正文说明物理理由(呼应第一节第 4 条)。
- 每完成 plan.md 一个阶段,打 tag:`stage-0`、`stage-1`、……,并在同一 commit 中更新 plan.md 勾选状态。
- **阶段验收纪律**:每个阶段结束前必须为本阶段新增功能编写详细的单元测试(接口/形状/边界 + 物理基准,见第三节测试分层),测试通过后才允许打 `stage-N` tag;不允许"先打 tag 后补测试"。阶段验收测试与阶段代码在同一阶段的若干 commit 中提交(可拆成"功能 commit"+"测试 commit",也可合并,但不得跨阶段拖延)。

**分支策略**
- 项目为单人+agent 协作,默认直接在 `main` 上小步提交;实验性/破坏性重构(如更换传播子实现、大规模性能改写)开 `feat/<名字>` 分支,验证基准(第五节)全绿后合回。
- 禁止 force push `main`;禁止 rebase 已共享的历史。

**.gitignore(初始化时建立,至少包含)**
```
results/
__pycache__/
*.pyc
.venv/
*.egg-info/
.pytest_cache/
```
- **数据与图不入库**:`results/` 下的 npz/png 一律不提交,结果的可复现性靠 `configs/` 的 YAML(入库)+ 代码版本(commit hash 记录在结果的 json 元数据中)保证。
- 示例配置 `configs/*.yaml` 必须入库。
- 不提交任何大于 1 MB 的二进制文件。

**给 agent 的操作要求**
- 每次会话开始:`git log --oneline -10` + `git status`,了解当前进度与未提交改动;发现他人(或上次会话)留下的未提交改动时,先弄清其意图再动手,不得盲目 `checkout --` 丢弃。
- 会话结束前:工作区应干净(全部提交)或在交接说明中明确列出未提交内容及原因。

## 五、验证基准(改核心代码后的最低验收)

| 检查项 | 期望 |
|--------|------|
| n=10 基态能量 vs QuTiP | 差 < 1e-10 |
| apply_H vs dense_H(n=4..10 随机态) | 差 < 1e-12 |
| Bell/GHZ 半切 S_vN | = log 2(< 1e-12) |
| 直积态任意划分熵 | = 0(< 1e-12) |
| 谱途径 vs einsum 收缩途径(整数 α) | 差 < 1e-10 |
| Krylov 演化能量漂移(n=16, t=20) | < 1e-8 ※ |
| Krylov vs 本征分解(n=8, t=5) | 态 fidelity 差 < 1e-10 |
| Trotter-2 vs 精确(n=8, dt=0.01, t_max=1) | 态 fidelity 差 < 1e-3,且误差随 dt² 标度 ※※ |

※ 1e-8 是默认 `krylov_tol=1e-12` 下 200 步累积漂移的期望值,随容差设置可调;它不是算法精度上限——表中 1e-10/1e-12 那些才是逐次运算层面的精度要求,两类阈值不要混淆。
※※ Trotter 是 O(dt²·t) 近似方法,对它要求 1e-8 一致性在物理上不成立;它的验收标准是"误差量级正确 + 按 dt² 收敛",不是机器精度一致。

## 六、当前状态

- 已有:三份文档(本文件、introduction.md、plan.md)。代码尚未开始,git 仓库尚未初始化(阶段 0 第一项)。
- 下一步:plan.md 阶段 0。
- 用户环境:A100 CUDA Linux服务器.
