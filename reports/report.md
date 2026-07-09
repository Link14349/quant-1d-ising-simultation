# $|+\rangle^{\otimes 16}$ 纯纵场演化

**配置**：`configs/plus_longitudinal_n16.yaml`  
**数据**：`reports/plus_hz_n16/`  
**环境**：A100 · CUDA · Krylov 精确演化

---

## 模型

$$
H = -J\sum_{i=0}^{n-2}\sigma^z_i\sigma^z_{i+1} - h_z\sum_{i=0}^{n-1}\sigma^z_i
\qquad (h_x = 0)
$$

| 参数 | 值 |
|------|-----|
| 格点数 $n$ | 16 |
| $J$ | 1.0 |
| $h_x$ | **0.0** |
| $h_z$ | 1.0 |
| 边界 | OBC |
| 初态 | $|+\rangle^{\otimes 16}$ |
| 演化 | $t_\text{max}=20$，$\Delta t=0.1$，201 点 |
| 测量 | 半链 site $\{0,\ldots,7\}$：$S_\text{vN}$、$S_2$ |

---

## 初态性质

$|+\rangle$ 是 $\sigma^x$ 本征态，满足 $\langle\sigma^z\rangle=0$、$\langle\sigma^x\rangle=1$。因此直积初态下

- $\langle\sigma^z_i\sigma^z_{i+1}\rangle = 0$，$\langle\sigma^z_i\rangle = 0$
- **初始能量** $E(0) \approx 0$（各哈密顿量项期望均为零）
- **半链纠缠熵** $S(t=0)=0$（直积态）

无横场时 $[\sum_i\sigma^x_i,\, H]=0$，总 $x$-磁化守恒；演化中 $\langle\sigma^x\rangle$ 从 1 下降，能量在 $\sigma^z$–$\sigma^z$ 耦合驱动下偏离零。

---

## 主要结果

| 量 | $t=0$ | $t=5$ | $t=10$ | $t=20$ | 峰值 |
|----|-------|-------|--------|--------|------|
| $S_\text{vN}$（半链） | 0 | 0.28 | 0.61 | 0.45 | **0.693** @ $t\approx 5.5$ |
| $S_2$（半链） | 0 | 0.16 | 0.54 | 0.33 | **0.693** @ $t\approx 5.5$ |
| $\langle\sigma^x\rangle$（链平均） | 1.00 | — | 0.08 | −0.20 | — |
| $\langle\sigma^z\rangle$（链平均） | 0 | — | 0 | 0 | — |
| $E$ | $\sim 0$ | — | — | $\sim -10^{-13}$ | — |

峰值 $S \approx \ln 2 \approx 0.693$ 表明半链约化密度矩阵一度接近**最大混合的二能级子空间**。

数值上 $|E(t)-E(0)| \sim 10^{-13}$（绝对守恒良好）；因 $E(0)\approx 0$，相对漂移指标不适用。

---

## 图

**半链纠缠熵**

![半链 von Neumann 与 Rényi-2 熵](plus_hz_n16/entropies.png)

**能量**

![能量漂移](plus_hz_n16/energy_drift.png)

**可观测量**

![$\langle\sigma^x\rangle$、$\langle\sigma^z\rangle$ 随时间](plus_hz_n16/observables.png)

---

## 简要结论

1. $|+\rangle^{\otimes 16}$ 在纯纵场 Ising 下从 $E=0$ 出发，$\sigma^z$ 耦合使态偏离初态，半链纠缠单调产生后振荡。
2. $t\approx 5.5$ 时 $S_\text{vN}=S_2=\ln 2$，两熵相等对应半链处于均匀混合态的特殊点。
3. $h_x=0$ 时无量子临界点 quench 行为；曲线反映纵场 Ising 在 $x$-极化初态下的内部结构演化。

---

## 复现

```bash
conda activate ising
python scripts/run.py configs/plus_longitudinal_n16.yaml --no-resume
```
