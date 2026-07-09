# Néel 态 · 临界 quench · $n=16$

**配置**：`configs/neel_critical_n16.yaml`  
**数据**：`reports/neel_n16/`  
**对照**：[|+⟩ 纵场报告](report.md)

---

## 参数

$$
H = -J\sum_i\sigma^z_i\sigma^z_{i+1} - h_x\sum_i\sigma^x_i
\qquad (h_z = 0)
$$

| 项 | 值 |
|----|-----|
| $n$ | 16 |
| $J$ | 1.0 |
| $h_x$ | **1.0**（临界点 $h_x/J=1$） |
| $h_z$ | **0.0** |
| 边界 | OBC |
| 初态 | Néel $\|\uparrow\downarrow\cdots\rangle$ |
| 演化 | $t_\text{max}=100$，$\Delta t=0.1$，**1001 点** |

---

## 主要结果

| 量 | $t=0$ | $t=20$ | $t=50$ | $t=100$ | 峰值 |
|----|-------|--------|--------|---------|------|
| $S_\text{vN}$（半链） | 0 | 1.77 | 1.84 | 2.30 | **2.95** @ $t\approx 5.1$ |
| $S_2$（半链） | 0 | 1.27 | 1.28 | 1.64 | **2.50** @ $t\approx 5.0$ |
| $E$ | **+15.0** | +15.0 | +15.0 | +15.0 | 守恒 |

- 初态为高能量激发态（$E=+15$）。
- 首峰 $S_\text{vN}\approx 2.95$（$t\approx 5$），之后多周期 revival 振荡。
- 延长至 $t=100$ 可见约 **14 个完整振荡周期**（周期 $\sim 7$ 时间单位）。
- 能量守恒：$|E(t)-E(0)|/|E(0)| \sim 10^{-15}$。

---

## 图

![半链熵](neel_n16/entropies.png)

![能量](neel_n16/energy_drift.png)

![可观测量](neel_n16/observables.png)

---

## 复现

```bash
conda activate ising
python scripts/run.py configs/neel_critical_n16.yaml --no-resume
```
