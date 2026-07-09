"""纠缠熵:RDM、谱/收缩双途径、Rényi/Tsallis、多分互信息。

定义(AGENTS.md 第一节第 7 条):
- Rényi: S_α = log(Tr ρ^α)/(1−α),自然对数;α→1 为 von Neumann −Tr ρ log ρ;
- Tsallis: S_q = (1 − Tr ρ^q)/(q−1)。

约定:
- |A| > n/2 时自动换用补集(纯态谱相同);
- 收缩途径:整数 α≥2,2α 副本 psi einsum;``subscripts``/``path`` 可自定义;
  所有路径(含用户)过 ``memory_limit``(元素数)检查,超限或非整数 α 回退谱途径。
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Literal

import opt_einsum as oe
import torch

from .backend import get_device, torch_dtype_complex, torch_dtype_float


def _canonicalize_subset(n: int, subset: list[int]) -> tuple[list[int], list[int], bool]:
    """若 |A|>n/2 换用补集;返回 (A_sorted, B_sorted, used_complement)。"""
    if not subset:
        raise ValueError("subset 不能为空")
    if any(i < 0 or i >= n for i in subset):
        raise ValueError(f"subset 含越界索引(0..{n-1}): {subset}")
    if len(set(subset)) != len(subset):
        raise ValueError(f"subset 含重复: {subset}")
    a = sorted(subset)
    b = sorted(set(range(n)) - set(a))
    if len(a) > n // 2:
        return b, a, True
    return a, b, False


def _permute_psi(psi: torch.Tensor, n: int, sites_a: list[int], sites_b: list[int]) -> torch.Tensor:
    """psi reshape (2,)^n 并按 A 轴前置、B 轴后置排列。"""
    tensor = psi.reshape([2] * n)
    order = sites_a + sites_b
    return tensor.permute(order)


def reduced_density_matrix(
    psi: torch.Tensor,
    subset: list[int],
    n: int | None = None,
) -> torch.Tensor:
    """构造约化密度矩阵 ρ_A = M M†(M 为 Schmidt 矩阵,|A|≤⌈n/2⌉)。

    Args:
        psi: 形状 (2^n,) 归一化态矢量。
        subset: 子系统 A 格点索引。
        n: 格点数;省略时由 len(psi) 推断。
    """
    if n is None:
        n = int(round(math.log2(len(psi))))
    if psi.shape != (1 << n,):
        raise ValueError(f"psi 形状须为 ({1<<n},),得到 {tuple(psi.shape)}")
    sites_a, sites_b, _ = _canonicalize_subset(n, subset)
    t = _permute_psi(psi, n, sites_a, sites_b)
    dim_a = 1 << len(sites_a)
    dim_b = 1 << len(sites_b)
    m = t.reshape(dim_a, dim_b)
    rho = m @ m.conj().T
    return rho


def schmidt_spectrum(psi: torch.Tensor, subset: list[int], n: int | None = None) -> torch.Tensor:
    """返回 ρ_A 的非零本征值(= Schmidt 系数平方),降序 float64,归一化为 Tr ρ=1。"""
    if n is None:
        n = int(round(math.log2(len(psi))))
    sites_a, sites_b, _ = _canonicalize_subset(n, subset)
    t = _permute_psi(psi, n, sites_a, sites_b)
    dim_a = 1 << len(sites_a)
    dim_b = 1 << len(sites_b)
    m = t.reshape(dim_a, dim_b)
    s = torch.linalg.svdvals(m)
    lam = (s ** 2).to(torch_dtype_float())
    lam = lam[lam > 1e-15]
    lam = torch.sort(lam, descending=True).values
    tr = lam.sum()
    if tr > 0:
        lam = lam / tr
    return lam


def von_neumann(spectrum: torch.Tensor) -> float:
    """von Neumann 熵 S_vN = −Σ λ log λ(自然对数);谱须非负且归一化。"""
    lam = spectrum[spectrum > 1e-15]
    if lam.numel() == 0:
        return 0.0
    tr = lam.sum()
    if tr > 0:
        lam = lam / tr
    s = (-torch.sum(lam * torch.log(lam))).item()
    return max(0.0, s)


def renyi(
    spectrum_or_trace: torch.Tensor | float,
    alpha: float,
    *,
    alpha_is_trace: bool = False,
) -> float:
    """Rényi 熵 S_α = log(Tr ρ^α)/(1−α);α→1 取 von Neumann 极限。

    Args:
        spectrum_or_trace: 谱(本征值)或 Tr ρ^α(当 ``alpha_is_trace=True``)。
        alpha_is_trace: 若 True,第二参数已是 Tr ρ^α 标量(收缩途径)。
    """
    if abs(alpha - 1.0) < 1e-12:
        if alpha_is_trace:
            raise ValueError("α→1 需谱途径,不能用 Tr ρ^α")
        return von_neumann(spectrum_or_trace)  # type: ignore[arg-type]

    if alpha_is_trace:
        tr = float(spectrum_or_trace)
        if alpha >= 1.0:
            tr = min(tr, 1.0)
        tr = max(tr, 1e-300)
        s = math.log(tr) / (1.0 - alpha)
        return max(0.0, s)

    lam = spectrum_or_trace[spectrum_or_trace > 1e-15]  # type: ignore[union-attr]
    tr = lam.sum()
    if tr > 0:
        lam = lam / tr
    tr_alpha = torch.sum(lam ** alpha).item()
    if alpha >= 1.0:
        tr_alpha = min(tr_alpha, 1.0)
    tr_alpha = max(tr_alpha, 1e-300)
    s = math.log(tr_alpha) / (1.0 - alpha)
    return max(0.0, s)


def tsallis(
    spectrum_or_trace: torch.Tensor | float,
    q: float,
    *,
    q_is_trace: bool = False,
) -> float:
    """Tsallis 熵 S_q = (1 − Tr ρ^q)/(q−1);q→1 取 von Neumann 极限。"""
    if abs(q - 1.0) < 1e-12:
        if q_is_trace:
            raise ValueError("q→1 需谱途径")
        return von_neumann(spectrum_or_trace)  # type: ignore[arg-type]

    if q_is_trace:
        tr = float(spectrum_or_trace)
        if q >= 1.0:
            tr = min(tr, 1.0)
        s = (1.0 - tr) / (1.0 - q)
        return max(0.0, s)

    lam = spectrum_or_trace[spectrum_or_trace > 1e-15]  # type: ignore[union-attr]
    tr = lam.sum()
    if tr > 0:
        lam = lam / tr
    tr_q = torch.sum(lam ** q).item()
    if q >= 1.0:
        tr_q = min(tr_q, 1.0)
    s = (1.0 - tr_q) / (1.0 - q)
    return max(0.0, s)


def _build_einsum_subscripts(na: int, nb: int, alpha: int) -> str:
    """生成 Tr ρ_A^α 的默认 einsum 下标(2α 个 psi/psi* 操作数,交替排列)。"""
    if alpha < 2:
        raise ValueError(f"收缩途径要求整数 α≥2,得到 {alpha}")
    n_sym = na * alpha + nb * alpha
    sym = [oe.get_symbol(i) for i in range(n_sym)]
    idx = 0
    a_groups: list[list[str]] = []
    b_groups: list[list[str]] = []
    for _ in range(alpha):
        a_groups.append([sym[idx + i] for i in range(na)])
        idx += na
        b_groups.append([sym[idx + i] for i in range(nb)])
        idx += nb

    parts: list[str] = []
    for k in range(alpha):
        a_ket = a_groups[k]
        a_bra = a_groups[(k + 1) % alpha]  # 末层连回第 0 组,形成 Tr 闭环
        b = b_groups[k]
        parts.append("".join(a_ket) + "".join(b))
        parts.append("".join(a_bra) + "".join(b))
    return ",".join(parts) + "->"


def _operands_for_einsum(t: torch.Tensor, alpha: int) -> list[torch.Tensor]:
    """交替 ket/bra: t, t*, t, t*, ... 共 2α 个。"""
    ops: list[torch.Tensor] = []
    for _ in range(alpha):
        ops.append(t)
        ops.append(t.conj())
    return ops


def _check_path_memory(
    subscripts: str,
    operands: list[torch.Tensor],
    path: list[tuple[int, ...]],
    memory_limit: int,
) -> None:
    """检查自定义 path 的中间张量规模(元素数)。"""
    sizes = [tuple(op.shape) for op in operands]
    expr = oe.contract_expression(subscripts, *sizes, optimize=path)
    for term in expr.intermediates:
        n_elem = 1
        for d in term.shape:
            n_elem *= d
        if n_elem > memory_limit:
            raise MemoryError(
                f"收缩中间张量 {term.shape} 含 {n_elem} 元素 > memory_limit={memory_limit};"
                "请换路径或回退谱途径"
            )


def trace_rho_power(
    psi: torch.Tensor,
    subset: list[int],
    alpha: float,
    n: int | None = None,
    subscripts: str | None = None,
    path: list[tuple[int, ...]] | None = None,
    memory_limit: int = 1 << 26,
) -> float:
    """收缩途径求 Tr ρ_A^α(整数 α≥2);否则抛错供上层回退谱途径。"""
    if alpha != int(alpha) or alpha < 2:
        raise ValueError(f"收缩途径仅支持整数 α≥2,得到 {alpha}")
    alpha_i = int(alpha)
    if n is None:
        n = int(round(math.log2(len(psi))))
    sites_a, sites_b, _ = _canonicalize_subset(n, subset)
    t = _permute_psi(psi, n, sites_a, sites_b)
    ops = _operands_for_einsum(t, alpha_i)
    sub = subscripts or _build_einsum_subscripts(len(sites_a), len(sites_b), alpha_i)

    if path is not None:
        _check_path_memory(sub, ops, path, memory_limit)
        result = oe.contract(sub, *ops, optimize=path)
    else:
        path_info = oe.contract_path(sub, *ops, optimize="auto", memory_limit=memory_limit)
        result = oe.contract(sub, *ops, optimize=path_info[0])

    return float(torch.real(result).item())


def compute_entropy(
    psi: torch.Tensor,
    subset: list[int],
    kind: Literal["vn", "renyi", "tsallis"] = "vn",
    param: float = 2.0,
    n: int | None = None,
    method: Literal["spectrum", "contraction", "auto"] = "auto",
    subscripts: str | None = None,
    path: list[tuple[int, ...]] | None = None,
    memory_limit: int = 1 << 26,
) -> float:
    """统一熵计算接口;``auto`` 时整数 α 先试收缩,失败回退谱途径。"""
    spec = schmidt_spectrum(psi, subset, n=n)

    if kind == "vn":
        return von_neumann(spec)

    use_contraction = method == "contraction" or (
        method == "auto"
        and kind in ("renyi", "tsallis")
        and param == int(param)
        and int(param) >= 2
    )

    if use_contraction:
        try:
            tr = trace_rho_power(
                psi, subset, int(param), n=n,
                subscripts=subscripts, path=path, memory_limit=memory_limit,
            )
            if kind == "renyi":
                return renyi(tr, param, alpha_is_trace=True)
            return tsallis(tr, param, q_is_trace=True)
        except (MemoryError, ValueError) as exc:
            if method == "contraction":
                raise
            warnings.warn(f"收缩途径失败,回退谱途径: {exc}", stacklevel=2)

    if kind == "renyi":
        return renyi(spec, param)
    if kind == "tsallis":
        return tsallis(spec, param)
    raise ValueError(f"未知 kind {kind!r}")


def multipartite(
    psi: torch.Tensor,
    partition: list[list[int]],
    n: int | None = None,
    kind: Literal["vn", "renyi", "tsallis"] = "vn",
    param: float = 2.0,
    compute_mutual_info: bool = True,
    callbacks: list[Callable[[torch.Tensor, list[list[int]]], float]] | None = None,
    **entropy_kwargs,
) -> dict[str, float | dict[tuple[int, int], float]]:
    """多分纠缠:各块熵 + 可选两两互信息 + 用户回调。

    Returns:
        {"blocks": {label: S}, "mutual_info": {(i,j): I_ij}, "custom": {...}}
    """
    if n is None:
        n = int(round(math.log2(len(psi))))
    block_entropies: dict[str, float] = {}
    for i, block in enumerate(partition):
        block_entropies[f"A{i}"] = compute_entropy(
            psi, block, kind=kind, param=param, n=n, **entropy_kwargs
        )

    result: dict[str, float | dict[tuple[int, int], float]] = {"blocks": block_entropies}

    if compute_mutual_info and len(partition) >= 2:
        mi: dict[tuple[int, int], float] = {}
        for i in range(len(partition)):
            for j in range(i + 1, len(partition)):
                union = sorted(set(partition[i]) | set(partition[j]))
                s_i = block_entropies[f"A{i}"]
                s_j = block_entropies[f"A{j}"]
                s_ij = compute_entropy(psi, union, kind=kind, param=param, n=n, **entropy_kwargs)
                mi[(i, j)] = s_i + s_j - s_ij
        result["mutual_info"] = mi

    if callbacks:
        custom: dict[str, float] = {}
        for k, cb in enumerate(callbacks):
            custom[f"cb{k}"] = cb(psi, partition)
        result["custom"] = custom

    return result
