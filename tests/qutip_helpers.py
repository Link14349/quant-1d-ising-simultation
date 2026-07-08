"""QuTiP 交叉验证辅助(仅测试/dev 使用,运行时代码不得 import qutip)。"""

from __future__ import annotations

import qutip as qt


def qutip_hamiltonian(
    n: int,
    J: float = 1.0,
    h_x: float = 1.0,
    h_z: float = 0.0,
    bc: str = "obc",
) -> qt.Qobj:
    """构造与 ``ising_evo.hamiltonian`` 相同约定的 QuTiP 哈密顿量。

    比特序:qubit/site 0 = MSB,与项目约定一致(无需索引反转)。
    """
    def op_on_site(op: qt.Qobj, site: int) -> qt.Qobj:
        return qt.tensor([op if k == site else qt.qeye(2) for k in range(n)])

    H = 0
    for i in range(n - 1):
        H = H - J * op_on_site(qt.sigmaz(), i) * op_on_site(qt.sigmaz(), i + 1)
    if bc == "pbc" and n > 1:
        H = H - J * op_on_site(qt.sigmaz(), n - 1) * op_on_site(qt.sigmaz(), 0)
    for i in range(n):
        H = H - h_x * op_on_site(qt.sigmax(), i)
        H = H - h_z * op_on_site(qt.sigmaz(), i)
    return H
