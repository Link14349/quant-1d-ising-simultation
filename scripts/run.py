"""命令行入口:`python scripts/run.py <config.yaml>`。

阶段 0:仅空跑(生成输出目录 + meta.json)。
后续阶段在此接入真实演化—测量—绘图循环。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让 scripts/ 能 import src 下的包(未 pip install 时)
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from ising_evo.config import default_config, load_config  # noqa: E402
from ising_evo.runner import dry_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ising-run",
        description="一维 Ising 模型精确态矢量演化与纠缠熵测量",
    )
    parser.add_argument(
        "config",
        nargs="?",
        help="实验配置 YAML 路径;省略时用内置 default 配置(阶段 0 空跑 DoD 用)",
    )
    args = parser.parse_args(argv)

    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = default_config()

    out = dry_run(cfg)
    print(f"[dry-run] 输出目录: {out}")
    print(f"[dry-run] 元数据:   {out / 'meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
