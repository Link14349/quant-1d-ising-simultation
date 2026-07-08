"""命令行入口:``python scripts/run.py <config.yaml>``。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from ising_evo.config import default_config, load_config  # noqa: E402
from ising_evo.runner import dry_run, run_experiment  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ising-run",
        description="一维 Ising 模型精确态矢量演化与纠缠熵测量",
    )
    parser.add_argument(
        "config",
        nargs="?",
        help="实验配置 YAML 路径;省略时用内置 default 配置",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅生成输出目录与 meta.json,不执行演化",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="忽略 checkpoint,从头跑",
    )
    args = parser.parse_args(argv)

    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = default_config()

    if args.dry_run:
        out = dry_run(cfg)
        print(f"[dry-run] 输出目录: {out}")
        print(f"[dry-run] 元数据:   {out / 'meta.json'}")
    else:
        out = run_experiment(cfg, resume=not args.no_resume)
        print(f"[run] 输出目录: {out}")
        print(f"[run] 数据:     {out / 'data.npz'}")
        if cfg.output.save_png:
            print(f"[run] 图:       {out / 'entropies.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
