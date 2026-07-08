"""实验主循环(演化 + 测量 + 存盘)。

阶段 0 仅实现"空跑 DoD":读取 config,创建输出目录,写入元数据 json
(含 config 序列化 + 代码 commit hash),不执行真实演化/测量。
真实演化—测量循环在阶段 4 实现。

元数据约定(AGENTS.md 第四节):json 记录所用代码 commit hash + 配置,
由此可精确复现任意一张图。
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from .config import ExperimentConfig, config_to_dict


def get_commit_hash() -> str:
    """返回当前 HEAD 的 commit hash;若不在 git 仓库则返回 'unknown'。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=Path(__file__).resolve().parent,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (FileNotFoundError, OSError):
        pass
    return "unknown"


def build_metadata(cfg: ExperimentConfig) -> dict:
    """构造结果元数据:config 序列化 + commit hash + 版本。"""
    from . import __version__

    return {
        "name": cfg.name,
        "ising_evo_version": __version__,
        "commit_hash": get_commit_hash(),
        "config": config_to_dict(cfg),
    }


def ensure_output_dir(out_dir: str) -> Path:
    """创建输出目录(含父目录),返回 Path。`results/` 不入库。"""
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_metadata(out_dir: Path, meta: dict) -> Path:
    """将元数据写入 `<out_dir>/meta.json`。"""
    f = out_dir / "meta.json"
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False, default=str)
    return f


def dry_run(cfg: ExperimentConfig) -> Path:
    """阶段 0 DoD:空跑 config,生成输出目录与 meta.json。

    返回输出目录 Path。不执行演化/测量。
    """
    out = ensure_output_dir(cfg.output.out_dir)
    meta = build_metadata(cfg)
    write_metadata(out, meta)
    return out
