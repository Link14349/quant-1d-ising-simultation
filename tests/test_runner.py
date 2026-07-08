"""runner.py 单元测试:空跑 DoD(生成输出目录 + meta.json)。

覆盖:
- dry_run 创建输出目录(含父目录);
- meta.json 存在且可解析;
- meta.json 含 name / commit_hash / config / ising_evo_version;
- get_commit_hash 在 git 仓库内返回 40 位 hex 或 'unknown';
- ensure_output_dir 幂等(重复调用不报错);
- write_metadata 写入的 JSON 可被 json.load 还原且 config.model.n 一致。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ising_evo.config import default_config
from ising_evo.runner import (
    build_metadata,
    dry_run,
    ensure_output_dir,
    get_commit_hash,
    write_metadata,
)


def test_get_commit_hash_returns_hex_or_unknown():
    h = get_commit_hash()
    assert h == "unknown" or (len(h) == 40 and all(c in "0123456789abcdef" for c in h))


def test_ensure_output_dir_idempotent(tmp_path: Path):
    d = tmp_path / "a" / "b" / "c"
    p1 = ensure_output_dir(str(d))
    p2 = ensure_output_dir(str(d))
    assert p1 == p2 and p1.exists()


def test_dry_run_creates_dir_and_meta(tmp_path: Path):
    cfg = default_config()
    cfg.output.out_dir = str(tmp_path / "out")
    out = dry_run(cfg)
    assert out.exists() and out.is_dir()
    meta_file = out / "meta.json"
    assert meta_file.exists()
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["name"] == cfg.name
    assert "commit_hash" in meta
    assert "ising_evo_version" in meta
    assert meta["config"]["model"]["n"] == cfg.model.n


def test_build_metadata_contains_config_and_hash():
    cfg = default_config()
    meta = build_metadata(cfg)
    assert meta["config"]["model"]["n"] == cfg.model.n
    assert "commit_hash" in meta
    assert meta["name"] == cfg.name


def test_write_metadata_roundtrip(tmp_path: Path):
    cfg = default_config()
    meta = build_metadata(cfg)
    f = write_metadata(tmp_path, meta)
    loaded = json.loads(f.read_text(encoding="utf-8"))
    assert loaded["config"]["model"]["n"] == cfg.model.n
