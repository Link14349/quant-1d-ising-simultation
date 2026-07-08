#!/usr/bin/env bash
# 打包 results/ 供下载到本地
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${1:-ising_results.tar.gz}"
tar -czf "$OUT" -C "$ROOT" results/
echo "已打包: $ROOT/$OUT ($(du -h "$OUT" | cut -f1))"
echo "本地下载示例:"
echo "  scp root@<服务器IP>:$ROOT/$OUT ."
echo "  tar -xzf $OUT"
