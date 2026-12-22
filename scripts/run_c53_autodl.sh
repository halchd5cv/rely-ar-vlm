#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C53_COMMIT=$(git rev-parse HEAD)
export C53_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c53_autodl.sh
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
name=c53_mlp_${C53_COMMIT:0:12}
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1
python -u -m research.visual_memory.c53 "$root/$name"
tar -czf "$root/$name.tar.gz.tmp" -C "$root" "$name"
mv "$root/$name.tar.gz.tmp" "$root/$name.tar.gz"
sha256sum "$root/$name.tar.gz"
echo "DOWNLOAD=$root/$name.tar.gz"
