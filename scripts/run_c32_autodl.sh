#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
mkdir -p "$root"
name="c32_reserve_$(git rev-parse --short HEAD)"
exec 9>"$root/$name.lock"
flock -n 9 || { echo "C32 already running"; exit 1; }
archive="$root/$name.tar.gz"
if [[ -f "$archive" ]]; then
  tar -tzf "$archive" >/dev/null
  sha256sum "$archive"
  exit 0
fi
echo "RUN_NAME=$name"
python -c "import pyarrow" || python -m pip install pyarrow
python -u -m research.visual_memory.c31_benchmark --out-dir "$root/$name" --reserve-only
tar -czf "$archive.tmp" --exclude='.ipynb_checkpoints' --exclude='*.tmp' -C "$root" "$name"
tar -tzf "$archive.tmp" >/dev/null
mv "$archive.tmp" "$archive"
sha256sum "$archive"
