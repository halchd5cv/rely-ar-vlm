#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag=benchmark
extra=()
if [[ "${SMOKE:-0}" == 1 ]]; then
  tag=smoke
  extra+=(--smoke)
fi
name="${RUN_NAME:-c31_${tag}_$(git rev-parse --short HEAD)}"
[[ "$name" =~ ^c31_${tag}_[a-zA-Z0-9_]+$ ]] || exit 2
archive="$root/$name.tar.gz"
if [[ -f "$archive" ]]; then
  tar -tzf "$archive" >/dev/null
  sha256sum "$archive"
  exit 0
fi
echo "RUN_NAME=$name"
python -u -m research.visual_memory.c31_benchmark --out-dir "$root/$name" "${extra[@]}"
tar -czf "$archive.tmp" --exclude='.ipynb_checkpoints' --exclude='*.tmp' -C "$root" "$name"
tar -tzf "$archive.tmp" >/dev/null
mv "$archive.tmp" "$archive"
sha256sum "$archive"
