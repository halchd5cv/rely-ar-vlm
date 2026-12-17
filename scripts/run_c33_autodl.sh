#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
name="c33_binding_$(git rev-parse --short HEAD)"
args=()
if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then
  name="${name}_frames"
  args+=(--prepare-only)
elif [[ "${SMOKE:-0}" == 1 ]]; then
  name="${name}_smoke"
  args+=(--smoke)
fi
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || { echo "C33 already running"; exit 1; }
archive="$root/$name.tar.gz"
echo "RUN_NAME=$name"
if [[ ! -f "$archive" ]]; then
  python -u -m research.visual_memory.c33_binding --out-dir "$root/$name" "${args[@]}"
  tar -czf "$archive.tmp" --exclude='.ipynb_checkpoints' --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$archive.tmp" >/dev/null
  mv "$archive.tmp" "$archive"
fi
tar -tzf "$archive" >/dev/null
sha256sum "$archive"
