#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag=dev32
extra=()
if [[ "${SMOKE:-0}" == 1 ]]; then
  tag=smoke
  extra+=(--smoke)
fi
name="${RUN_NAME:-c21_${tag}_$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$name" =~ ^c21_${tag}_[a-zA-Z0-9_]+$ && ! -e "$root/$name.tar.gz" ]] || {
  echo "Invalid RUN_NAME or archive already exists: $name" >&2
  exit 2
}
echo "RUN_NAME=$name"
python -u -m research.visual_memory.c20_localization --intersection \
  --manifest "${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}" \
  --model-name "${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}" \
  --out-dir "$root/$name" "${extra[@]}"
tar -czf "$root/$name.tar.gz.tmp" --exclude='.ipynb_checkpoints' -C "$root" "$name"
mv "$root/$name.tar.gz.tmp" "$root/$name.tar.gz"
sha256sum "$root/$name.tar.gz"
