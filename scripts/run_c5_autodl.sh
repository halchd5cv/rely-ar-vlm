#!/usr/bin/env bash
# One feature pass serves both C3 position conditions. No C3 data required on the GPU.
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
dir="$root/c5_residual"
args=(--manifest "${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
      --model-name "${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
      --out-dir "$dir")
if [[ "${SMOKE:-0}" == 1 ]]; then
  python -u -m research.visual_memory.c5_residual_features "${args[@]}" --smoke
  exit 0
fi
python -u -m research.visual_memory.c5_residual_features "${args[@]}"
tar -czf "$dir.tar.gz" -C "$root" c5_residual/run.json c5_residual/video_{01..32}.npz
sha256sum "$dir.tar.gz"
