#!/usr/bin/env bash
# C9 Step 4: Pure 3300-token common memory control for C3 attribution on dev32
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

TEACHER="${TEACHER:-T33}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/c9_common3300_${TEACHER}}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"

mkdir -p "$OUT_DIR"
python -u -m research.visual_memory.c9_common3300 \
  --manifest "$MANIFEST_512F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR" \
  --teacher "$TEACHER"

tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "${OUT_DIR}.tar.gz"
