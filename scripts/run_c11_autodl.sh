#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
name="c11_883_$(date -u +%Y%m%dT%H%M%SZ)"
python -u -m research.visual_memory.c11_local_merge \
  --manifest "${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}" \
  --model-name "${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}" \
  --out-dir "$root/$name"
tar -czf "$root/$name.tar.gz" -C "$root" "$name"
sha256sum "$root/$name.tar.gz"
