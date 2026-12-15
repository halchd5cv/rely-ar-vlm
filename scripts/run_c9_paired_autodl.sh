#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
args=(--manifest "${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
      --model-name "${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}" --paired)
if [[ "${SMOKE:-0}" == 1 ]]; then args+=(--smoke); fi
for mode in orig T33; do
  name="c9_paired_sdpa_$mode"
  python -u -m research.visual_memory.c9_common3300 "${args[@]}" --teacher "$mode" --out-dir "$root/$name"
  if [[ "${SMOKE:-0}" != 1 ]]; then
    tar -czf "$root/$name.tar.gz" -C "$root" "$name/run.json" "$name"/video_{01..32}.npz
    sha256sum "$root/$name.tar.gz"
  fi
done
