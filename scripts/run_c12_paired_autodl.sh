#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
extra=()
if [[ "${SMOKE:-0}" == "1" ]]; then
  name="c12_paired_smoke_$(date -u +%Y%m%dT%H%M%SZ)"
  extra+=(--max-videos 1)
else
  name="c12_paired_dev32_$(date -u +%Y%m%dT%H%M%SZ)"
fi
python -u -m research.visual_memory.c12_paired_dev32 \
  --manifest "${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}" \
  --model-name "${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}" \
  --fluxmem-repo "${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}" \
  --out-dir "$root/$name" \
  "${extra[@]}"
tar -czf "$root/$name.tar.gz" -C "$root" "$name"
sha256sum "$root/$name.tar.gz"
