#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
extra=()
tag=dev32
if [[ -n "${EXTERNAL_SHA256:-}" ]]; then
  : "${MANIFEST_512F:?provide the frozen external manifest}"
  extra+=(--external-sha256 "$EXTERNAL_SHA256")
  tag=external
fi
if [[ "${SMOKE:-0}" == "1" ]]; then
  tag="${tag}_smoke"
  extra+=(--max-videos 1)
fi
name="${RUN_NAME:-c11_c12_v2_${tag}_$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$name" =~ ^c11_c12_v2_[a-zA-Z0-9_]+$ && ! -e "$root/$name.tar.gz" ]] || exit 2
echo "RUN_NAME=$name"
python -u -m research.visual_memory.c12_paired_dev32 \
  --manifest "${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}" \
  --model-name "${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}" \
  --fluxmem-repo "${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}" \
  --out-dir "$root/$name" \
  "${extra[@]}"
tar -czf "$root/$name.tar.gz" -C "$root" "$name"
sha256sum "$root/$name.tar.gz"
