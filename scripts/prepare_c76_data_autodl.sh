#!/usr/bin/env bash
set -euo pipefail
# C76 Phase 1: CPU-only LongVideoBench data preparation (NO GPU required!)
# Downloads only the stratified cohort (default 180 long videos, ~11.5 GiB),
# verifies exact LFS SHA-256 checksums, decodes 512 padded (280x168) frames,
# and freezes manifest.jsonl + manifest.sha256.
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

OUT_DIR="${LVB_DATA_DIR:-/root/autodl-tmp/datasets/c76_longvideobench_180}"
TARGET_VIDEOS="${TARGET_VIDEOS:-180}"
WORKERS="${WORKERS:-3}"
CLEANUP_FLAG=""
if [[ "${CLEANUP_VIDEOS:-1}" == "1" ]]; then
  CLEANUP_FLAG="--cleanup-videos"
fi
LOCAL_FLAG=""
if [[ -n "${LOCAL_LVB_DIR:-}" ]]; then
  LOCAL_FLAG="--local-lvb-dir $LOCAL_LVB_DIR"
fi
PLAN_FLAG=""
if [[ "${PLAN_ONLY:-0}" == "1" ]]; then
  PLAN_FLAG="--plan-only"
fi

mkdir -p "$OUT_DIR"
df -h "$OUT_DIR"
echo "C76 CPU DATA PREP: out=$OUT_DIR target=$TARGET_VIDEOS workers=$WORKERS hf=$HF_ENDPOINT"

# shellcheck disable=SC2086
python -u -B -m research.visual_memory.c76_data \
  --out-dir "$OUT_DIR" \
  --target-videos "$TARGET_VIDEOS" \
  --workers "$WORKERS" \
  $CLEANUP_FLAG $LOCAL_FLAG $PLAN_FLAG

if [[ -f "$OUT_DIR/manifest.sha256" ]]; then
  echo "MANIFEST_SHA256=$(cat "$OUT_DIR/manifest.sha256")"
  du -sh "$OUT_DIR"
fi
