#!/usr/bin/env bash
set -euo pipefail

# Run 128f spatial token inspection + evidence restoration intervention
# + fixed-prune-index STC cache-off check on AutoDL (#78-#81).

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST="${MANIFEST:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
ANNOTATIONS="${ANNOTATIONS:-$REPO_ROOT/research/results/baselines_2026/failure_diagnosis_128f/disagreement_cases.jsonl}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/research/results/baselines_2026/evidence_restoration_128f_v2}"

QIDS="${QIDS:-850-1,845-3,856-1,850-3,646-2,621-2,857-1}"
METHODS="${METHODS:-StreamingZeroProbe@0.25,StreamingZeroProbe@0.50,STC@0.25,STC_PrunerOnly@0.25}"
SEEDS="${SEEDS:-42,101,202,303,404}"
DRIFT_CHECK_REPEATS="${DRIFT_CHECK_REPEATS:-0}"
MAX_OVERLAY_FRAMES="${MAX_OVERLAY_FRAMES:-4}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

cd "$REPO_ROOT"

# Example #85 repeatability check on 850-1:
#   DRIFT_CHECK_REPEATS=3 QIDS=850-1 OUT_DIR=.../drift_check_850_1 bash scripts/run_evidence_restoration_autodl.sh

python -m research.visual_memory.run_evidence_restoration \
  --mode cloud \
  --manifest "$MANIFEST" \
  --annotations "$ANNOTATIONS" \
  --model-name "$MODEL_PATH" \
  --qids "$QIDS" \
  --methods "$METHODS" \
  --seeds "$SEEDS" \
  --drift-check-repeats "$DRIFT_CHECK_REPEATS" \
  --max-overlay-frames "$MAX_OVERLAY_FRAMES" \
  --dtype "$DTYPE" \
  --attn-impl "$ATTN_IMPL" \
  --out-dir "$OUT_DIR"
