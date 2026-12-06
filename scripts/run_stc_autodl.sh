#!/usr/bin/env bash
set -euo pipefail

# Isolated-process AutoDL runner for STC (CVPR 2026) vs same-path FullVideoNative,
# Run 15 FluxMem (CVPR 2026), Run 16 VideoMemComp (ACM MM 2026), and archived
# StreamingZeroProbe on Video-MME.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
STC_REPO="${STC_REPO:-/root/autodl-tmp/baselines_2026/STC}"
STC_COMMIT="${STC_COMMIT:-cf53f781d8740df5c07d7924756acc429641ffd0}"
MANIFEST="${MANIFEST:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
PROBE1_ARCHIVE="${PROBE1_ARCHIVE:-$REPO_ROOT/research/results/visual_memory_pilot_archive/probe1_predictions-vm_unseen_long32_128f_v3.jsonl}"
FLUXMEM_PRED="${FLUXMEM_PRED:-$REPO_ROOT/research/results/baselines_2026/fluxmem_long32_128f/fluxmem/predictions.jsonl}"
VIDEOMEMCOMP_PRED="${VIDEOMEMCOMP_PRED:-$REPO_ROOT/research/results/baselines_2026/videomemcomp_long32_128f_kv1950/videomemcomp/predictions.jsonl}"
OUT_BASE="${OUT_BASE:-$REPO_ROOT/research/results/baselines_2026/stc_long32_128f}"

METHOD="${METHOD:-STC}"
BUDGET_TAG="${BUDGET_TAG:-0.25}"
BASELINE_BUDGET_TAG="${BASELINE_BUDGET_TAG:-0.25}"
TOKENS_PER_FRAME="${TOKENS_PER_FRAME:-}"
CACHER_STRATEGY="${CACHER_STRATEGY:-selective}"
CACHE_INTERVAL="${CACHE_INTERVAL:-2}"
UPDATE_TOKEN_RATIO="${UPDATE_TOKEN_RATIO:-0.25}"
SELECTOR_METRIC="${SELECTOR_METRIC:-cosine}"
PRUNE_STRATEGY="${PRUNE_STRATEGY:-gaussian}"
CHANNEL_KEEP_RATIO="${CHANNEL_KEEP_RATIO:-0.5}"
SPATIAL_TEMPORAL_ALPHA="${SPATIAL_TEMPORAL_ALPHA:-0.5}"
ENCODE_CHUNK_SIZE="${ENCODE_CHUNK_SIZE:-1}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-}"
SKIP_FULL="${SKIP_FULL:-0}"
FULL_PRED_PATH="${FULL_PRED_PATH:-$OUT_BASE/full_video_native/predictions.jsonl}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

cd "$REPO_ROOT"

if [ ! -d "$STC_REPO/.git" ]; then
  echo "[1/4] Cloning lern-to-write/STC (commit $STC_COMMIT) -> $STC_REPO"
  mkdir -p "$(dirname "$STC_REPO")"
  git clone https://github.com/lern-to-write/STC.git "$STC_REPO"
  git -C "$STC_REPO" checkout "$STC_COMMIT"
else
  echo "[1/4] Found existing STC repo at $STC_REPO ($(git -C "$STC_REPO" rev-parse --short HEAD))"
fi

ATTN_ARGS=()
if [ -n "$ATTN_IMPL" ]; then
  ATTN_ARGS=(--attn-impl "$ATTN_IMPL")
fi

TPF_ARGS=()
if [ -n "$TOKENS_PER_FRAME" ]; then
  TPF_ARGS=(--tokens-per-frame "$TOKENS_PER_FRAME")
fi

if [ "$SKIP_FULL" = "1" ] && [ -f "$FULL_PRED_PATH" ]; then
  echo "[2/4] Reusing existing FullVideoNative predictions at $FULL_PRED_PATH (SKIP_FULL=1)."
else
  echo "[2/4] Running FullVideoNative (isolated process)..."
  python -m research.visual_memory.eval_stc \
    --mode cloud \
    --method FullVideoNative \
    --manifest "$MANIFEST" \
    --model-name "$MODEL_PATH" \
    --stc-repo "$STC_REPO" \
    --out-dir "$OUT_BASE/full_video_native" \
    --budget-ratio "$BUDGET_TAG" \
    --dtype "$DTYPE" \
    "${ATTN_ARGS[@]}" \
    $EXTRA_ARGS
  FULL_PRED_PATH="$OUT_BASE/full_video_native/predictions.jsonl"
fi

echo "[3/4] Running $METHOD (isolated process, cacher=$CACHER_STRATEGY, interval=$CACHE_INTERVAL, update_ratio=$UPDATE_TOKEN_RATIO, prune=$PRUNE_STRATEGY, budget=$BUDGET_TAG)..."
python -m research.visual_memory.eval_stc \
  --mode cloud \
  --method "$METHOD" \
  --manifest "$MANIFEST" \
  --model-name "$MODEL_PATH" \
  --stc-repo "$STC_REPO" \
  --out-dir "$OUT_BASE/stc" \
  --budget-ratio "$BUDGET_TAG" \
  "${TPF_ARGS[@]}" \
  --cacher-strategy "$CACHER_STRATEGY" \
  --cache-interval "$CACHE_INTERVAL" \
  --update-token-ratio "$UPDATE_TOKEN_RATIO" \
  --selector-metric "$SELECTOR_METRIC" \
  --prune-strategy "$PRUNE_STRATEGY" \
  --channel-keep-ratio "$CHANNEL_KEEP_RATIO" \
  --spatial-temporal-alpha "$SPATIAL_TEMPORAL_ALPHA" \
  --encode-chunk-size "$ENCODE_CHUNK_SIZE" \
  --dtype "$DTYPE" \
  "${ATTN_ARGS[@]}" \
  $EXTRA_ARGS

echo "[4/4] Running paired statistical comparison (video-clustered Bootstrap + Permutation + McNemar)..."
BASELINES_SPEC="$FULL_PRED_PATH:FullVideoNative"
if [ -f "$FLUXMEM_PRED" ]; then
  BASELINES_SPEC="$BASELINES_SPEC,$FLUXMEM_PRED:FluxMem"
fi
if [ -f "$VIDEOMEMCOMP_PRED" ]; then
  BASELINES_SPEC="$BASELINES_SPEC,$VIDEOMEMCOMP_PRED:VideoMemComp"
fi
if [ -f "$PROBE1_ARCHIVE" ]; then
  BASELINES_SPEC="$BASELINES_SPEC,$PROBE1_ARCHIVE:StreamingZeroProbe,$PROBE1_ARCHIVE:UniformTemporalPruner,$PROBE1_ARCHIVE:FastV"
fi

python -m research.visual_memory.compare_runs \
  --primary "$OUT_BASE/stc/predictions.jsonl:$METHOD@$BUDGET_TAG" \
  --baselines "$BASELINES_SPEC" \
  --budget-ratio "$BASELINE_BUDGET_TAG" \
  --out-json "$OUT_BASE/paired_comparison.json" \
  | tee "$OUT_BASE/PAIRED_COMPARISON.md"
