#!/usr/bin/env bash
set -euo pipefail

# Isolated-process AutoDL runner for StreamingZeroProbe and UniformTemporalPruner
# on the exact same native `videos` input path (~3,800 tokens @ 128f) used by
# FluxMem, VideoMemComp, and STC (#71).

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST="${MANIFEST:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
OUT_BASE="${OUT_BASE:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_128f}"

FULL_PRED_PATH="${FULL_PRED_PATH:-$REPO_ROOT/research/results/baselines_2026/fluxmem_long32_128f/full_video_native/predictions.jsonl}"
FLUXMEM_PRED="${FLUXMEM_PRED:-$REPO_ROOT/research/results/baselines_2026/fluxmem_long32_128f/fluxmem/predictions.jsonl}"
VMC_1950_PRED="${VMC_1950_PRED:-$REPO_ROOT/research/results/baselines_2026/videomemcomp_long32_128f_kv1950/videomemcomp/predictions.jsonl}"
VMC_1000_PRED="${VMC_1000_PRED:-$REPO_ROOT/research/results/baselines_2026/videomemcomp_long32_128f_kv1000/videomemcomp/predictions.jsonl}"
STC_025_PRED="${STC_025_PRED:-$REPO_ROOT/research/results/baselines_2026/stc_long32_128f/stc/predictions.jsonl}"
STC_050_PRED="${STC_050_PRED:-$REPO_ROOT/research/results/baselines_2026/stc_dual_anchor_050_long32_128f/stc/predictions.jsonl}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-}"
SKIP_FULL="${SKIP_FULL:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

cd "$REPO_ROOT"

ATTN_ARGS=()
if [ -n "$ATTN_IMPL" ]; then
  ATTN_ARGS=(--attn-impl "$ATTN_IMPL")
fi

if [ "$SKIP_FULL" = "1" ] && [ -f "$FULL_PRED_PATH" ]; then
  echo "[1/5] Reusing FullVideoNative at $FULL_PRED_PATH (SKIP_FULL=1)."
else
  echo "[1/5] Running FullVideoNative (isolated process)..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method FullVideoNative \
    --manifest "$MANIFEST" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_BASE/full_video_native" \
    --budget-ratio 0.25 \
    --dtype "$DTYPE" \
    "${ATTN_ARGS[@]}" \
    $EXTRA_ARGS
  FULL_PRED_PATH="$OUT_BASE/full_video_native/predictions.jsonl"
fi

for RATIO in 0.25 0.50; do
  TAG="${RATIO/./}"
  echo "[Run] UniformTemporalPruner @ $RATIO (~$(awk "BEGIN{printf \"%d\", 3800*$RATIO}") tokens)..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method UniformTemporalPruner \
    --manifest "$MANIFEST" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_BASE/uniform_${TAG}" \
    --budget-ratio "$RATIO" \
    --dtype "$DTYPE" \
    "${ATTN_ARGS[@]}" \
    $EXTRA_ARGS

  echo "[Run] StreamingZeroProbe @ $RATIO (~$(awk "BEGIN{printf \"%d\", 3800*$RATIO}") tokens)..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method StreamingZeroProbe \
    --manifest "$MANIFEST" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_BASE/streaming_${TAG}" \
    --budget-ratio "$RATIO" \
    --dtype "$DTYPE" \
    "${ATTN_ARGS[@]}" \
    $EXTRA_ARGS
done

echo "[Compare 0.25 (~950 tok)] StreamingZeroProbe @ 0.25 vs Uniform @ 0.25 & baselines..."
BASE_025="$FULL_PRED_PATH:FullVideoNative@0.25,$OUT_BASE/uniform_025/predictions.jsonl:UniformTemporalPruner@0.25"
[ -f "$VMC_1000_PRED" ] && BASE_025="$BASE_025,$VMC_1000_PRED:VideoMemComp@0.125"
[ -f "$STC_025_PRED" ] && BASE_025="$BASE_025,$STC_025_PRED:STC@0.25"
python -m research.visual_memory.compare_runs \
  --primary "$OUT_BASE/streaming_025/predictions.jsonl:StreamingZeroProbe@0.25" \
  --baselines "$BASE_025" \
  --budget-ratio 0.25 \
  --out-json "$OUT_BASE/paired_comparison_025.json" \
  | tee "$OUT_BASE/PAIRED_COMPARISON_025.md"

echo "[Compare 0.50 (~1900 tok)] StreamingZeroProbe @ 0.50 vs Uniform @ 0.50 & baselines..."
BASE_050="$FULL_PRED_PATH:FullVideoNative@0.25,$OUT_BASE/uniform_050/predictions.jsonl:UniformTemporalPruner@0.50"
[ -f "$FLUXMEM_PRED" ] && BASE_050="$BASE_050,$FLUXMEM_PRED:FluxMem@0.25"
[ -f "$VMC_1950_PRED" ] && BASE_050="$BASE_050,$VMC_1950_PRED:VideoMemComp@0.25"
[ -f "$STC_050_PRED" ] && BASE_050="$BASE_050,$STC_050_PRED:STC@0.50"
python -m research.visual_memory.compare_runs \
  --primary "$OUT_BASE/streaming_050/predictions.jsonl:StreamingZeroProbe@0.50" \
  --baselines "$BASE_050" \
  --budget-ratio 0.25 \
  --out-json "$OUT_BASE/paired_comparison_050.json" \
  | tee "$OUT_BASE/PAIRED_COMPARISON_050.md"
