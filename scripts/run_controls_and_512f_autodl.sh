#!/usr/bin/env bash
set -euo pipefail

# Minimal unified-version 128f control runs + retention traces + 512f same-`videos`
# controls on AutoDL (addressing Section 15 / Run 18 review items #71-#77).
#
# Toggle sections via environment variables:
#   RUN_128F_STC_CONTROLS=1     Unified-version STC 2x2 + PrunerOnly + retention traces
#   RUN_128F_VMC_CONTROLS=1     Unified-version VideoMemComp kv1000 & kv1950 (reusing Full)
#   RUN_128F_NATIVE_TRACES=1    eval_native_videos 128f runs with kept_per_tgrid traces
#   RUN_512F_NATIVE=1           512f same-`videos` Full / Uniform / Streaming (+ cap1900)

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
STC_REPO="${STC_REPO:-/root/autodl-tmp/baselines_2026/STC}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-/root/autodl-tmp/baselines_2026/VideoMemComp}"
MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
VIDEO_DIR="${VIDEO_DIR:-/root/autodl-tmp/datasets/videomme/data}"
PARQUET_PATH="${PARQUET_PATH:-/root/autodl-tmp/datasets/videomme/videomme/test-00000-of-00001.parquet}"
FRAMES_DIR="${FRAMES_DIR:-/root/autodl-tmp/datasets/videomme_frames}"

FULL_128F_PRED="${FULL_128F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_128f/full_video_native/predictions.jsonl}"
OUT_BASE_128F="${OUT_BASE_128F:-$REPO_ROOT/research/results/baselines_2026}"
OUT_512F="${OUT_512F:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_512f}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

RUN_128F_STC_CONTROLS="${RUN_128F_STC_CONTROLS:-1}"
RUN_128F_VMC_CONTROLS="${RUN_128F_VMC_CONTROLS:-1}"
RUN_128F_NATIVE_TRACES="${RUN_128F_NATIVE_TRACES:-1}"
RUN_512F_NATIVE="${RUN_512F_NATIVE:-1}"

cd "$REPO_ROOT"

ATTN_ARGS=()
if [ -n "$ATTN_IMPL" ]; then
  ATTN_ARGS=(--attn-impl "$ATTN_IMPL")
fi

# ---------------------------------------------------------------------------
# 1. Unified-version 128f STC 2x2 + PrunerOnly controls (#72, #76, traces)
# ---------------------------------------------------------------------------
if [ "$RUN_128F_STC_CONTROLS" = "1" ]; then
  echo "=== [1/4] 128f Unified-Version STC Controls (2x2 + PrunerOnly) ==="
  for CELL in \
    "STC:0.25:gaussian:stc_gaussian_025_long32_128f_v2" \
    "STC:0.50:gaussian:stc_gaussian_050_long32_128f_v2" \
    "STC:0.25:dual_anchor:stc_dual_anchor_025_long32_128f_v2" \
    "STC:0.50:dual_anchor:stc_dual_anchor_050_long32_128f_v2" \
    "STC_PrunerOnly:0.25:gaussian:stc_pruner_only_long32_128f_v2"
  do
    IFS=":" read -r M_NAME RATIO PRUNE OUT_NAME <<< "$CELL"
    echo "[STC] $M_NAME budget=$RATIO prune=$PRUNE -> $OUT_NAME"
    SKIP_FULL=1 \
    FULL_PRED_PATH="$FULL_128F_PRED" \
    METHOD="$M_NAME" \
    BUDGET_TAG="$RATIO" \
    BASELINE_BUDGET_TAG="0.25" \
    PRUNE_STRATEGY="$PRUNE" \
    MANIFEST="$MANIFEST_128F" \
    MODEL_PATH="$MODEL_PATH" \
    STC_REPO="$STC_REPO" \
    OUT_BASE="$OUT_BASE_128F/$OUT_NAME" \
    DTYPE="$DTYPE" \
    ATTN_IMPL="$ATTN_IMPL" \
    EXTRA_ARGS="$EXTRA_ARGS" \
    bash "$REPO_ROOT/scripts/run_stc_autodl.sh"
  done
fi

# ---------------------------------------------------------------------------
# 2. Unified-version 128f VideoMemComp kv1000 & kv1950 controls (#73, #74)
# ---------------------------------------------------------------------------
if [ "$RUN_128F_VMC_CONTROLS" = "1" ]; then
  echo "=== [2/4] 128f Unified-Version VideoMemComp Controls (kv1000, kv1950) ==="
  for VMC_CELL in \
    "1000:0.125:videomemcomp_long32_128f_kv1000_v2" \
    "1950:0.25:videomemcomp_long32_128f_kv1950_v2"
  do
    IFS=":" read -r KV_BUDGET B_TAG OUT_NAME <<< "$VMC_CELL"
    echo "[VMC] kv_budget=$KV_BUDGET tag=$B_TAG -> $OUT_NAME"
    SKIP_FULL=1 \
    FULL_PRED_PATH="$FULL_128F_PRED" \
    KV_BUDGET_PER_LAYER="$KV_BUDGET" \
    BUDGET_TAG="$B_TAG" \
    MANIFEST="$MANIFEST_128F" \
    MODEL_PATH="$MODEL_PATH" \
    VIDEOMEMCOMP_REPO="$VIDEOMEMCOMP_REPO" \
    OUT_BASE="$OUT_BASE_128F/$OUT_NAME" \
    DTYPE="$DTYPE" \
    ATTN_IMPL="$ATTN_IMPL" \
    EXTRA_ARGS="$EXTRA_ARGS" \
    bash "$REPO_ROOT/scripts/run_videomemcomp_autodl.sh"
  done
fi

# ---------------------------------------------------------------------------
# 3. 128f eval_native_videos runs with per-tgrid retention traces
# ---------------------------------------------------------------------------
if [ "$RUN_128F_NATIVE_TRACES" = "1" ]; then
  echo "=== [3/4] 128f eval_native_videos with kept_per_tgrid traces ==="
  TRACE_BASE="$OUT_BASE_128F/native_videos_long32_128f_v2"
  SKIP_FULL=1 \
  FULL_PRED_PATH="$FULL_128F_PRED" \
  MANIFEST="$MANIFEST_128F" \
  MODEL_PATH="$MODEL_PATH" \
  OUT_BASE="$TRACE_BASE" \
  DTYPE="$DTYPE" \
  ATTN_IMPL="$ATTN_IMPL" \
  EXTRA_ARGS="$EXTRA_ARGS" \
  bash "$REPO_ROOT/scripts/run_native_videos_autodl.sh"
fi

# ---------------------------------------------------------------------------
# 4. 512f same-`videos` controls (Full / Uniform / Streaming ratio & cap1900)
# ---------------------------------------------------------------------------
if [ "$RUN_512F_NATIVE" = "1" ]; then
  echo "=== [4/4] 512f Same-videos Controls ==="
  if [ ! -f "$MANIFEST_512F" ]; then
    if [ -d "$VIDEO_DIR" ]; then
      echo "[512f] Building 512f manifest via prepare_videomme -> $MANIFEST_512F"
      PQ_ARGS=()
      [ -f "$PARQUET_PATH" ] && PQ_ARGS=(--parquet "$PARQUET_PATH")
      python -m research.visual_memory.prepare_videomme \
        --video-dir "$VIDEO_DIR" \
        "${PQ_ARGS[@]}" \
        --include-manifest "$MANIFEST_128F" \
        --duration long \
        --num-frames 512 \
        --frame-size 280 \
        --frames-dir "$FRAMES_DIR" \
        --out-manifest "$MANIFEST_512F"
    else
      echo "[512f][error] MANIFEST_512F not found ($MANIFEST_512F) and VIDEO_DIR missing ($VIDEO_DIR)." >&2
      exit 1
    fi
  fi

  echo "[512f] Running FullVideoNative..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method FullVideoNative \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_512F/full_video_native" \
    --budget-ratio 0.25 \
    --dtype "$DTYPE" \
    "${ATTN_ARGS[@]}" \
    $EXTRA_ARGS

  for RATIO in 0.25 0.50; do
    TAG="${RATIO/./}"
    echo "[512f] Running UniformTemporalPruner @ $RATIO..."
    python -m research.visual_memory.eval_native_videos \
      --mode cloud \
      --method UniformTemporalPruner \
      --manifest "$MANIFEST_512F" \
      --model-name "$MODEL_PATH" \
      --out-dir "$OUT_512F/uniform_${TAG}" \
      --budget-ratio "$RATIO" \
      --dtype "$DTYPE" \
      "${ATTN_ARGS[@]}" \
      $EXTRA_ARGS

    echo "[512f] Running StreamingZeroProbe @ $RATIO..."
    python -m research.visual_memory.eval_native_videos \
      --mode cloud \
      --method StreamingZeroProbe \
      --manifest "$MANIFEST_512F" \
      --model-name "$MODEL_PATH" \
      --out-dir "$OUT_512F/streaming_${TAG}" \
      --budget-ratio "$RATIO" \
      --dtype "$DTYPE" \
      "${ATTN_ARGS[@]}" \
      $EXTRA_ARGS
  done

  echo "[512f] Running fixed-cap StreamingZeroProbe (--token-cap 1900) and Uniform (--token-cap 1900)..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method StreamingZeroProbe \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_512F/streaming_cap1900" \
    --budget-ratio 0.125 \
    --token-cap 1900 \
    --dtype "$DTYPE" \
    "${ATTN_ARGS[@]}" \
    $EXTRA_ARGS

  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method UniformTemporalPruner \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_512F/uniform_cap1900" \
    --budget-ratio 0.125 \
    --token-cap 1900 \
    --dtype "$DTYPE" \
    "${ATTN_ARGS[@]}" \
    $EXTRA_ARGS

  echo "[512f] Paired comparison @ 0.25, 0.50, cap1900..."
  python -m research.visual_memory.compare_runs \
    --primary "$OUT_512F/streaming_cap1900/predictions.jsonl:StreamingZeroProbe@0.125" \
    --baselines "$OUT_512F/full_video_native/predictions.jsonl:FullVideoNative@0.25,$OUT_512F/uniform_cap1900/predictions.jsonl:UniformTemporalPruner@0.125,$OUT_512F/streaming_025/predictions.jsonl:StreamingZeroProbe@0.25,$OUT_512F/streaming_050/predictions.jsonl:StreamingZeroProbe@0.50" \
    --budget-ratio 0.25 \
    --out-json "$OUT_512F/paired_comparison_512f.json" \
    | tee "$OUT_512F/PAIRED_COMPARISON_512F.md"
fi

echo "Done."
