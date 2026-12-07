#!/usr/bin/env bash
set -euo pipefail

# Step 2A / Step 3: Single-variable intra-grid spatial coverage ablation on native `videos`:
#   1. StreamingZeroProbe           (spatial_block_size=0, merge_mode=hard_drop)
#   2. StreamingZeroProbe_spatial2x2 (spatial_block_size=2, merge_mode=hard_drop)
#   3. UniformTemporalPruner        (merge_mode=hard_drop)
#
# Fixed per-question budget, prompt, dtype, and attention backend; merge disabled.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
FULL_128F_PRED="${FULL_128F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_128f/full_video_native/predictions.jsonl}"
FULL_512F_PRED="${FULL_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_512f/full_video_native/predictions.jsonl}"

# Write outputs outside the git repo by default so future `git pull` never hits untracked collisions.
OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/outputs}"
OUT_128F="${OUT_128F:-$OUT_ROOT/spatial_selector_128f_025}"
OUT_512F="${OUT_512F:-$OUT_ROOT/spatial_selector_512f_cap1900}"

SPATIAL_BLOCK_SIZE="${SPATIAL_BLOCK_SIZE:-2}"
SP_TAG="spatial${SPATIAL_BLOCK_SIZE}x${SPATIAL_BLOCK_SIZE}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
RUN_128F="${RUN_128F:-1}"
RUN_512F="${RUN_512F:-0}"

cd "$REPO_ROOT"

if [ "$RUN_128F" = "1" ]; then
  echo "=== [128f @ 0.25] Step 2A Spatial Coverage Selector Ablation (block=${SPATIAL_BLOCK_SIZE}x${SPATIAL_BLOCK_SIZE}, attn=$ATTN_IMPL) ==="

  echo "[128f] 1/3 StreamingZeroProbe baseline (spatial_block_size=0)..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method StreamingZeroProbe \
    --manifest "$MANIFEST_128F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_128F/baseline_025" \
    --budget-ratio 0.25 \
    --merge-mode hard_drop \
    --spatial-block-size 0 \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"

  echo "[128f] 2/3 StreamingZeroProbe_${SP_TAG} (spatial_block_size=${SPATIAL_BLOCK_SIZE})..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method StreamingZeroProbe \
    --manifest "$MANIFEST_128F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_128F/${SP_TAG}_025" \
    --budget-ratio 0.25 \
    --merge-mode hard_drop \
    --spatial-block-size "$SPATIAL_BLOCK_SIZE" \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"

  echo "[128f] 3/3 UniformTemporalPruner @ 0.25..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method UniformTemporalPruner \
    --manifest "$MANIFEST_128F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_128F/uniform_025" \
    --budget-ratio 0.25 \
    --merge-mode hard_drop \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"

  BASE_LIST="$OUT_128F/baseline_025/predictions.jsonl:StreamingZeroProbe@0.25,$OUT_128F/uniform_025/predictions.jsonl:UniformTemporalPruner@0.25"
  [ -f "$FULL_128F_PRED" ] && BASE_LIST="$BASE_LIST,$FULL_128F_PRED:FullVideoNative@0.25"

  echo "[128f] Paired comparisons (StreamingZeroProbe_${SP_TAG} vs baseline, Uniform, Full)..."
  python -m research.visual_memory.compare_runs \
    --primary "$OUT_128F/${SP_TAG}_025/predictions.jsonl:StreamingZeroProbe_${SP_TAG}@0.25" \
    --baselines "$BASE_LIST" \
    --budget-ratio 0.25 \
    --out-json "$OUT_128F/paired_spatial_vs_all_025.json" \
    | tee "$OUT_128F/PAIRED_SPATIAL_VS_ALL_025.md"

  echo ""
  echo ">>> 128f Step 2A complete. Packaging archive..."
  cd "$(dirname "$OUT_128F")" && tar -czf spatial_selector_128f_025.tar.gz "$(basename "$OUT_128F")/"
  ls -lh "$(dirname "$OUT_128F")/spatial_selector_128f_025.tar.gz"
  cd "$REPO_ROOT"
fi

if [ "$RUN_512F" = "1" ]; then
  echo "=== [512f cap1900] Step 3 Length Migration (block=${SPATIAL_BLOCK_SIZE}x${SPATIAL_BLOCK_SIZE}, attn=$ATTN_IMPL) ==="

  echo "[512f] 1/3 StreamingZeroProbe cap1900 (spatial_block_size=0)..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method StreamingZeroProbe \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_512F/baseline_cap1900" \
    --budget-ratio 0.125 \
    --token-cap 1900 \
    --merge-mode hard_drop \
    --spatial-block-size 0 \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"

  echo "[512f] 2/3 StreamingZeroProbe_${SP_TAG} cap1900 (spatial_block_size=${SPATIAL_BLOCK_SIZE})..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method StreamingZeroProbe \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_512F/${SP_TAG}_cap1900" \
    --budget-ratio 0.125 \
    --token-cap 1900 \
    --merge-mode hard_drop \
    --spatial-block-size "$SPATIAL_BLOCK_SIZE" \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"

  echo "[512f] 3/3 UniformTemporalPruner cap1900..."
  python -m research.visual_memory.eval_native_videos \
    --mode cloud \
    --method UniformTemporalPruner \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --out-dir "$OUT_512F/uniform_cap1900" \
    --budget-ratio 0.125 \
    --token-cap 1900 \
    --merge-mode hard_drop \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"

  BASE_LIST="$OUT_512F/baseline_cap1900/predictions.jsonl:StreamingZeroProbe@0.125,$OUT_512F/uniform_cap1900/predictions.jsonl:UniformTemporalPruner@0.125"
  [ -f "$FULL_512F_PRED" ] && BASE_LIST="$BASE_LIST,$FULL_512F_PRED:FullVideoNative@0.25"

  echo "[512f] Paired comparisons (StreamingZeroProbe_${SP_TAG} vs baseline, Uniform, Full)..."
  python -m research.visual_memory.compare_runs \
    --primary "$OUT_512F/${SP_TAG}_cap1900/predictions.jsonl:StreamingZeroProbe_${SP_TAG}@0.125" \
    --baselines "$BASE_LIST" \
    --budget-ratio 0.125 \
    --out-json "$OUT_512F/paired_spatial_vs_all_cap1900.json" \
    | tee "$OUT_512F/PAIRED_SPATIAL_VS_ALL_cap1900.md"

  echo ""
  echo ">>> 512f Step 3 complete. Packaging archive..."
  cd "$(dirname "$OUT_512F")" && tar -czf spatial_selector_512f_cap1900.tar.gz "$(basename "$OUT_512F")/"
  ls -lh "$(dirname "$OUT_512F")/spatial_selector_512f_cap1900.tar.gz"
fi
