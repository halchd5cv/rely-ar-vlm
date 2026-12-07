#!/usr/bin/env bash
set -euo pipefail

# #81 Three-way single-factor dev-set ablation on same-`videos` StreamingZeroProbe:
#   1. hard_drop       (StreamingZeroProbe baseline)
#   2. merge_only      (intra-tgrid cosine centroid merge, no log(w) bias)
#   3. merge_with_logw (intra-tgrid merge + 4D SDPA approximate +log(w) bias)
#
# Fixed selector scores, kept indices, and per-question budgets across all 3 arms.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
FULL_128F_PRED="${FULL_128F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_128f/full_video_native/predictions.jsonl}"
FULL_512F_PRED="${FULL_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_512f/full_video_native/predictions.jsonl}"

# Write outputs outside the git repo by default so future `git pull` never hits untracked collisions.
OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/outputs}"
OUT_128F="${OUT_128F:-$OUT_ROOT/merge_ablation_128f}"
OUT_512F="${OUT_512F:-$OUT_ROOT/merge_ablation_512f}"

MERGE_THRESHOLD="${MERGE_THRESHOLD:-0.5}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
RUN_128F="${RUN_128F:-1}"
RUN_512F="${RUN_512F:-0}"

cd "$REPO_ROOT"

if [ "$RUN_128F" = "1" ]; then
  echo "=== [128f] 3-Way Single-Factor Merge Ablation (threshold=$MERGE_THRESHOLD, attn=$ATTN_IMPL) ==="
  for RATIO in 0.25 0.50; do
    TAG="${RATIO/./}"
    for MODE in hard_drop merge_only merge_with_logw; do
      echo "[128f] StreamingZeroProbe @ $RATIO | merge_mode=$MODE ..."
      python -m research.visual_memory.eval_native_videos \
        --mode cloud \
        --method StreamingZeroProbe \
        --manifest "$MANIFEST_128F" \
        --model-name "$MODEL_PATH" \
        --out-dir "$OUT_128F/${MODE}_${TAG}" \
        --budget-ratio "$RATIO" \
        --merge-mode "$MODE" \
        --merge-threshold "$MERGE_THRESHOLD" \
        --dtype "$DTYPE" \
        --attn-impl "$ATTN_IMPL"
    done

    BASE_LIST="$OUT_128F/hard_drop_${TAG}/predictions.jsonl:StreamingZeroProbe@$RATIO,$OUT_128F/merge_only_${TAG}/predictions.jsonl:StreamingZeroProbe_merge_only@$RATIO"
    [ -f "$FULL_128F_PRED" ] && BASE_LIST="$BASE_LIST,$FULL_128F_PRED:FullVideoNative@0.25"

    echo "[128f] Paired comparisons @ $RATIO (merge_with_logw vs merge_only & hard_drop)..."
    python -m research.visual_memory.compare_runs \
      --primary "$OUT_128F/merge_with_logw_${TAG}/predictions.jsonl:StreamingZeroProbe_merge_with_logw@$RATIO" \
      --baselines "$BASE_LIST" \
      --budget-ratio "$RATIO" \
      --out-json "$OUT_128F/paired_logw_vs_all_${TAG}.json" \
      | tee "$OUT_128F/PAIRED_LOGW_VS_ALL_${TAG}.md"

    echo "[128f] Paired comparison @ $RATIO (merge_only vs hard_drop)..."
    python -m research.visual_memory.compare_runs \
      --primary "$OUT_128F/merge_only_${TAG}/predictions.jsonl:StreamingZeroProbe_merge_only@$RATIO" \
      --baselines "$OUT_128F/hard_drop_${TAG}/predictions.jsonl:StreamingZeroProbe@$RATIO" \
      --budget-ratio "$RATIO" \
      --out-json "$OUT_128F/paired_merge_vs_hard_${TAG}.json" \
      | tee "$OUT_128F/PAIRED_MERGE_VS_HARD_${TAG}.md"
  done

  echo ""
  echo ">>> 128f ablation complete. Package for download:"
  echo "cd $(dirname "$OUT_128F") && tar -czf merge_ablation_128f.tar.gz $(basename "$OUT_128F")/"
fi

if [ "$RUN_512F" = "1" ]; then
  echo "=== [512f] 3-Way Single-Factor Merge Ablation (cap1900 & 0.25) ==="
  for MODE in hard_drop merge_only merge_with_logw; do
    echo "[512f] StreamingZeroProbe cap1900 | merge_mode=$MODE ..."
    python -m research.visual_memory.eval_native_videos \
      --mode cloud \
      --method StreamingZeroProbe \
      --manifest "$MANIFEST_512F" \
      --model-name "$MODEL_PATH" \
      --out-dir "$OUT_512F/${MODE}_cap1900" \
      --budget-ratio 0.125 \
      --token-cap 1900 \
      --merge-mode "$MODE" \
      --merge-threshold "$MERGE_THRESHOLD" \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"

    echo "[512f] StreamingZeroProbe @ 0.25 | merge_mode=$MODE ..."
    python -m research.visual_memory.eval_native_videos \
      --mode cloud \
      --method StreamingZeroProbe \
      --manifest "$MANIFEST_512F" \
      --model-name "$MODEL_PATH" \
      --out-dir "$OUT_512F/${MODE}_025" \
      --budget-ratio 0.25 \
      --merge-mode "$MODE" \
      --merge-threshold "$MERGE_THRESHOLD" \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"
  done

  for TAG_INFO in "cap1900:0.125" "025:0.25"; do
    IFS=":" read -r TAG RATIO <<< "$TAG_INFO"
    BASE_LIST="$OUT_512F/hard_drop_${TAG}/predictions.jsonl:StreamingZeroProbe@$RATIO,$OUT_512F/merge_only_${TAG}/predictions.jsonl:StreamingZeroProbe_merge_only@$RATIO"
    [ -f "$FULL_512F_PRED" ] && BASE_LIST="$BASE_LIST,$FULL_512F_PRED:FullVideoNative@0.25"
    python -m research.visual_memory.compare_runs \
      --primary "$OUT_512F/merge_with_logw_${TAG}/predictions.jsonl:StreamingZeroProbe_merge_with_logw@$RATIO" \
      --baselines "$BASE_LIST" \
      --budget-ratio "$RATIO" \
      --out-json "$OUT_512F/paired_logw_vs_all_${TAG}.json" \
      | tee "$OUT_512F/PAIRED_LOGW_VS_ALL_${TAG}.md"
  done

  echo ""
  echo ">>> 512f ablation complete. Package for download:"
  echo "cd $(dirname "$OUT_512F") && tar -czf merge_ablation_512f.tar.gz $(basename "$OUT_512F")/"
fi
