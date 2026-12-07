#!/usr/bin/env bash
set -euo pipefail

# Stage 1 Diagnostics on 128f dev set:
#   1. buf_units-aware 2x2 decomposition + reverse-scan (triu) + merge spatial geometry
#   2. StreamingZeroProbe_spatial2x2_merge_only @ 128f 0.50 (~1,900 vis tokens)

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
FULL_128F_PRED="${FULL_128F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_128f/full_video_native/predictions.jsonl}"
STREAM_050_PRED="${STREAM_050_PRED:-$REPO_ROOT/research/results/baselines_2026/merge_ablation_128f/hard_drop_050/predictions.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/stage1_diagnostics_128f}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

cd "$REPO_ROOT"

echo "=== [Stage 1] 1/2 Running buf_units-aware 2x2 + triu + merge geometry (128f @ 0.25) ==="
python -m research.visual_memory.run_stage1_diagnostics \
  --mode cloud \
  --manifest "$MANIFEST_128F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR/diag_025" \
  --budget-ratio 0.25 \
  --spatial-block-size 2 \
  --merge-threshold 0.5 \
  --dtype "$DTYPE" \
  --attn-impl "$ATTN_IMPL"

echo "=== [Stage 1] Paired comparisons for diag_025 ==="
python -m research.visual_memory.compare_runs \
  --primary "$OUT_DIR/diag_025/rev_stream/predictions.jsonl:StreamingZeroProbe_revdedup@0.25" \
  --baselines "$OUT_DIR/diag_025/orig_stream/predictions.jsonl:StreamingZeroProbe@0.25" \
  --budget-ratio 0.25 \
  --out-json "$OUT_DIR/diag_025/paired_rev_vs_orig.json" \
  | tee "$OUT_DIR/diag_025/PAIRED_REV_VS_ORIG.md"

python -m research.visual_memory.compare_runs \
  --primary "$OUT_DIR/diag_025/c01_orig_q_sp_intra/predictions.jsonl:Stage1_c01_origQ_spIntra@0.25" \
  --baselines "$OUT_DIR/diag_025/c00_orig_q_orig_intra/predictions.jsonl:Stage1_c00_origQ_origIntra@0.25,$OUT_DIR/diag_025/c10_sp_q_orig_intra/predictions.jsonl:Stage1_c10_spQ_origIntra@0.25,$OUT_DIR/diag_025/c11_sp_q_sp_intra/predictions.jsonl:Stage1_c11_spQ_spIntra@0.25" \
  --budget-ratio 0.25 \
  --out-json "$OUT_DIR/diag_025/paired_2x2_cells.json" \
  | tee "$OUT_DIR/diag_025/PAIRED_2X2_CELLS.md"

echo "=== [Stage 1] 2/2 Running StreamingZeroProbe_spatial2x2_merge_only @ 128f 0.50 ==="
python -m research.visual_memory.eval_native_videos \
  --mode cloud \
  --method StreamingZeroProbe \
  --manifest "$MANIFEST_128F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR/spatial2x2_merge_only_050" \
  --budget-ratio 0.50 \
  --spatial-block-size 2 \
  --merge-mode merge_only \
  --merge-threshold 0.5 \
  --dtype "$DTYPE" \
  --attn-impl "$ATTN_IMPL"

BASE_050=""
[ -f "$STREAM_050_PRED" ] && BASE_050="$STREAM_050_PRED:StreamingZeroProbe@0.5"
if [ -f "$FULL_128F_PRED" ]; then
  [ -n "$BASE_050" ] && BASE_050="$BASE_050,$FULL_128F_PRED:FullVideoNative@0.25" || BASE_050="$FULL_128F_PRED:FullVideoNative@0.25"
fi
if [ -n "$BASE_050" ]; then
  python -m research.visual_memory.compare_runs \
    --primary "$OUT_DIR/spatial2x2_merge_only_050/predictions.jsonl:StreamingZeroProbe_spatial2x2_merge_only@0.5" \
    --baselines "$BASE_050" \
    --budget-ratio 0.50 \
    --out-json "$OUT_DIR/paired_spatial_merge_050.json" \
    | tee "$OUT_DIR/PAIRED_SPATIAL_MERGE_050.md"
fi

echo "=== [Stage 1] Packaging archive ==="
cd "$(dirname "$OUT_DIR")" && tar -czf stage1_diagnostics_128f.tar.gz "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/stage1_diagnostics_128f.tar.gz"
