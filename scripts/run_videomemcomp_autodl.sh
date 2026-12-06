#!/usr/bin/env bash
set -euo pipefail

# Isolated-process AutoDL runner for Video-MemComp (ACM MM 2026) vs same-path
# FullVideoNative, Run 15 FluxMem (CVPR 2026), and archived StreamingZeroProbe on Video-MME.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-/root/autodl-tmp/baselines_2026/VideoMemComp}"
VIDEOMEMCOMP_COMMIT="${VIDEOMEMCOMP_COMMIT:-754fcc407bfe1a641970e687719af4d067f272ed}"
MANIFEST="${MANIFEST:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
PROBE1_ARCHIVE="${PROBE1_ARCHIVE:-$REPO_ROOT/research/results/visual_memory_pilot_archive/probe1_predictions-vm_unseen_long32_128f_v3.jsonl}"
FLUXMEM_PRED="${FLUXMEM_PRED:-$REPO_ROOT/research/results/baselines_2026/fluxmem_long32_128f/fluxmem/predictions.jsonl}"
OUT_BASE="${OUT_BASE:-$REPO_ROOT/research/results/baselines_2026/videomemcomp_long32_128f}"

DROP_THRESHOLD="${DROP_THRESHOLD:-0.5}"
IN_FRAME_THRESHOLD="${IN_FRAME_THRESHOLD:-0.75}"
KV_BUDGET_PER_LAYER="${KV_BUDGET_PER_LAYER:-6000}"
BUDGET_STRATEGY="${BUDGET_STRATEGY:-tri_hybrid}"
BUDGET_TAG="${BUDGET_TAG:-0.25}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
SKIP_FULL="${SKIP_FULL:-0}"
FULL_PRED_PATH="${FULL_PRED_PATH:-$OUT_BASE/full_video_native/predictions.jsonl}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

cd "$REPO_ROOT"

if [ ! -d "$VIDEOMEMCOMP_REPO/.git" ]; then
  echo "[1/4] Cloning hhnk666/VideoMemComp (commit $VIDEOMEMCOMP_COMMIT) -> $VIDEOMEMCOMP_REPO"
  mkdir -p "$(dirname "$VIDEOMEMCOMP_REPO")"
  git clone https://github.com/hhnk666/VideoMemComp.git "$VIDEOMEMCOMP_REPO"
  git -C "$VIDEOMEMCOMP_REPO" checkout "$VIDEOMEMCOMP_COMMIT"
else
  echo "[1/4] Found existing VideoMemComp repo at $VIDEOMEMCOMP_REPO ($(git -C "$VIDEOMEMCOMP_REPO" rev-parse --short HEAD))"
fi

if [ "$SKIP_FULL" = "1" ] && [ -f "$FULL_PRED_PATH" ]; then
  echo "[2/4] Reusing existing FullVideoNative predictions at $FULL_PRED_PATH (SKIP_FULL=1)."
else
  echo "[2/4] Running FullVideoNative (isolated process, attn=$ATTN_IMPL)..."
  python -m research.visual_memory.eval_videomemcomp \
    --mode cloud \
    --method FullVideoNative \
    --manifest "$MANIFEST" \
    --model-name "$MODEL_PATH" \
    --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
    --out-dir "$OUT_BASE/full_video_native" \
    --budget-ratio "$BUDGET_TAG" \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL" \
    $EXTRA_ARGS
  FULL_PRED_PATH="$OUT_BASE/full_video_native/predictions.jsonl"
fi

echo "[3/4] Running VideoMemComp (isolated process, drop=$DROP_THRESHOLD, merge=$IN_FRAME_THRESHOLD, kv_budget=$KV_BUDGET_PER_LAYER, strategy=$BUDGET_STRATEGY)..."
python -m research.visual_memory.eval_videomemcomp \
  --mode cloud \
  --method VideoMemComp \
  --manifest "$MANIFEST" \
  --model-name "$MODEL_PATH" \
  --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
  --out-dir "$OUT_BASE/videomemcomp" \
  --budget-ratio "$BUDGET_TAG" \
  --drop-threshold "$DROP_THRESHOLD" \
  --in-frame-threshold "$IN_FRAME_THRESHOLD" \
  --kv-budget-per-layer "$KV_BUDGET_PER_LAYER" \
  --budget-strategy "$BUDGET_STRATEGY" \
  --dtype "$DTYPE" \
  --attn-impl "$ATTN_IMPL" \
  $EXTRA_ARGS

echo "[4/4] Running paired statistical comparison (video-clustered Bootstrap + Permutation + McNemar)..."
BASELINES_SPEC="$FULL_PRED_PATH:FullVideoNative"
if [ -f "$FLUXMEM_PRED" ]; then
  BASELINES_SPEC="$BASELINES_SPEC,$FLUXMEM_PRED:FluxMem"
fi
if [ -f "$PROBE1_ARCHIVE" ]; then
  BASELINES_SPEC="$BASELINES_SPEC,$PROBE1_ARCHIVE:StreamingZeroProbe,$PROBE1_ARCHIVE:UniformTemporalPruner,$PROBE1_ARCHIVE:FastV"
fi

python -m research.visual_memory.compare_runs \
  --primary "$OUT_BASE/videomemcomp/predictions.jsonl:VideoMemComp" \
  --baselines "$BASELINES_SPEC" \
  --budget-ratio "$BUDGET_TAG" \
  --out-json "$OUT_BASE/paired_comparison.json" \
  | tee "$OUT_BASE/PAIRED_COMPARISON.md"
