#!/usr/bin/env bash
set -euo pipefail

# Isolated-process AutoDL runner for FluxMem (CVPR 2026) vs same-path FullVideoNative
# and our archived StreamingZeroProbe on Video-MME.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
FLUXMEM_REPO="${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}"
MANIFEST="${MANIFEST:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
PROBE1_ARCHIVE="${PROBE1_ARCHIVE:-$REPO_ROOT/research/results/visual_memory_pilot_archive/probe1_predictions-vm_unseen_long32_128f_v3.jsonl}"
OUT_BASE="${OUT_BASE:-$REPO_ROOT/research/results/baselines_2026/fluxmem_long32_128f}"

SHORT_FRAMES="${SHORT_FRAMES:-8}"
MEDIUM_FRAMES="${MEDIUM_FRAMES:-32}"
BUDGET_TAG="${BUDGET_TAG:-0.25}"
DTYPE="${DTYPE:-bfloat16}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

cd "$REPO_ROOT"

if [ ! -d "$FLUXMEM_REPO/.git" ]; then
  echo "[1/4] Cloning ShareLab-SII/FluxMem -> $FLUXMEM_REPO"
  mkdir -p "$(dirname "$FLUXMEM_REPO")"
  git clone https://github.com/ShareLab-SII/FluxMem.git "$FLUXMEM_REPO"
else
  echo "[1/4] Found existing FluxMem repo at $FLUXMEM_REPO ($(git -C "$FLUXMEM_REPO" rev-parse --short HEAD))"
fi

echo "[2/4] Running FullVideoNative (isolated process, use_fluxmem=False)..."
python -m research.visual_memory.eval_fluxmem \
  --mode cloud \
  --method FullVideoNative \
  --manifest "$MANIFEST" \
  --model-name "$MODEL_PATH" \
  --fluxmem-repo "$FLUXMEM_REPO" \
  --out-dir "$OUT_BASE/full_video_native" \
  --budget-ratio "$BUDGET_TAG" \
  --short-frames "$SHORT_FRAMES" \
  --medium-frames "$MEDIUM_FRAMES" \
  --dtype "$DTYPE" \
  $EXTRA_ARGS

echo "[3/4] Running FluxMem (isolated process, use_fluxmem=True, short=$SHORT_FRAMES, medium=$MEDIUM_FRAMES)..."
python -m research.visual_memory.eval_fluxmem \
  --mode cloud \
  --method FluxMem \
  --manifest "$MANIFEST" \
  --model-name "$MODEL_PATH" \
  --fluxmem-repo "$FLUXMEM_REPO" \
  --out-dir "$OUT_BASE/fluxmem" \
  --budget-ratio "$BUDGET_TAG" \
  --short-frames "$SHORT_FRAMES" \
  --medium-frames "$MEDIUM_FRAMES" \
  --dtype "$DTYPE" \
  $EXTRA_ARGS

echo "[4/4] Running paired statistical comparison (video-clustered Bootstrap + Permutation + McNemar)..."
BASELINES_SPEC="$OUT_BASE/full_video_native/predictions.jsonl:FullVideoNative"
if [ -f "$PROBE1_ARCHIVE" ]; then
  BASELINES_SPEC="$BASELINES_SPEC,$PROBE1_ARCHIVE:StreamingZeroProbe,$PROBE1_ARCHIVE:UniformTemporalPruner,$PROBE1_ARCHIVE:FastV"
fi

python -m research.visual_memory.compare_runs \
  --primary "$OUT_BASE/fluxmem/predictions.jsonl:FluxMem" \
  --baselines "$BASELINES_SPEC" \
  --budget-ratio "$BUDGET_TAG" \
  --out-json "$OUT_BASE/paired_comparison.json" \
  | tee "$OUT_BASE/PAIRED_COMPARISON.md"
