#!/usr/bin/env bash
# Run 35 (post-Run-34 audit): Minimal root-cause diagnostics for FluxMem (#104)
# and Video-MemComp (#107) using serialized call bundles and stage-by-stage probes.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
FLUXMEM_REPO="${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-/root/autodl-tmp/baselines_2026/VideoMemComp}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/root_cause_diag_run35}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR/manifests"

echo "=== [Run 35 Diag] Preparing fixed dev4_512f manifest ==="
DEV4_512F="$OUT_DIR/manifests/dev4_512f.jsonl"
python -m research.visual_memory.calibrate_resource_protocol \
  --action prepare-manifest \
  --manifest "$MANIFEST_512F" \
  --out-manifest "$DEV4_512F"

echo "=== [Run 35 Diag] Running FluxMem (#104) & Video-MemComp (#107) root-cause diagnostics ==="
python -m research.visual_memory.diagnose_root_cause \
  --mode cloud \
  --manifest "$DEV4_512F" \
  --model-name "$MODEL_PATH" \
  --fluxmem-repo "$FLUXMEM_REPO" \
  --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
  --out-dir "$OUT_DIR" \
  --flux-question-id "883-1" \
  --vmc-question-ids "883-3,779-2" \
  --short-frames 2 \
  --medium-frames 4 \
  --pair-sim-threshold 0.32 \
  --drop-threshold 0.5 \
  --in-frame-threshold 0.75 \
  --kv-budget-per-layer 1750 \
  --budget-strategy tri_hybrid \
  --seed 42 \
  --dtype "$DTYPE" \
  --attn-impl "$ATTN_IMPL"

echo "=== [Run 35 Diag] Packaging lightweight report archive (excluding *.pt bundles) ==="
cd "$(dirname "$OUT_DIR")"
tar --exclude='bundles' -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
ls -lh "$OUT_DIR/bundles" || true
