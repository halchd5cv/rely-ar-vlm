#!/usr/bin/env bash
# Run 41: Experiments E2-E4 causal flip interventions on the 18 dev videos / 25 flip questions
# identified by Experiment E1 (zero Run 39 blind videos touched).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
SUBSET_JSON="${SUBSET_JSON:-$REPO_DIR/research/results/baselines_2026/dev32_compression_flips_e1/e2_e4_diagnostic_subset.json}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/e2_e4_flip_interventions_run41}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR"

echo "=== [Run 41] Running E2-E4 causal flip interventions (18 videos / 25 flip questions) ==="
python -m research.visual_memory.eval_flip_interventions \
  --mode cloud \
  --subset-json "$SUBSET_JSON" \
  --manifest "$MANIFEST_512F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR" \
  --experiments e2 e3 e4 \
  --dtype "$DTYPE" \
  --attn-impl "$ATTN_IMPL"

echo "=== [Run 41] Packaging archive ==="
cd "$(dirname "$OUT_DIR")"
tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
