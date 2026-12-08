#!/usr/bin/env bash
# Run 36: Deterministic strict-gate verification on dev4_512f (12 questions)
# for FluxMem (--deterministic) and Video-MemComp (--deterministic), recording
# the exact summarize_profile --strict-gate command, exit code, and PASS/FAIL artifact.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
FLUXMEM_REPO="${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-/root/autodl-tmp/baselines_2026/VideoMemComp}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/deterministic_gate_dev4_run36}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR/manifests" "$OUT_DIR/gate_summary"

echo "=== [Run 36 Gate] Preparing fixed dev4_512f manifest ==="
DEV4_512F="$OUT_DIR/manifests/dev4_512f.jsonl"
python -m research.visual_memory.calibrate_resource_protocol \
  --action prepare-manifest \
  --manifest "$MANIFEST_512F" \
  --out-manifest "$DEV4_512F"

FLUX_COMMON=(
  --mode cloud --method FluxMem --manifest "$DEV4_512F" --model-name "$MODEL_PATH"
  --fluxmem-repo "$FLUXMEM_REPO" --budget-ratio 0.125
  --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32
  --seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 1
  --record-diag-hashes --deterministic --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
)

echo "=== [Run 36 1/4] FluxMem deterministic r1 (no_prof) ==="
python -m research.visual_memory.eval_fluxmem "${FLUX_COMMON[@]}" \
  --out-dir "$OUT_DIR/flux_det_r1_noprof"

echo "=== [Run 36 2/4] FluxMem deterministic r2 (collect_profile) ==="
python -m research.visual_memory.eval_fluxmem "${FLUX_COMMON[@]}" \
  --collect-profile --out-dir "$OUT_DIR/flux_det_r2_prof"

VMC_COMMON=(
  --mode cloud --method VideoMemComp --manifest "$DEV4_512F" --model-name "$MODEL_PATH"
  --videomemcomp-repo "$VIDEOMEMCOMP_REPO" --budget-ratio 0.125
  --drop-threshold 0.5 --in-frame-threshold 0.75 --kv-budget-per-layer 1750 --budget-strategy tri_hybrid
  --warmup-items 1 --deterministic --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
)

echo "=== [Run 36 3/4] VideoMemComp deterministic (no_prof) ==="
python -m research.visual_memory.eval_videomemcomp "${VMC_COMMON[@]}" \
  --out-dir "$OUT_DIR/vmc_det_noprof"

echo "=== [Run 36 4/4] VideoMemComp deterministic (collect_profile) ==="
python -m research.visual_memory.eval_videomemcomp "${VMC_COMMON[@]}" \
  --collect-profile --out-dir "$OUT_DIR/vmc_det_prof"

echo "=== [Run 36 Gate] Running strict-gate verification (FluxMem & VMC) ==="
GATE_CMD=(
  python -m research.visual_memory.summarize_profile
  --arm "FluxMem=$OUT_DIR/flux_det_r2_prof/predictions.jsonl"
  --ref "FluxMem=$OUT_DIR/flux_det_r1_noprof/predictions.jsonl"
  --arm "VideoMemComp=$OUT_DIR/vmc_det_prof/predictions.jsonl"
  --ref "VideoMemComp=$OUT_DIR/vmc_det_noprof/predictions.jsonl"
  --require-refs
  --strict-gate
  --max-pred-flips 0
  --max-logit-diff 0.0
  --out-dir "$OUT_DIR/gate_summary"
)

set +e
"${GATE_CMD[@]}"
GATE_RC=$?
set -e

{
  echo "CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WORKSPACE_CONFIG"
  printf "COMMAND:"
  printf " %q" "${GATE_CMD[@]}"
  printf "\nEXIT_CODE=%d\n" "$GATE_RC"
} > "$OUT_DIR/gate_summary/gate_invocation.txt"
cat "$OUT_DIR/gate_summary/gate_invocation.txt"

echo "=== [Run 36 Gate] Packaging archive ==="
cd "$(dirname "$OUT_DIR")"
tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"

exit "$GATE_RC"
