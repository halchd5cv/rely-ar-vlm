#!/usr/bin/env bash
# Run 38: Frozen 3-round Latin-square interleaved timing on dev4_512f (12q)
# with collect_profile=False, warmup_items=1, deterministic FluxMem/VMC, and sdpa.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
STC_REPO="${STC_REPO:-/root/autodl-tmp/baselines_2026/STC}"
FLUXMEM_REPO="${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-/root/autodl-tmp/baselines_2026/VideoMemComp}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/interleaved_timing_dev4_run38}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
WARMUP_ITEMS="${WARMUP_ITEMS:-1}"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR/manifests" "$OUT_DIR/summary"

DEV4_512F="$OUT_DIR/manifests/dev4_512f.jsonl"
python -m research.visual_memory.calibrate_resource_protocol \
  --action prepare-manifest \
  --manifest "$MANIFEST_512F" \
  --out-manifest "$DEV4_512F"

run_cand() {
  local round_dir="$1"
  python -m research.visual_memory.eval_native_videos \
    --mode cloud --method StreamingZeroProbe --manifest "$DEV4_512F" --model-name "$MODEL_PATH" \
    --out-dir "$round_dir/candidate" --budget-ratio 0.125 --token-cap 1900 \
    --spatial-block-size 2 --merge-mode merge_only --merge-threshold 0.5 \
    --warmup-items "$WARMUP_ITEMS" --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
}

run_stc() {
  local round_dir="$1"
  python -m research.visual_memory.eval_stc \
    --mode cloud --method STC --manifest "$DEV4_512F" --model-name "$MODEL_PATH" --stc-repo "$STC_REPO" \
    --out-dir "$round_dir/stc" --budget-ratio 0.125 --token-cap 1900 \
    --cacher-strategy selective --cache-interval 2 --update-token-ratio 0.25 \
    --selector-metric cosine --prune-strategy gaussian --channel-keep-ratio 0.5 --encode-chunk-size 1 \
    --warmup-items "$WARMUP_ITEMS" --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
}

run_vmc() {
  local round_dir="$1"
  python -m research.visual_memory.eval_videomemcomp \
    --mode cloud --method VideoMemComp --manifest "$DEV4_512F" --model-name "$MODEL_PATH" \
    --videomemcomp-repo "$VIDEOMEMCOMP_REPO" --out-dir "$round_dir/vmc" --budget-ratio 0.125 \
    --drop-threshold 0.5 --in-frame-threshold 0.75 --kv-budget-per-layer 1750 --budget-strategy tri_hybrid \
    --warmup-items "$WARMUP_ITEMS" --deterministic --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
}

run_flux() {
  local round_dir="$1"
  python -m research.visual_memory.eval_fluxmem \
    --mode cloud --method FluxMem --manifest "$DEV4_512F" --model-name "$MODEL_PATH" \
    --fluxmem-repo "$FLUXMEM_REPO" --out-dir "$round_dir/flux" --budget-ratio 0.125 \
    --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32 \
    --seed 42 --reset-seed-per-item --fresh-algo-per-item \
    --warmup-items "$WARMUP_ITEMS" --deterministic --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
}

echo "=== [Run 38 Round 1/3] Order: Candidate -> STC -> VMC -> FluxMem ==="
run_cand "$OUT_DIR/r1"
run_stc "$OUT_DIR/r1"
run_vmc "$OUT_DIR/r1"
run_flux "$OUT_DIR/r1"

echo "=== [Run 38 Round 2/3] Order: FluxMem -> VMC -> STC -> Candidate ==="
run_flux "$OUT_DIR/r2"
run_vmc "$OUT_DIR/r2"
run_stc "$OUT_DIR/r2"
run_cand "$OUT_DIR/r2"

echo "=== [Run 38 Round 3/3] Order: STC -> FluxMem -> Candidate -> VMC ==="
run_stc "$OUT_DIR/r3"
run_flux "$OUT_DIR/r3"
run_cand "$OUT_DIR/r3"
run_vmc "$OUT_DIR/r3"

echo "=== [Run 38 Summary] Aggregating 3-round interleaved timing ==="
python -m research.visual_memory.summarize_interleaved_timing \
  --arm "Candidate=$OUT_DIR/r1/candidate/predictions.jsonl,$OUT_DIR/r2/candidate/predictions.jsonl,$OUT_DIR/r3/candidate/predictions.jsonl" \
  --arm "STC=$OUT_DIR/r1/stc/predictions.jsonl,$OUT_DIR/r2/stc/predictions.jsonl,$OUT_DIR/r3/stc/predictions.jsonl" \
  --arm "VideoMemComp=$OUT_DIR/r1/vmc/predictions.jsonl,$OUT_DIR/r2/vmc/predictions.jsonl,$OUT_DIR/r3/vmc/predictions.jsonl" \
  --arm "FluxMem=$OUT_DIR/r1/flux/predictions.jsonl,$OUT_DIR/r2/flux/predictions.jsonl,$OUT_DIR/r3/flux/predictions.jsonl" \
  --out-dir "$OUT_DIR/summary"

echo "=== [Run 38] Packaging archive ==="
cd "$(dirname "$OUT_DIR")"
tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
