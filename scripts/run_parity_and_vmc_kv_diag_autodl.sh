#!/usr/bin/env bash
# Step 2 (post-Run-33 audit): Controlled parity diagnostics for FluxMem (#104)
# and VMC profile-toggle + explicit proxy/rebuild KV storage measurement (#105).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-/root/autodl-tmp/baselines_2026/VideoMemComp}"
FLUXMEM_REPO="${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/parity_and_vmc_kv_diag_dev4}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

REF_VMC="${REF_VMC:-$REPO_DIR/research/results/baselines_2026/matched_512f_vmc1750_and_cal/videomemcomp_512f_kv1750/predictions.jsonl}"
REF_FLUX="${REF_FLUX:-$REPO_DIR/research/results/baselines_2026/full96_matched/flux_512f_s2_m4_sim032/predictions.jsonl}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR/manifests" "$OUT_DIR/summary"

echo "=== [Diag] Generating fixed 4-video dev manifest (512f) ==="
DEV4_512F="$OUT_DIR/manifests/dev4_512f.jsonl"
python -m research.visual_memory.calibrate_resource_protocol \
  --action prepare-manifest \
  --manifest "$MANIFEST_512F" \
  --out-manifest "$DEV4_512F"

# --- Part A: FluxMem controlled isolation (#104) ---
FLUX_COMMON=(
  --mode cloud --method FluxMem --manifest "$DEV4_512F" --model-name "$MODEL_PATH"
  --fluxmem-repo "$FLUXMEM_REPO" --budget-ratio 0.125
  --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32
  --record-diag-hashes --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
)

echo "=== [FluxMem 1/6] seed=42, fresh_algo, no_prof, warmup=0 (r1) ==="
python -m research.visual_memory.eval_fluxmem "${FLUX_COMMON[@]}" \
  --seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 0 \
  --out-dir "$OUT_DIR/flux_s42_fresh_noprof_w0_r1"

echo "=== [FluxMem 2/6] seed=42, fresh_algo, no_prof, warmup=0 (r2 repeat) ==="
python -m research.visual_memory.eval_fluxmem "${FLUX_COMMON[@]}" \
  --seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 0 \
  --out-dir "$OUT_DIR/flux_s42_fresh_noprof_w0_r2"

echo "=== [FluxMem 3/6] seed=42, REUSE algo, no_prof, warmup=0 ==="
python -m research.visual_memory.eval_fluxmem "${FLUX_COMMON[@]}" \
  --seed 42 --reset-seed-per-item --warmup-items 0 \
  --out-dir "$OUT_DIR/flux_s42_reuse_noprof_w0"

echo "=== [FluxMem 4/6] seed=42, fresh_algo, no_prof, warmup=1 ==="
python -m research.visual_memory.eval_fluxmem "${FLUX_COMMON[@]}" \
  --seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 1 \
  --out-dir "$OUT_DIR/flux_s42_fresh_noprof_w1"

echo "=== [FluxMem 5/6] seed=42, fresh_algo, COLLECT_PROFILE, warmup=1 ==="
python -m research.visual_memory.eval_fluxmem "${FLUX_COMMON[@]}" \
  --seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 1 --collect-profile \
  --out-dir "$OUT_DIR/flux_s42_fresh_prof_w1"

echo "=== [FluxMem 6/6] seed=43, fresh_algo, no_prof, warmup=0 (seed sensitivity) ==="
python -m research.visual_memory.eval_fluxmem "${FLUX_COMMON[@]}" \
  --seed 43 --reset-seed-per-item --fresh-algo-per-item --warmup-items 0 \
  --out-dir "$OUT_DIR/flux_s43_fresh_noprof_w0"

# --- Part B: VideoMemComp profile toggle & full proxy/rebuild KV storage (#105, #106) ---
VMC_COMMON=(
  --mode cloud --method VideoMemComp --manifest "$DEV4_512F" --model-name "$MODEL_PATH"
  --videomemcomp-repo "$VIDEOMEMCOMP_REPO" --budget-ratio 0.125
  --drop-threshold 0.5 --in-frame-threshold 0.75 --kv-budget-per-layer 1750 --budget-strategy tri_hybrid
  --warmup-items 1 --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
)

echo "=== [VMC 1/2] no_prof, warmup=1 ==="
python -m research.visual_memory.eval_videomemcomp "${VMC_COMMON[@]}" \
  --out-dir "$OUT_DIR/vmc_noprof_w1"

echo "=== [VMC 2/2] collect_profile (with proxy/rebuild live storage & events), warmup=1 ==="
python -m research.visual_memory.eval_videomemcomp "${VMC_COMMON[@]}" \
  --collect-profile --out-dir "$OUT_DIR/vmc_prof_w1"

# --- Part C: Summarize controlled comparisons & VMC per-stage KV ---
echo "=== [Diag] Summarizing controlled parity & VMC KV events ==="
PAIR_ARGS=(
  --pair "flux_repeat_r1_vs_r2=$OUT_DIR/flux_s42_fresh_noprof_w0_r1/predictions.jsonl::$OUT_DIR/flux_s42_fresh_noprof_w0_r2/predictions.jsonl"
  --pair "flux_fresh_vs_reuse=$OUT_DIR/flux_s42_fresh_noprof_w0_r1/predictions.jsonl::$OUT_DIR/flux_s42_reuse_noprof_w0/predictions.jsonl"
  --pair "flux_w0_vs_w1=$OUT_DIR/flux_s42_fresh_noprof_w0_r1/predictions.jsonl::$OUT_DIR/flux_s42_fresh_noprof_w1/predictions.jsonl"
  --pair "flux_noprof_vs_prof=$OUT_DIR/flux_s42_fresh_noprof_w1/predictions.jsonl::$OUT_DIR/flux_s42_fresh_prof_w1/predictions.jsonl"
  --pair "flux_seed42_vs_seed43=$OUT_DIR/flux_s42_fresh_noprof_w0_r1/predictions.jsonl::$OUT_DIR/flux_s43_fresh_noprof_w0/predictions.jsonl"
  --pair "vmc_noprof_vs_prof=$OUT_DIR/vmc_noprof_w1/predictions.jsonl::$OUT_DIR/vmc_prof_w1/predictions.jsonl"
)
[ -f "$REF_VMC" ] && PAIR_ARGS+=(--pair "vmc_ref29_vs_noprof=$REF_VMC::$OUT_DIR/vmc_noprof_w1/predictions.jsonl")
[ -f "$REF_FLUX" ] && PAIR_ARGS+=(--pair "flux_ref30_vs_s42_r1=$REF_FLUX::$OUT_DIR/flux_s42_fresh_noprof_w0_r1/predictions.jsonl")

python -m research.visual_memory.summarize_diag_controls \
  "${PAIR_ARGS[@]}" \
  --vmc-prof "$OUT_DIR/vmc_prof_w1/predictions.jsonl" \
  --out-dir "$OUT_DIR/summary"

echo "=== Packaging ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
