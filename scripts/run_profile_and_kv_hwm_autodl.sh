#!/usr/bin/env bash
set -euo pipefail

# Priority 3 Step 1: 4-video (12q) 512f module profile, boundary-observed process-KV high-watermark,
# and parity verification vs archived 96q runs (--warmup-items 1 --collect-profile, sdpa).

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
STC_REPO="${STC_REPO:-$BASELINES_DIR/STC}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-$BASELINES_DIR/VideoMemComp}"
FLUXMEM_REPO="${FLUXMEM_REPO:-$BASELINES_DIR/FluxMem}"

MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/profile_512f_dev4}"

R="$REPO_ROOT/research/results/baselines_2026"
REF_CAND="${REF_CAND:-$R/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl}"
REF_STC="${REF_STC:-$R/stage2_baselines_512f_cap1900/stc_gaussian_512f_cap1900/predictions.jsonl}"
REF_VMC="${REF_VMC:-$R/matched_512f_vmc1750_and_cal/videomemcomp_512f_kv1750/predictions.jsonl}"
REF_FLUX="${REF_FLUX:-$R/full96_matched/flux_512f_s2_m4_sim032/predictions.jsonl}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
WARMUP_ITEMS="${WARMUP_ITEMS:-1}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR/manifests"

DEV4_512F="$OUT_DIR/manifests/dev4_512f.jsonl"
python -m research.visual_memory.calibrate_resource_protocol \
  --action prepare-manifest \
  --manifest "$MANIFEST_512F" \
  --out-manifest "$DEV4_512F"

echo "=== [Profile 1/4] Candidate StreamingZeroProbe_spatial2x2_merge_only (cap=1900) ==="
python -m research.visual_memory.eval_native_videos \
  --mode cloud --method StreamingZeroProbe --manifest "$DEV4_512F" --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR/candidate_512f_cap1900" --budget-ratio 0.125 --token-cap 1900 \
  --spatial-block-size 2 --merge-mode merge_only --merge-threshold 0.5 --save-kept-indices \
  --warmup-items "$WARMUP_ITEMS" --collect-profile --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

echo "=== [Profile 2/4] STC (gaussian, cap=1900) ==="
python -m research.visual_memory.eval_stc \
  --mode cloud --method STC --manifest "$DEV4_512F" --model-name "$MODEL_PATH" --stc-repo "$STC_REPO" \
  --out-dir "$OUT_DIR/stc_512f_cap1900" --budget-ratio 0.125 --token-cap 1900 \
  --cacher-strategy selective --cache-interval 2 --update-token-ratio 0.25 \
  --selector-metric cosine --prune-strategy gaussian --channel-keep-ratio 0.5 --encode-chunk-size 1 \
  --warmup-items "$WARMUP_ITEMS" --collect-profile --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

echo "=== [Profile 3/4] VideoMemComp (kv_budget_per_layer=1750) ==="
python -m research.visual_memory.eval_videomemcomp \
  --mode cloud --method VideoMemComp --manifest "$DEV4_512F" --model-name "$MODEL_PATH" \
  --videomemcomp-repo "$VIDEOMEMCOMP_REPO" --out-dir "$OUT_DIR/vmc_512f_kv1750" --budget-ratio 0.125 \
  --drop-threshold 0.5 --in-frame-threshold 0.75 --kv-budget-per-layer 1750 --budget-strategy tri_hybrid \
  --warmup-items "$WARMUP_ITEMS" --collect-profile --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

echo "=== [Profile 4/4] FluxMem (short=2, medium=4, pair_sim=0.32) ==="
python -m research.visual_memory.eval_fluxmem \
  --mode cloud --method FluxMem --manifest "$DEV4_512F" --model-name "$MODEL_PATH" --fluxmem-repo "$FLUXMEM_REPO" \
  --out-dir "$OUT_DIR/flux_512f_s2_m4_sim032" --budget-ratio 0.125 \
  --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32 \
  --warmup-items "$WARMUP_ITEMS" --collect-profile --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

echo "=== [Profile] Summarizing timings, observed process-KV high-watermarks, and parity ==="
REF_ARGS=()
[ -f "$REF_CAND" ] && REF_ARGS+=(--ref "candidate_512f_cap1900=$REF_CAND")
[ -f "$REF_STC" ] && REF_ARGS+=(--ref "stc_512f_cap1900=$REF_STC")
[ -f "$REF_VMC" ] && REF_ARGS+=(--ref "vmc_512f_kv1750=$REF_VMC")
[ -f "$REF_FLUX" ] && REF_ARGS+=(--ref "flux_512f_s2_m4_sim032=$REF_FLUX")

python -m research.visual_memory.summarize_profile \
  --arm "candidate_512f_cap1900=$OUT_DIR/candidate_512f_cap1900/predictions.jsonl" \
  --arm "stc_512f_cap1900=$OUT_DIR/stc_512f_cap1900/predictions.jsonl" \
  --arm "vmc_512f_kv1750=$OUT_DIR/vmc_512f_kv1750/predictions.jsonl" \
  --arm "flux_512f_s2_m4_sim032=$OUT_DIR/flux_512f_s2_m4_sim032/predictions.jsonl" \
  "${REF_ARGS[@]}" \
  --out-dir "$OUT_DIR/summary"

echo "=== Packaging ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
