#!/usr/bin/env bash
set -euo pipefail

# Run 32: One-shot full-96q FluxMem 128f runs with Run 31 resource-selected configs
# (no accuracy-based re-tuning regardless of 96q match status):
#   - 128f @ 0.25: short=2, medium=4, pair_sim=0.36
#   - 128f @ 0.50: short=4, medium=8, pair_sim=0.45
# Generates full-96q resource audits and unified 3-core-baseline Holm tables for both 128f tiers.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
FLUXMEM_REPO="${FLUXMEM_REPO:-$BASELINES_DIR/FluxMem}"

MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/fluxmem_128f_full96}"

R="$REPO_ROOT/research/results/baselines_2026"
CAND_128F_025="${CAND_128F_025:-$R/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl}"
STC_128F_025="${STC_128F_025:-$R/stc_gaussian_025_long32_128f_v2/stc/predictions.jsonl}"
VMC_128F_025="${VMC_128F_025:-$R/full96_matched/vmc_128f025_kv800/predictions.jsonl}"

CAND_128F_050="${CAND_128F_050:-$R/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl}"
STC_128F_050="${STC_128F_050:-$R/stc_gaussian_050_long32_128f_v2/stc/predictions.jsonl}"
VMC_128F_050="${VMC_128F_050:-$R/full96_matched/vmc_128f050_kv1850/predictions.jsonl}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
KV_TOL_MIB="${KV_TOL_MIB:-2.0}"
BAND_PCT="${BAND_PCT:-0.05}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"

run_tier() {  # tag ratio sf mf psim ref stc vmc
  local tag="$1" ratio="$2" sf="$3" mf="$4" psim="$5" ref="$6" stc="$7" vmc="$8"
  local tier_dir="$OUT_DIR/$tag"
  echo "=== [96q][128f@$ratio] FluxMem short=$sf medium=$mf pair_sim=$psim ==="
  python -m research.visual_memory.eval_fluxmem \
    --mode cloud --method FluxMem --manifest "$MANIFEST_128F" --model-name "$MODEL_PATH" \
    --fluxmem-repo "$FLUXMEM_REPO" --out-dir "$tier_dir" --budget-ratio "$ratio" \
    --short-frames "$sf" --medium-frames "$mf" --pair-sim-threshold "$psim" \
    --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

  local flux_pred="$tier_dir/predictions.jsonl"
  python -m research.visual_memory.calibrate_resource_protocol \
    --action summarize --ref-predictions "$ref" \
    --arm "$tag=$flux_pred" --arm "vmc=$vmc" --arm "stc=$stc" \
    --kv-tol-mib "$KV_TOL_MIB" --band-pct "$BAND_PCT" --out-dir "$tier_dir/resource_audit"

  python -m research.visual_memory.compare_runs \
    --primary "$ref:StreamingZeroProbe_spatial2x2_merge_only@$ratio" \
    --baselines "$stc:STC,$vmc:VideoMemComp,$flux_pred:FluxMem" \
    --budget-ratio "$ratio" \
    --out-json "$tier_dir/paired_3core_baselines.json" \
    | tee "$tier_dir/PAIRED_3CORE_BASELINES.md"
}

run_tier flux_128f025_s2_m4_sim036 0.25 2 4 0.36 "$CAND_128F_025" "$STC_128F_025" "$VMC_128F_025"
run_tier flux_128f050_s4_m8_sim045 0.50 4 8 0.45 "$CAND_128F_050" "$STC_128F_050" "$VMC_128F_050"

echo "=== Packaging ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
