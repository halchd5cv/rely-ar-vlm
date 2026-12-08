#!/usr/bin/env bash
set -euo pipefail

# Run 30: fill missing full-96q matched arms with parameters FIXED by the resource-only rule
# (no accuracy-based re-tuning; Run 29 VMC512f kv1750 and STC512f are reused, not re-run):
#   1. FluxMem 512f   (short=2, medium=4, pair_sim=0.32)  [main tier, band_matched on 12q]
#   2. VMC 128f@0.25  kv_budget_per_layer=800             [band_matched on 12q]
#   3. VMC 128f@0.50  kv_budget_per_layer=1850            [band_matched on 12q]
# Each arm is resource-audited on all 96q (incl. #questions/#videos over +kv_tol) and paired vs the candidate.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-$BASELINES_DIR/VideoMemComp}"
FLUXMEM_REPO="${FLUXMEM_REPO:-$BASELINES_DIR/FluxMem}"

MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/full96_matched}"

R="$REPO_ROOT/research/results/baselines_2026"
CAND_512F="${CAND_512F:-$R/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl}"
CAND_128F_025="${CAND_128F_025:-$R/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl}"
CAND_128F_050="${CAND_128F_050:-$R/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
KV_TOL_MIB="${KV_TOL_MIB:-2.0}"
BAND_PCT="${BAND_PCT:-0.05}"
RUN_FLUX_512F="${RUN_FLUX_512F:-1}"
RUN_VMC_128F_025="${RUN_VMC_128F_025:-1}"
RUN_VMC_128F_050="${RUN_VMC_128F_050:-1}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"

audit_and_pair() {  # label pred ref_pred ratio cand_tag out_subdir baseline_tag
  local label="$1" pred="$2" ref="$3" ratio="$4" tag="$5" sub="$6" btag="$7"
  python -m research.visual_memory.calibrate_resource_protocol \
    --action summarize --ref-predictions "$ref" --arm "$label=$pred" \
    --kv-tol-mib "$KV_TOL_MIB" --band-pct "$BAND_PCT" --out-dir "$OUT_DIR/$sub/resource_audit"
  python -m research.visual_memory.compare_runs \
    --primary "$ref:$tag@$ratio" --baselines "$pred:$btag" --budget-ratio "$ratio" \
    --out-json "$OUT_DIR/$sub/paired.json" | tee "$OUT_DIR/$sub/PAIRED.md"
}

if [ "$RUN_FLUX_512F" = "1" ]; then
  echo "=== [96q][512f] FluxMem (2,4,0.32) ==="
  python -m research.visual_memory.eval_fluxmem --mode cloud --method FluxMem \
    --manifest "$MANIFEST_512F" --model-name "$MODEL_PATH" --fluxmem-repo "$FLUXMEM_REPO" \
    --out-dir "$OUT_DIR/flux_512f_s2_m4_sim032" --budget-ratio 0.125 \
    --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32 \
    --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
  audit_and_pair flux_512f_s2_m4_sim032 "$OUT_DIR/flux_512f_s2_m4_sim032/predictions.jsonl" \
    "$CAND_512F" 0.125 StreamingZeroProbe_spatial2x2_merge_only flux_512f_s2_m4_sim032 FluxMem
fi

run_vmc_128f() {  # kv ratio ref out_sub
  local kv="$1" ratio="$2" ref="$3" sub="$4"
  echo "=== [96q][128f@$ratio] VideoMemComp kv=$kv ==="
  python -m research.visual_memory.eval_videomemcomp --mode cloud --method VideoMemComp \
    --manifest "$MANIFEST_128F" --model-name "$MODEL_PATH" --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
    --out-dir "$OUT_DIR/$sub" --budget-ratio "$ratio" --drop-threshold 0.5 --in-frame-threshold 0.75 \
    --kv-budget-per-layer "$kv" --budget-strategy tri_hybrid --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
  audit_and_pair "$sub" "$OUT_DIR/$sub/predictions.jsonl" "$ref" "$ratio" \
    StreamingZeroProbe_spatial2x2_merge_only "$sub" VideoMemComp
}

[ "$RUN_VMC_128F_025" = "1" ] && run_vmc_128f 800 0.25 "$CAND_128F_025" vmc_128f025_kv800
[ "$RUN_VMC_128F_050" = "1" ] && run_vmc_128f 1850 0.50 "$CAND_128F_050" vmc_128f050_kv1850

echo "=== Packaging ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
