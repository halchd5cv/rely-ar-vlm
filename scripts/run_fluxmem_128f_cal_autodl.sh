#!/usr/bin/env bash
set -euo pipefail

# Task 3: Pre-registered 1D FluxMem 128f calibration on the fixed 4-video / 12-question dev subset
# (fixed short_frames / medium_frames per tier, varying only pair_sim_threshold per #101):
#   - 128f @ 0.25: short=2, medium=4, pair_sim in {0.33, 0.36, 0.40} (reusing archived 0.25 & 0.30)
#   - 128f @ 0.50: short=4, medium=8, pair_sim in {0.35, 0.40, 0.45}
# Saves stdout/stderr to run.log and exit code to exit_code.txt for any arm so failures are auditable.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
FLUXMEM_REPO="${FLUXMEM_REPO:-$BASELINES_DIR/FluxMem}"
FLUXMEM_COMMIT="${FLUXMEM_COMMIT:-6fdbf65b6f2af1a94ca41d542be5be86a565d338}"

MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/fluxmem_128f_cal}"

R="$REPO_ROOT/research/results/baselines_2026"
CAND_128F_025="${CAND_128F_025:-$R/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl}"
CAND_128F_050="${CAND_128F_050:-$R/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
KV_TOL_MIB="${KV_TOL_MIB:-2.0}"
BAND_PCT="${BAND_PCT:-0.05}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR/manifests"

if [ ! -d "$FLUXMEM_REPO/.git" ]; then
  mkdir -p "$(dirname "$FLUXMEM_REPO")"
  git clone https://github.com/ShareLab-SII/FluxMem.git "$FLUXMEM_REPO"
  git -C "$FLUXMEM_REPO" checkout "$FLUXMEM_COMMIT"
fi

DEV4_128F="$OUT_DIR/manifests/dev4_128f.jsonl"
python -m research.visual_memory.calibrate_resource_protocol \
  --action prepare-manifest \
  --manifest "$MANIFEST_128F" \
  --out-manifest "$DEV4_128F"

run_flux_arm() {  # subdir ratio short medium pair_sim
  local sub="$1" ratio="$2" sf="$3" mf="$4" psim="$5"
  local out_dir="$OUT_DIR/$sub"
  mkdir -p "$out_dir"
  echo "=== [FluxMem 128f@$ratio] short=$sf medium=$mf pair_sim=$psim ==="
  set +e
  python -m research.visual_memory.eval_fluxmem \
    --mode cloud --method FluxMem --manifest "$DEV4_128F" --model-name "$MODEL_PATH" \
    --fluxmem-repo "$FLUXMEM_REPO" --out-dir "$out_dir" --budget-ratio "$ratio" \
    --short-frames "$sf" --medium-frames "$mf" --pair-sim-threshold "$psim" \
    --dtype "$DTYPE" --attn-impl "$ATTN_IMPL" 2>&1 | tee "$out_dir/run.log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "$rc" > "$out_dir/exit_code.txt"
  return "$rc"
}

ARMS_025=()
RUN29_025_BASE="$R/matched_512f_vmc1750_and_cal/cal_128f_025"
[ -f "$RUN29_025_BASE/flux_s2_m4_sim025/predictions.jsonl" ] && ARMS_025+=(--arm "flux_s2_m4_sim025_run29=$RUN29_025_BASE/flux_s2_m4_sim025/predictions.jsonl")
[ -f "$RUN29_025_BASE/flux_s2_m4_sim030/predictions.jsonl" ] && ARMS_025+=(--arm "flux_s2_m4_sim030_run29=$RUN29_025_BASE/flux_s2_m4_sim030/predictions.jsonl")

for psim in 0.33 0.36 0.40; do
  tag="flux_s2_m4_sim${psim/./}"
  if run_flux_arm "cal_025/$tag" 0.25 2 4 "$psim"; then
    ARMS_025+=(--arm "${tag}=$OUT_DIR/cal_025/$tag/predictions.jsonl")
  else
    echo "[warn] 128f@0.25 $tag failed (see $OUT_DIR/cal_025/$tag/run.log)"
  fi
done

if [ -f "$CAND_128F_025" ] && [ "${#ARMS_025[@]}" -gt 0 ]; then
  python -m research.visual_memory.calibrate_resource_protocol \
    --action summarize --ref-predictions "$CAND_128F_025" "${ARMS_025[@]}" \
    --kv-tol-mib "$KV_TOL_MIB" --band-pct "$BAND_PCT" --out-dir "$OUT_DIR/cal_025/summary"
fi

ARMS_050=()
for psim in 0.35 0.40 0.45; do
  tag="flux_s4_m8_sim${psim/./}"
  if run_flux_arm "cal_050/$tag" 0.50 4 8 "$psim"; then
    ARMS_050+=(--arm "${tag}=$OUT_DIR/cal_050/$tag/predictions.jsonl")
  else
    echo "[warn] 128f@0.50 $tag failed (see $OUT_DIR/cal_050/$tag/run.log)"
  fi
done

if [ -f "$CAND_128F_050" ] && [ "${#ARMS_050[@]}" -gt 0 ]; then
  python -m research.visual_memory.calibrate_resource_protocol \
    --action summarize --ref-predictions "$CAND_128F_050" "${ARMS_050[@]}" \
    --kv-tol-mib "$KV_TOL_MIB" --band-pct "$BAND_PCT" --out-dir "$OUT_DIR/cal_050/summary"
fi

echo "=== Packaging ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
