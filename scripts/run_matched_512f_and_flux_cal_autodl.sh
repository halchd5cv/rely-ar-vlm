#!/usr/bin/env bash
set -euo pipefail

# Post-Run-28 AutoDL Runner:
#   1. Full 96q 512f matched Video-MemComp (--kv-budget-per-layer 1750, calibrated strict_matched)
#      + paired compare_runs & full-96q resource verification.
#   2. 4-video (12q) 512f FluxMem native bracket refinement: (2,4,0.30), (2,4,0.32), (2,6,0.30), (2,6,0.32).
#   3. 4-video (12q) 128f calibration: VideoMemComp (0.25 & 0.50) + FluxMem (0.25).

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"

BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-$BASELINES_DIR/VideoMemComp}"
VIDEOMEMCOMP_COMMIT="${VIDEOMEMCOMP_COMMIT:-754fcc407bfe1a641970e687719af4d067f272ed}"
FLUXMEM_REPO="${FLUXMEM_REPO:-$BASELINES_DIR/FluxMem}"
FLUXMEM_COMMIT="${FLUXMEM_COMMIT:-6fdbf65b6f2af1a94ca41d542be5be86a565d338}"

MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/matched_512f_vmc1750_and_cal}"

CANDIDATE_512F_PRED="${CANDIDATE_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl}"
STC_GAUSS_512F_PRED="${STC_GAUSS_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/stage2_baselines_512f_cap1900/stc_gaussian_512f_cap1900/predictions.jsonl}"
UNIFORM_512F_PRED="${UNIFORM_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/spatial_selector_512f_cap1900/uniform_cap1900/predictions.jsonl}"
FULL_512F_PRED="${FULL_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_512f/full_video_native/predictions.jsonl}"

CANDIDATE_128F_025_PRED="${CANDIDATE_128F_025_PRED:-$REPO_ROOT/research/results/baselines_2026/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl}"
CANDIDATE_128F_050_PRED="${CANDIDATE_128F_050_PRED:-$REPO_ROOT/research/results/baselines_2026/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
KV_TOL_MIB="${KV_TOL_MIB:-2.0}"
BAND_PCT="${BAND_PCT:-0.05}"

RUN_VMC_512F_96Q="${RUN_VMC_512F_96Q:-1}"
RUN_FLUX_512F_BRACKET="${RUN_FLUX_512F_BRACKET:-1}"
RUN_128F_CAL="${RUN_128F_CAL:-1}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR/manifests"

ensure_repo() {
  local dir="$1"
  local url="$2"
  local commit="$3"
  local label="$4"
  if [ ! -d "$dir/.git" ]; then
    echo "[repo] Cloning $label ($commit) -> $dir"
    mkdir -p "$(dirname "$dir")"
    git clone "$url" "$dir"
    git -C "$dir" checkout "$commit"
  else
    echo "[repo] Found $label at $dir ($(git -C "$dir" rev-parse --short HEAD))"
  fi
}

append_spec() {
  local current="$1"
  local item="$2"
  if [ -n "$current" ]; then
    echo "$current,$item"
  else
    echo "$item"
  fi
}

ensure_repo "$VIDEOMEMCOMP_REPO" "https://github.com/hhnk666/VideoMemComp.git" "$VIDEOMEMCOMP_COMMIT" "VideoMemComp"
ensure_repo "$FLUXMEM_REPO" "https://github.com/ShareLab-SII/FluxMem.git" "$FLUXMEM_COMMIT" "FluxMem"

if [ "$RUN_VMC_512F_96Q" = "1" ]; then
  VMC_OUT="$OUT_DIR/videomemcomp_512f_kv1750"
  echo "=== [Matched 512f][96q] VideoMemComp kv_budget_per_layer=1750 ==="
  python -m research.visual_memory.eval_videomemcomp \
    --mode cloud \
    --method VideoMemComp \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
    --out-dir "$VMC_OUT" \
    --budget-ratio 0.125 \
    --drop-threshold 0.5 \
    --in-frame-threshold 0.75 \
    --kv-budget-per-layer 1750 \
    --budget-strategy tri_hybrid \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"

  VMC_PRED="$VMC_OUT/predictions.jsonl"
  if [ -f "$CANDIDATE_512F_PRED" ] && [ -f "$VMC_PRED" ]; then
    echo "=== [Matched 512f][96q] Resource match audit ==="
    RES_ARGS=(--arm "vmc_kv1750_96q=$VMC_PRED")
    [ -f "$STC_GAUSS_512F_PRED" ] && RES_ARGS+=(--arm "stc_gaussian_cap1900_96q=$STC_GAUSS_512F_PRED")
    python -m research.visual_memory.calibrate_resource_protocol \
      --action summarize \
      --ref-predictions "$CANDIDATE_512F_PRED" \
      "${RES_ARGS[@]}" \
      --kv-tol-mib "$KV_TOL_MIB" \
      --band-pct "$BAND_PCT" \
      --out-dir "$OUT_DIR/resource_audit_512f_96q"

    echo "=== [Matched 512f][96q] Paired compare_runs ==="
    BASE_LIST="$VMC_PRED:VideoMemComp"
    [ -f "$STC_GAUSS_512F_PRED" ] && BASE_LIST="$(append_spec "$BASE_LIST" "$STC_GAUSS_512F_PRED:STC")"
    [ -f "$UNIFORM_512F_PRED" ] && BASE_LIST="$(append_spec "$BASE_LIST" "$UNIFORM_512F_PRED:UniformTemporalPruner")"
    [ -f "$FULL_512F_PRED" ] && BASE_LIST="$(append_spec "$BASE_LIST" "$FULL_512F_PRED:FullVideoNative@0.25")"
    python -m research.visual_memory.compare_runs \
      --primary "$CANDIDATE_512F_PRED:StreamingZeroProbe_spatial2x2_merge_only@0.125" \
      --baselines "$BASE_LIST" \
      --budget-ratio 0.125 \
      --out-json "$OUT_DIR/paired_matched_512f_vmc1750.json" \
      | tee "$OUT_DIR/PAIRED_MATCHED_512F_VMC1750.md"
  fi
fi

if [ "$RUN_FLUX_512F_BRACKET" = "1" ]; then
  DEV4_512F="$OUT_DIR/manifests/dev4_512f.jsonl"
  echo "=== [Calibration][512f] Preparing 4-video manifest -> $DEV4_512F ==="
  python -m research.visual_memory.calibrate_resource_protocol \
    --action prepare-manifest \
    --manifest "$MANIFEST_512F" \
    --out-manifest "$DEV4_512F"

  ARM_ARGS_FLUX_512F=()
  RUN28_FLUX_HI="$REPO_ROOT/research/results/baselines_2026/resource_calibration_dev4/cal_512f/flux_s2_m6_sim035/predictions.jsonl"
  RUN28_FLUX_LO="$REPO_ROOT/research/results/baselines_2026/resource_calibration_dev4/cal_512f/flux_s2_m4_sim025/predictions.jsonl"
  [ -f "$RUN28_FLUX_HI" ] && ARM_ARGS_FLUX_512F+=(--arm "flux_s2_m6_sim035_run28=$RUN28_FLUX_HI")
  [ -f "$RUN28_FLUX_LO" ] && ARM_ARGS_FLUX_512F+=(--arm "flux_s2_m4_sim025_run28=$RUN28_FLUX_LO")

  for cfg in "2:4:0.30" "2:4:0.32" "2:6:0.30" "2:6:0.32"; do
    IFS=":" read -r s_f m_f p_sim <<< "$cfg"
    tag="flux_s${s_f}_m${m_f}_sim${p_sim/./}"
    out_flux="$OUT_DIR/cal_512f_flux_bracket/${tag}"
    echo "=== [Calibration][512f] FluxMem short=${s_f}, medium=${m_f}, pair_sim=${p_sim} ==="
    if python -m research.visual_memory.eval_fluxmem \
      --mode cloud \
      --method FluxMem \
      --manifest "$DEV4_512F" \
      --model-name "$MODEL_PATH" \
      --fluxmem-repo "$FLUXMEM_REPO" \
      --out-dir "$out_flux" \
      --budget-ratio 0.125 \
      --short-frames "$s_f" \
      --medium-frames "$m_f" \
      --pair-sim-threshold "$p_sim" \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"; then
      ARM_ARGS_FLUX_512F+=(--arm "${tag}=$out_flux/predictions.jsonl")
    else
      echo "[warn] FluxMem (${cfg}) failed; continuing bracket."
    fi
  done

  if [ -f "$CANDIDATE_512F_PRED" ] && [ "${#ARM_ARGS_FLUX_512F[@]}" -gt 0 ]; then
    python -m research.visual_memory.calibrate_resource_protocol \
      --action summarize \
      --ref-predictions "$CANDIDATE_512F_PRED" \
      "${ARM_ARGS_FLUX_512F[@]}" \
      --kv-tol-mib "$KV_TOL_MIB" \
      --band-pct "$BAND_PCT" \
      --out-dir "$OUT_DIR/cal_512f_flux_bracket/summary"
  fi
fi

if [ "$RUN_128F_CAL" = "1" ]; then
  DEV4_128F="$OUT_DIR/manifests/dev4_128f.jsonl"
  echo "=== [Calibration][128f] Preparing 4-video manifest -> $DEV4_128F ==="
  python -m research.visual_memory.calibrate_resource_protocol \
    --action prepare-manifest \
    --manifest "$MANIFEST_128F" \
    --out-manifest "$DEV4_128F"

  ARM_ARGS_128F_025=()
  for kv_b in 750 800 850 900; do
    out_vmc="$OUT_DIR/cal_128f_025/vmc_kv${kv_b}"
    echo "=== [Calibration][128f@0.25] VideoMemComp kv_budget_per_layer=${kv_b} ==="
    if python -m research.visual_memory.eval_videomemcomp \
      --mode cloud \
      --method VideoMemComp \
      --manifest "$DEV4_128F" \
      --model-name "$MODEL_PATH" \
      --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
      --out-dir "$out_vmc" \
      --budget-ratio 0.25 \
      --drop-threshold 0.5 \
      --in-frame-threshold 0.75 \
      --kv-budget-per-layer "$kv_b" \
      --budget-strategy tri_hybrid \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"; then
      ARM_ARGS_128F_025+=(--arm "vmc_kv${kv_b}=$out_vmc/predictions.jsonl")
    else
      echo "[warn] VideoMemComp 128f@0.25 kv=${kv_b} failed."
    fi
  done

  for cfg in "2:6:0.35" "2:4:0.30" "2:4:0.25"; do
    IFS=":" read -r s_f m_f p_sim <<< "$cfg"
    tag="flux_s${s_f}_m${m_f}_sim${p_sim/./}"
    out_flux="$OUT_DIR/cal_128f_025/${tag}"
    echo "=== [Calibration][128f@0.25] FluxMem short=${s_f}, medium=${m_f}, pair_sim=${p_sim} ==="
    if python -m research.visual_memory.eval_fluxmem \
      --mode cloud \
      --method FluxMem \
      --manifest "$DEV4_128F" \
      --model-name "$MODEL_PATH" \
      --fluxmem-repo "$FLUXMEM_REPO" \
      --out-dir "$out_flux" \
      --budget-ratio 0.25 \
      --short-frames "$s_f" \
      --medium-frames "$m_f" \
      --pair-sim-threshold "$p_sim" \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"; then
      ARM_ARGS_128F_025+=(--arm "${tag}=$out_flux/predictions.jsonl")
    else
      echo "[warn] FluxMem 128f (${cfg}) failed."
    fi
  done

  if [ -f "$CANDIDATE_128F_025_PRED" ] && [ "${#ARM_ARGS_128F_025[@]}" -gt 0 ]; then
    python -m research.visual_memory.calibrate_resource_protocol \
      --action summarize \
      --ref-predictions "$CANDIDATE_128F_025_PRED" \
      "${ARM_ARGS_128F_025[@]}" \
      --kv-tol-mib "$KV_TOL_MIB" \
      --band-pct "$BAND_PCT" \
      --out-dir "$OUT_DIR/cal_128f_025/summary"
  fi

  ARM_ARGS_128F_050=()
  for kv_b in 1700 1750 1800 1850; do
    out_vmc="$OUT_DIR/cal_128f_050/vmc_kv${kv_b}"
    echo "=== [Calibration][128f@0.50] VideoMemComp kv_budget_per_layer=${kv_b} ==="
    if python -m research.visual_memory.eval_videomemcomp \
      --mode cloud \
      --method VideoMemComp \
      --manifest "$DEV4_128F" \
      --model-name "$MODEL_PATH" \
      --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
      --out-dir "$out_vmc" \
      --budget-ratio 0.50 \
      --drop-threshold 0.5 \
      --in-frame-threshold 0.75 \
      --kv-budget-per-layer "$kv_b" \
      --budget-strategy tri_hybrid \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"; then
      ARM_ARGS_128F_050+=(--arm "vmc_kv${kv_b}=$out_vmc/predictions.jsonl")
    else
      echo "[warn] VideoMemComp 128f@0.50 kv=${kv_b} failed."
    fi
  done

  if [ -f "$CANDIDATE_128F_050_PRED" ] && [ "${#ARM_ARGS_128F_050[@]}" -gt 0 ]; then
    python -m research.visual_memory.calibrate_resource_protocol \
      --action summarize \
      --ref-predictions "$CANDIDATE_128F_050_PRED" \
      "${ARM_ARGS_128F_050[@]}" \
      --kv-tol-mib "$KV_TOL_MIB" \
      --band-pct "$BAND_PCT" \
      --out-dir "$OUT_DIR/cal_128f_050/summary"
  fi
fi

echo "=== [Matched 512f & Cal] Packaging archive ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
