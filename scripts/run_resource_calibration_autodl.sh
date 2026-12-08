#!/usr/bin/env bash
set -euo pipefail

# Small-dev-video resource calibration runner (4 fixed dev videos / 12 questions, accuracy-blind):
#   1. Builds dev4_512f.jsonl (and dev4_128f.jsonl when RUN_128F_CAL=1) via calibrate_resource_protocol.
#   2. Optional sanity check (RUN_SANITY_REF=1): candidate StreamingZeroProbe_spatial2x2_merge_only + STC@1900.
#   3. Video-MemComp native kv_budget_per_layer sweep on 512f: {1650, 1750, 1800, 1850}.
#   4. FluxMem native (short_frames, medium_frames, pair_sim_threshold) sweep on 512f:
#      (2,6,0.35), (2,4,0.25), (1,2,0.15).
#   5. Summarizes all completed arms strictly on resource metrics against archived candidate predictions.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"

BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
STC_REPO="${STC_REPO:-$BASELINES_DIR/STC}"
STC_COMMIT="${STC_COMMIT:-cf53f781d8740df5c07d7924756acc429641ffd0}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-$BASELINES_DIR/VideoMemComp}"
VIDEOMEMCOMP_COMMIT="${VIDEOMEMCOMP_COMMIT:-754fcc407bfe1a641970e687719af4d067f272ed}"
FLUXMEM_REPO="${FLUXMEM_REPO:-$BASELINES_DIR/FluxMem}"
FLUXMEM_COMMIT="${FLUXMEM_COMMIT:-6fdbf65b6f2af1a94ca41d542be5be86a565d338}"

MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/resource_calibration_dev4}"

CANDIDATE_512F_PRED="${CANDIDATE_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl}"
CANDIDATE_128F_025_PRED="${CANDIDATE_128F_025_PRED:-$REPO_ROOT/research/results/baselines_2026/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl}"
CANDIDATE_128F_050_PRED="${CANDIDATE_128F_050_PRED:-$REPO_ROOT/research/results/baselines_2026/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
RUN_512F_CAL="${RUN_512F_CAL:-1}"
RUN_128F_CAL="${RUN_128F_CAL:-0}"
RUN_SANITY_REF="${RUN_SANITY_REF:-1}"
KV_TOL_MIB="${KV_TOL_MIB:-2.0}"
BAND_PCT="${BAND_PCT:-0.05}"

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

if [ "$RUN_512F_CAL" = "1" ]; then
  DEV4_512F="$OUT_DIR/manifests/dev4_512f.jsonl"
  echo "=== [Calibration] Preparing 4-video 512f manifest -> $DEV4_512F ==="
  python -m research.visual_memory.calibrate_resource_protocol \
    --action prepare-manifest \
    --manifest "$MANIFEST_512F" \
    --out-manifest "$DEV4_512F"

  ensure_repo "$VIDEOMEMCOMP_REPO" "https://github.com/hhnk666/VideoMemComp.git" "$VIDEOMEMCOMP_COMMIT" "VideoMemComp"
  ensure_repo "$FLUXMEM_REPO" "https://github.com/ShareLab-SII/FluxMem.git" "$FLUXMEM_COMMIT" "FluxMem"

  ARM_ARGS_512F=()

  if [ "$RUN_SANITY_REF" = "1" ]; then
    echo "=== [Calibration][512f] Sanity check: Candidate (outside-timing audit hash) ==="
    python -m research.visual_memory.eval_native_videos \
      --mode cloud \
      --method StreamingZeroProbe \
      --manifest "$DEV4_512F" \
      --model-name "$MODEL_PATH" \
      --out-dir "$OUT_DIR/cal_512f/candidate_cap1900" \
      --budget-ratio 0.125 \
      --token-cap 1900 \
      --spatial-block-size 2 \
      --merge-mode merge_only \
      --merge-threshold 0.5 \
      --save-kept-indices \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"
    ARM_ARGS_512F+=(--arm "candidate_cap1900_sanity=$OUT_DIR/cal_512f/candidate_cap1900/predictions.jsonl")

    ensure_repo "$STC_REPO" "https://github.com/lern-to-write/STC.git" "$STC_COMMIT" "STC"
    echo "=== [Calibration][512f] Sanity check: STC gaussian cap=1900 ==="
    python -m research.visual_memory.eval_stc \
      --mode cloud \
      --method STC \
      --manifest "$DEV4_512F" \
      --model-name "$MODEL_PATH" \
      --stc-repo "$STC_REPO" \
      --out-dir "$OUT_DIR/cal_512f/stc_gaussian_cap1900" \
      --budget-ratio 0.125 \
      --token-cap 1900 \
      --cacher-strategy selective \
      --cache-interval 2 \
      --update-token-ratio 0.25 \
      --selector-metric cosine \
      --prune-strategy gaussian \
      --channel-keep-ratio 0.5 \
      --encode-chunk-size 1 \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"
    ARM_ARGS_512F+=(--arm "stc_gaussian_cap1900=$OUT_DIR/cal_512f/stc_gaussian_cap1900/predictions.jsonl")
  fi

  for kv_b in 1650 1750 1800 1850; do
    echo "=== [Calibration][512f] VideoMemComp kv_budget_per_layer=${kv_b} ==="
    out_vmc="$OUT_DIR/cal_512f/vmc_kv${kv_b}"
    if python -m research.visual_memory.eval_videomemcomp \
      --mode cloud \
      --method VideoMemComp \
      --manifest "$DEV4_512F" \
      --model-name "$MODEL_PATH" \
      --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
      --out-dir "$out_vmc" \
      --budget-ratio 0.125 \
      --drop-threshold 0.5 \
      --in-frame-threshold 0.75 \
      --kv-budget-per-layer "$kv_b" \
      --budget-strategy tri_hybrid \
      --dtype "$DTYPE" \
      --attn-impl "$ATTN_IMPL"; then
      ARM_ARGS_512F+=(--arm "vmc_kv${kv_b}=$out_vmc/predictions.jsonl")
    else
      echo "[warn] VideoMemComp kv_budget_per_layer=${kv_b} failed; continuing sweep."
    fi
  done

  for cfg in "2:6:0.35" "2:4:0.25" "1:2:0.15"; do
    IFS=":" read -r s_f m_f p_sim <<< "$cfg"
    tag="flux_s${s_f}_m${m_f}_sim${p_sim/./}"
    out_flux="$OUT_DIR/cal_512f/${tag}"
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
      ARM_ARGS_512F+=(--arm "${tag}=$out_flux/predictions.jsonl")
    else
      echo "[warn] FluxMem (${cfg}) failed; continuing sweep."
    fi
  done

  if [ -f "$CANDIDATE_512F_PRED" ] && [ "${#ARM_ARGS_512F[@]}" -gt 0 ]; then
    echo "=== [Calibration][512f] Summarizing resource alignment ==="
    python -m research.visual_memory.calibrate_resource_protocol \
      --action summarize \
      --ref-predictions "$CANDIDATE_512F_PRED" \
      "${ARM_ARGS_512F[@]}" \
      --kv-tol-mib "$KV_TOL_MIB" \
      --band-pct "$BAND_PCT" \
      --out-dir "$OUT_DIR/cal_512f/summary"
  fi
fi

if [ "$RUN_128F_CAL" = "1" ]; then
  DEV4_128F="$OUT_DIR/manifests/dev4_128f.jsonl"
  echo "=== [Calibration] Preparing 4-video 128f manifest -> $DEV4_128F ==="
  python -m research.visual_memory.calibrate_resource_protocol \
    --action prepare-manifest \
    --manifest "$MANIFEST_128F" \
    --out-manifest "$DEV4_128F"

  ensure_repo "$VIDEOMEMCOMP_REPO" "https://github.com/hhnk666/VideoMemComp.git" "$VIDEOMEMCOMP_COMMIT" "VideoMemComp"
  ensure_repo "$FLUXMEM_REPO" "https://github.com/ShareLab-SII/FluxMem.git" "$FLUXMEM_COMMIT" "FluxMem"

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

  for cfg in "2:6:0.35" "2:4:0.25" "1:2:0.15"; do
    IFS=":" read -r s_f m_f p_sim <<< "$cfg"
    tag="flux_s${s_f}_m${m_f}_sim${p_sim/./}"
    out_flux="$OUT_DIR/cal_128f_025/${tag}"
    echo "=== [Calibration][128f] FluxMem short=${s_f}, medium=${m_f}, pair_sim=${p_sim} ==="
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

echo "=== [Calibration] Packaging archive ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
