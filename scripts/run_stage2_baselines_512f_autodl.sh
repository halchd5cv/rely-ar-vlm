#!/usr/bin/env bash
set -euo pipefail

# Stage 2 ("研究方向.md" — 二、三大核心基线单轮准确率/显存摸底):
#   Isolated-process single-round baseline sweeps on 512f cap1900 (plus 128f compact FluxMem gap):
#     1. STC (CVPR 2026): gaussian & dual_anchor with exact --token-cap 1900 on 512f
#     2. Video-MemComp (ACM MM 2026): kv_budget_per_layer=1900 on 512f
#     3. FluxMem (CVPR 2026): official (8/32) & compact native (4/12, pair_sim=0.50) on 512f
#     4. FluxMem compact native (4/12, pair_sim=0.50) on 128f @ 0.50
#   Paired against archived candidate:
#     StreamingZeroProbe_spatial2x2_merge_only (52/96 on 512f cap1900; 48/96 on 128f @ 0.50)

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

# Write outputs outside the git repo by default so future `git pull` never hits untracked collisions.
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/stage2_baselines_512f_cap1900}"

CANDIDATE_512F_PRED="${CANDIDATE_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl}"
FULL_512F_PRED="${FULL_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_512f/full_video_native/predictions.jsonl}"
UNIFORM_512F_PRED="${UNIFORM_512F_PRED:-$REPO_ROOT/research/results/baselines_2026/spatial_selector_512f_cap1900/uniform_cap1900/predictions.jsonl}"

CANDIDATE_128F_050_PRED="${CANDIDATE_128F_050_PRED:-$REPO_ROOT/research/results/baselines_2026/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl}"
FULL_128F_PRED="${FULL_128F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_128f/full_video_native/predictions.jsonl}"

DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
TOKEN_CAP="${TOKEN_CAP:-1900}"

RUN_STC_512F="${RUN_STC_512F:-1}"
RUN_STC_DUAL_512F="${RUN_STC_DUAL_512F:-1}"
RUN_VMC_512F="${RUN_VMC_512F:-1}"
RUN_FLUXMEM_512F="${RUN_FLUXMEM_512F:-1}"
RUN_FLUXMEM_128F_COMPACT="${RUN_FLUXMEM_128F_COMPACT:-1}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"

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

if [ "$RUN_STC_512F" = "1" ] || [ "$RUN_STC_DUAL_512F" = "1" ]; then
  ensure_repo "$STC_REPO" "https://github.com/lern-to-write/STC.git" "$STC_COMMIT" "STC"
fi
if [ "$RUN_VMC_512F" = "1" ]; then
  ensure_repo "$VIDEOMEMCOMP_REPO" "https://github.com/hhnk666/VideoMemComp.git" "$VIDEOMEMCOMP_COMMIT" "VideoMemComp"
fi
if [ "$RUN_FLUXMEM_512F" = "1" ] || [ "$RUN_FLUXMEM_128F_COMPACT" = "1" ]; then
  ensure_repo "$FLUXMEM_REPO" "https://github.com/ShareLab-SII/FluxMem.git" "$FLUXMEM_COMMIT" "FluxMem"
fi

if [ "$RUN_STC_512F" = "1" ]; then
  echo "=== [Stage 2][512f cap${TOKEN_CAP}] STC (gaussian, cacher=selective, interval=2, update=0.25) ==="
  python -m research.visual_memory.eval_stc \
    --mode cloud \
    --method STC \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --stc-repo "$STC_REPO" \
    --out-dir "$OUT_DIR/stc_gaussian_512f_cap${TOKEN_CAP}" \
    --budget-ratio 0.125 \
    --token-cap "$TOKEN_CAP" \
    --cacher-strategy selective \
    --cache-interval 2 \
    --update-token-ratio 0.25 \
    --selector-metric cosine \
    --prune-strategy gaussian \
    --channel-keep-ratio 0.5 \
    --encode-chunk-size 1 \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"
fi

if [ "$RUN_STC_DUAL_512F" = "1" ]; then
  echo "=== [Stage 2][512f cap${TOKEN_CAP}] STC (dual_anchor, cacher=selective, interval=2, update=0.25) ==="
  python -m research.visual_memory.eval_stc \
    --mode cloud \
    --method STC \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --stc-repo "$STC_REPO" \
    --out-dir "$OUT_DIR/stc_dual_anchor_512f_cap${TOKEN_CAP}" \
    --budget-ratio 0.125 \
    --token-cap "$TOKEN_CAP" \
    --cacher-strategy selective \
    --cache-interval 2 \
    --update-token-ratio 0.25 \
    --selector-metric cosine \
    --prune-strategy dual_anchor \
    --channel-keep-ratio 0.5 \
    --spatial-temporal-alpha 0.5 \
    --encode-chunk-size 1 \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"
fi

if [ "$RUN_VMC_512F" = "1" ]; then
  echo "=== [Stage 2][512f kv=${TOKEN_CAP}] VideoMemComp (tri_hybrid, drop=0.5, merge=0.75) ==="
  python -m research.visual_memory.eval_videomemcomp \
    --mode cloud \
    --method VideoMemComp \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --videomemcomp-repo "$VIDEOMEMCOMP_REPO" \
    --out-dir "$OUT_DIR/videomemcomp_512f_kv${TOKEN_CAP}" \
    --budget-ratio 0.125 \
    --drop-threshold 0.5 \
    --in-frame-threshold 0.75 \
    --kv-budget-per-layer "$TOKEN_CAP" \
    --budget-strategy tri_hybrid \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"
fi

if [ "$RUN_FLUXMEM_512F" = "1" ]; then
  echo "=== [Stage 2][512f] FluxMem Official Default (short=8, medium=32) ==="
  python -m research.visual_memory.eval_fluxmem \
    --mode cloud \
    --method FluxMem \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --fluxmem-repo "$FLUXMEM_REPO" \
    --out-dir "$OUT_DIR/fluxmem_official_512f" \
    --budget-ratio 0.125 \
    --short-frames 8 \
    --medium-frames 32 \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"

  echo "=== [Stage 2][512f] FluxMem Compact Native (short=4, medium=12, pair_sim=0.50) ==="
  python -m research.visual_memory.eval_fluxmem \
    --mode cloud \
    --method FluxMem \
    --manifest "$MANIFEST_512F" \
    --model-name "$MODEL_PATH" \
    --fluxmem-repo "$FLUXMEM_REPO" \
    --out-dir "$OUT_DIR/fluxmem_compact_512f" \
    --budget-ratio 0.125 \
    --short-frames 4 \
    --medium-frames 12 \
    --pair-sim-threshold 0.50 \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"
fi

if [ "$RUN_FLUXMEM_128F_COMPACT" = "1" ]; then
  echo "=== [Stage 2][128f @ 0.50] FluxMem Compact Native (short=4, medium=12, pair_sim=0.50) ==="
  python -m research.visual_memory.eval_fluxmem \
    --mode cloud \
    --method FluxMem \
    --manifest "$MANIFEST_128F" \
    --model-name "$MODEL_PATH" \
    --fluxmem-repo "$FLUXMEM_REPO" \
    --out-dir "$OUT_DIR/fluxmem_compact_128f" \
    --budget-ratio 0.50 \
    --short-frames 4 \
    --medium-frames 12 \
    --pair-sim-threshold 0.50 \
    --dtype "$DTYPE" \
    --attn-impl "$ATTN_IMPL"
fi

echo "=== [Stage 2] Paired 512f comparison against StreamingZeroProbe_spatial2x2_merge_only ==="
STC_GAUSS_PRED="$OUT_DIR/stc_gaussian_512f_cap${TOKEN_CAP}/predictions.jsonl"
STC_DUAL_PRED="$OUT_DIR/stc_dual_anchor_512f_cap${TOKEN_CAP}/predictions.jsonl"
VMC_PRED="$OUT_DIR/videomemcomp_512f_kv${TOKEN_CAP}/predictions.jsonl"
FLUX_COMPACT_PRED="$OUT_DIR/fluxmem_compact_512f/predictions.jsonl"
FLUX_OFFICIAL_PRED="$OUT_DIR/fluxmem_official_512f/predictions.jsonl"

MAIN_512F_LIST=""
append_spec() {
  local current="$1"
  local item="$2"
  if [ -n "$current" ]; then
    echo "$current,$item"
  else
    echo "$item"
  fi
}

[ -f "$STC_GAUSS_PRED" ] && MAIN_512F_LIST="$(append_spec "$MAIN_512F_LIST" "$STC_GAUSS_PRED:STC")"
[ -f "$VMC_PRED" ] && MAIN_512F_LIST="$(append_spec "$MAIN_512F_LIST" "$VMC_PRED:VideoMemComp")"
if [ -f "$FLUX_COMPACT_PRED" ]; then
  MAIN_512F_LIST="$(append_spec "$MAIN_512F_LIST" "$FLUX_COMPACT_PRED:FluxMem")"
elif [ -f "$FLUX_OFFICIAL_PRED" ]; then
  MAIN_512F_LIST="$(append_spec "$MAIN_512F_LIST" "$FLUX_OFFICIAL_PRED:FluxMem")"
fi
[ -f "$UNIFORM_512F_PRED" ] && MAIN_512F_LIST="$(append_spec "$MAIN_512F_LIST" "$UNIFORM_512F_PRED:UniformTemporalPruner")"
[ -f "$FULL_512F_PRED" ] && MAIN_512F_LIST="$(append_spec "$MAIN_512F_LIST" "$FULL_512F_PRED:FullVideoNative@0.25")"

if [ -f "$CANDIDATE_512F_PRED" ] && [ -n "$MAIN_512F_LIST" ]; then
  python -m research.visual_memory.compare_runs \
    --primary "$CANDIDATE_512F_PRED:StreamingZeroProbe_spatial2x2_merge_only@0.125" \
    --baselines "$MAIN_512F_LIST" \
    --budget-ratio 0.125 \
    --out-json "$OUT_DIR/paired_stage2_512f_cap${TOKEN_CAP}.json" \
    | tee "$OUT_DIR/PAIRED_STAGE2_512F_CAP${TOKEN_CAP}.md"
fi

VARIANTS_512F_LIST=""
[ -f "$STC_DUAL_PRED" ] && VARIANTS_512F_LIST="$(append_spec "$VARIANTS_512F_LIST" "$STC_DUAL_PRED:STC")"
[ -f "$FLUX_OFFICIAL_PRED" ] && VARIANTS_512F_LIST="$(append_spec "$VARIANTS_512F_LIST" "$FLUX_OFFICIAL_PRED:FluxMem")"
if [ -f "$CANDIDATE_512F_PRED" ] && [ -n "$VARIANTS_512F_LIST" ]; then
  python -m research.visual_memory.compare_runs \
    --primary "$CANDIDATE_512F_PRED:StreamingZeroProbe_spatial2x2_merge_only@0.125" \
    --baselines "$VARIANTS_512F_LIST" \
    --budget-ratio 0.125 \
    --out-json "$OUT_DIR/paired_stage2_512f_variants.json" \
    | tee "$OUT_DIR/PAIRED_STAGE2_512F_VARIANTS.md"
fi

FLUX_128F_PRED="$OUT_DIR/fluxmem_compact_128f/predictions.jsonl"
if [ -f "$CANDIDATE_128F_050_PRED" ] && [ -f "$FLUX_128F_PRED" ]; then
  LIST_128F="$FLUX_128F_PRED:FluxMem"
  [ -f "$FULL_128F_PRED" ] && LIST_128F="$LIST_128F,$FULL_128F_PRED:FullVideoNative@0.25"
  python -m research.visual_memory.compare_runs \
    --primary "$CANDIDATE_128F_050_PRED:StreamingZeroProbe_spatial2x2_merge_only@0.50" \
    --baselines "$LIST_128F" \
    --budget-ratio 0.50 \
    --out-json "$OUT_DIR/paired_stage2_128f_050.json" \
    | tee "$OUT_DIR/PAIRED_STAGE2_128F_050.md"
fi

echo "=== [Stage 2] Packaging archive ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
