#!/usr/bin/env bash
# Run 37 (post-Run-36 PASS gate):
#   Part A: 512f full 96q deterministic rerun of FluxMem & VideoMemComp (+ paired compare vs Candidate & STC)
#   Part B: dev4_512f (12q) FlashAttention-2 vs SDPA acceptance check across FA2-compatible methods
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
STC_REPO="${STC_REPO:-/root/autodl-tmp/baselines_2026/STC}"
FLUXMEM_REPO="${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-/root/autodl-tmp/baselines_2026/VideoMemComp}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/det_96q_and_fa2_run37}"
DTYPE="${DTYPE:-bfloat16}"

R="$REPO_DIR/research/results/baselines_2026"
REF_CAND_96Q="${REF_CAND_96Q:-$R/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl}"
REF_STC_96Q="${REF_STC_96Q:-$R/stage2_baselines_512f_cap1900/stc_gaussian_512f_cap1900/predictions.jsonl}"
REF_CAND_DEV4="${REF_CAND_DEV4:-$R/profile_512f_dev4/candidate_512f_cap1900/predictions.jsonl}"
REF_STC_DEV4="${REF_STC_DEV4:-$R/profile_512f_dev4/stc_512f_cap1900/predictions.jsonl}"
REF_FLUX_DEV4="${REF_FLUX_DEV4:-$R/deterministic_gate_dev4_run36/flux_det_r1_noprof/predictions.jsonl}"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR/compare_512f_det" "$OUT_DIR/fa2_acceptance/manifests"

echo "=== [Run 37 Part A 1/2] FluxMem 512f 96q deterministic (sdpa) ==="
python -m research.visual_memory.eval_fluxmem \
  --mode cloud --method FluxMem --manifest "$MANIFEST_512F" --model-name "$MODEL_PATH" \
  --fluxmem-repo "$FLUXMEM_REPO" --budget-ratio 0.125 \
  --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32 \
  --seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 1 \
  --deterministic --dtype "$DTYPE" --attn-impl sdpa \
  --out-dir "$OUT_DIR/flux_512f_96q_det"

echo "=== [Run 37 Part A 2/2] VideoMemComp 512f 96q deterministic (sdpa) ==="
python -m research.visual_memory.eval_videomemcomp \
  --mode cloud --method VideoMemComp --manifest "$MANIFEST_512F" --model-name "$MODEL_PATH" \
  --videomemcomp-repo "$VIDEOMEMCOMP_REPO" --budget-ratio 0.125 \
  --drop-threshold 0.5 --in-frame-threshold 0.75 --kv-budget-per-layer 1750 --budget-strategy tri_hybrid \
  --warmup-items 1 --deterministic --dtype "$DTYPE" --attn-impl sdpa \
  --out-dir "$OUT_DIR/vmc_512f_96q_det"

if [ -f "$REF_CAND_96Q" ] && [ -f "$REF_STC_96Q" ]; then
  echo "=== [Run 37 Part A] Paired comparison on 512f 96q ==="
  python -m research.visual_memory.compare_runs \
    --primary "$REF_CAND_96Q:StreamingZeroProbe_spatial2x2_merge_only@0.125" \
    --baselines "$REF_STC_96Q:STC@0.125,$OUT_DIR/vmc_512f_96q_det/predictions.jsonl:VideoMemComp@0.125,$OUT_DIR/flux_512f_96q_det/predictions.jsonl:FluxMem@0.125" \
    --budget-ratio 0.125 \
    --out-json "$OUT_DIR/compare_512f_det/compare_512f_96q_det.json" \
    | tee "$OUT_DIR/compare_512f_det/COMPARE_512F_96Q_DET.md"
fi

echo "=== [Run 37 Part B] dev4_512f FlashAttention-2 acceptance probe ==="
DEV4_512F="$OUT_DIR/fa2_acceptance/manifests/dev4_512f.jsonl"
python -m research.visual_memory.calibrate_resource_protocol \
  --action prepare-manifest \
  --manifest "$MANIFEST_512F" \
  --out-manifest "$DEV4_512F"

set +e
python - <<'PY' > "$OUT_DIR/fa2_acceptance/env_probe.txt" 2>&1
import importlib.util
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("capability:", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
spec = importlib.util.find_spec("flash_attn")
if spec is None:
    print("flash_attn: NOT_INSTALLED")
    raise SystemExit(2)
import flash_attn
print("flash_attn:", getattr(flash_attn, "__version__", "unknown"))
PY
PROBE_RC=$?
set -e
cat "$OUT_DIR/fa2_acceptance/env_probe.txt"

if [ "$PROBE_RC" -ne 0 ]; then
  {
    echo "FA2_STATUS=UNAVAILABLE"
    echo "REASON=flash_attn probe failed with exit code $PROBE_RC"
    echo "NOTE=SDPA remains the verified shared reference backend across all methods."
  } > "$OUT_DIR/fa2_acceptance/STATUS.txt"
else
  set +e
  python -m research.visual_memory.eval_native_videos \
    --mode cloud --method StreamingZeroProbe --manifest "$DEV4_512F" --model-name "$MODEL_PATH" \
    --out-dir "$OUT_DIR/fa2_acceptance/candidate_fa2" --budget-ratio 0.125 --token-cap 1900 \
    --spatial-block-size 2 --merge-mode merge_only --merge-threshold 0.5 --save-kept-indices \
    --warmup-items 1 --collect-profile --dtype "$DTYPE" --attn-impl flash_attention_2 \
    > "$OUT_DIR/fa2_acceptance/candidate_fa2.log" 2>&1
  CAND_RC=$?

  python -m research.visual_memory.eval_stc \
    --mode cloud --method STC --manifest "$DEV4_512F" --model-name "$MODEL_PATH" --stc-repo "$STC_REPO" \
    --out-dir "$OUT_DIR/fa2_acceptance/stc_fa2" --budget-ratio 0.125 --token-cap 1900 \
    --cacher-strategy selective --cache-interval 2 --update-token-ratio 0.25 \
    --selector-metric cosine --prune-strategy gaussian --channel-keep-ratio 0.5 --encode-chunk-size 1 \
    --warmup-items 1 --collect-profile --dtype "$DTYPE" --attn-impl flash_attention_2 \
    > "$OUT_DIR/fa2_acceptance/stc_fa2.log" 2>&1
  STC_RC=$?

  python -m research.visual_memory.eval_fluxmem \
    --mode cloud --method FluxMem --manifest "$DEV4_512F" --model-name "$MODEL_PATH" --fluxmem-repo "$FLUXMEM_REPO" \
    --out-dir "$OUT_DIR/fa2_acceptance/flux_fa2" --budget-ratio 0.125 \
    --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32 \
    --seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 1 \
    --collect-profile --deterministic --dtype "$DTYPE" --attn-impl flash_attention_2 \
    > "$OUT_DIR/fa2_acceptance/flux_fa2.log" 2>&1
  FLUX_RC=$?
  set -e

  {
    echo "CAND_FA2_RC=$CAND_RC"
    echo "STC_FA2_RC=$STC_RC"
    echo "FLUX_FA2_RC=$FLUX_RC"
    echo "VMC_NOTE=VideoMemComp uses 4D additive log(w) bias mask and stays on sdpa."
  } > "$OUT_DIR/fa2_acceptance/STATUS.txt"
  cat "$OUT_DIR/fa2_acceptance/STATUS.txt"

  if [ "$CAND_RC" -eq 0 ] && [ "$STC_RC" -eq 0 ] && [ "$FLUX_RC" -eq 0 ]; then
    SUM_ARGS=(
      --arm "candidate_fa2=$OUT_DIR/fa2_acceptance/candidate_fa2/predictions.jsonl"
      --arm "stc_fa2=$OUT_DIR/fa2_acceptance/stc_fa2/predictions.jsonl"
      --arm "flux_fa2=$OUT_DIR/fa2_acceptance/flux_fa2/predictions.jsonl"
      --out-dir "$OUT_DIR/fa2_acceptance/summary"
    )
    [ -f "$REF_CAND_DEV4" ] && SUM_ARGS+=(--ref "candidate_fa2=$REF_CAND_DEV4")
    [ -f "$REF_STC_DEV4" ] && SUM_ARGS+=(--ref "stc_fa2=$REF_STC_DEV4")
    [ -f "$REF_FLUX_DEV4" ] && SUM_ARGS+=(--ref "flux_fa2=$REF_FLUX_DEV4")
    python -m research.visual_memory.summarize_profile "${SUM_ARGS[@]}"
  fi
fi

echo "=== [Run 37] Packaging archive ==="
cd "$(dirname "$OUT_DIR")"
tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
