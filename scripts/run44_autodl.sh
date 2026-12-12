#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
data="${DATA_ROOT:-/root/autodl-tmp/datasets}"
out="${OUT_DIR:-/root/autodl-tmp/outputs/run44}"
dev="${MANIFEST_512F:-$data/videomme_unseen_long32_512f.jsonl}"
model="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
history=research/data/manifests/excluded_history_videos.jsonl
blind=research/results/baselines_2026/blind_long_512f_run39/manifests/videomme_blind_long_512f_run39.jsonl
mkdir -p "$out"
run_stage() {
  python -u -m research.visual_memory.eval_run44 "$1" --manifest "$2" --out-dir "$out/$3" \
    --model-name "$model" --regions "${REGIONS:-$out/preview/regions.json}"
  tar -czf "$out/$3.tar.gz" -C "$out" "$3"
  echo "$out/$3.tar.gz"
}
stage="${1:-e9}"
case "$stage" in
  e17)
    out="${OUT_DIR:-/root/autodl-tmp/outputs/run50}"
    mkdir -p "$out"
    run_stage e17 "$dev" e17 ;;
  e16)
    out="${OUT_DIR:-/root/autodl-tmp/outputs/run49}"
    mkdir -p "$out"
    run_stage e16 "$dev" e16 ;;
  e15)
    out="${OUT_DIR:-/root/autodl-tmp/outputs/run48}"
    mkdir -p "$out"
    run_stage e15 "$dev" e15 ;;
  e14)
    out="${OUT_DIR:-/root/autodl-tmp/outputs/run47}"
    mkdir -p "$out"
    run_stage e14 "$dev" e14 ;;
  e13)
    out="${OUT_DIR:-/root/autodl-tmp/outputs/run46}"
    mkdir -p "$out"
    run_stage e13 "$dev" e13 ;;
  e12)
    out="${OUT_DIR:-/root/autodl-tmp/outputs/run45}"
    mkdir -p "$out"
    run_stage e12 "$dev" e12 ;;
  e9|preview) run_stage "$stage" "$dev" "$stage" ;;
  e11|e11m)
    REGIONS="${REGIONS:-research/results/baselines_2026/cycle2_evidence_dev3_run44_e11/regions.json}"
    run_stage "$stage" "$dev" "$stage" ;;
  e10)
    for n in 256 384; do
      manifest="$data/run44_unseen_${n}f.jsonl"
      if [[ ! -s "$manifest" ]]; then
        python -m research.visual_memory.prepare_videomme \
          --video-dir "${VIDEO_DIR:-$data/Video-MME/videos}" \
          --parquet "${PARQUET_PATH:-$data/Video-MME/videomme/test-00000-of-00001.parquet}" \
          --duration long --max-videos 32 --stratify --seed 44 --num-frames "$n" --frame-size 280 \
          --exclude-manifest "$history,$blind,$dev" --frames-dir "$data/run44_frames" --out-manifest "$manifest"
      fi
    done
    python - "$data" <<'PY'
import sys
from pathlib import Path
from research.visual_memory.eval_run44 import heldout
sets = []
for n in (256, 384):
    groups = heldout(Path(sys.argv[1]) / f"run44_unseen_{n}f.jsonl")
    sets.append({(v, x["question_id"], x["question"], tuple(x["options"]), x["answer"])
                 for v, items in groups.items() for x in items if len(x["frame_paths"]) == n})
if sets[0] != sets[1] or len(sets[0]) != 96:
    raise SystemExit("Need the same 32 new long videos / 96 questions at both frame counts.")
PY
    for n in 256 384; do
      run_stage e10 "$data/run44_unseen_${n}f.jsonl" "e10_${n}f"
    done ;;
  *) echo "Usage: bash scripts/run44_autodl.sh e9|e10|preview|e11|e11m|e12|e13|e14|e15|e16|e17" >&2; exit 2 ;;
esac
