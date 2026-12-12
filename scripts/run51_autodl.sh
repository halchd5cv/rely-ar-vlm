#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out="${OUT_DIR:-/root/autodl-tmp/outputs/run51}"
dev="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
model="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
mkdir -p "$out"
run_stage() {
  python -u -m research.visual_memory.eval_run44 "$1" --manifest "$dev" +    --model-name "$model" --out-dir "$out/$1"
  tar -czf "$out/$1.tar.gz" -C "$out" "$1"
  echo "$out/$1.tar.gz"
}
run_stage e17r
python - "$out/e17r/summary.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    replay = json.load(f)["e17r"]
if not replay["ready"]:
    raise SystemExit("Replay unresolved. Return e17r.tar.gz for diagnosis. E18 skipped.")
PY
run_stage e18
python - "$out/e18/summary.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    result = json.load(f)["e18"]
if not (result["baseline_exact"] and result["sham_exact"]):
    raise SystemExit("E18 baseline or sham mismatch. Return both archives for diagnosis.")
PY
