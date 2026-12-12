#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out="${OUT_DIR:-/root/autodl-tmp/outputs/run53}"
dev="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
model="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
mkdir -p "$out"
for stage in e20 e21; do
  echo "Starting $stage"
  python -u -m research.visual_memory.eval_run44 "$stage" --manifest "$dev" --model-name "$model" --out-dir "$out/$stage"
  tar -czf "$out/$stage.tar.gz" -C "$out" "$stage"
  echo "$out/$stage.tar.gz"
  python - "$out" "$stage" <<'PY'
import json
from pathlib import Path
import sys
out, stage = sys.argv[1:]
report = json.loads((Path(out) / stage / "summary.json").read_text())[stage]
print(stage, "reference checks:", report["exact"])
if not all(report["exact"].values()):
    print("Reference mismatch. Retain archive for diagnosis; do not interpret this stage yet.")
PY
done
