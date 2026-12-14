#!/usr/bin/env bash
# Dev32 only. SMOKE=1 runs one video and leaves its verified checkpoint for the full run.
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
manifest="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
model="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"

for mode in T33 orig; do
  dir="$root/c3_recovery_$mode"
  args=(--manifest "$manifest" --model-name "$model" --out-dir "$dir" --teacher "$mode")
  if [[ "${SMOKE:-0}" == 1 ]]; then
    python -u -m research.visual_memory.c3_conditional_recovery "${args[@]}" --smoke
    exit 0
  fi
  python -u -m research.visual_memory.c3_conditional_recovery "${args[@]}"
  tar -czf "$dir.tar.gz" -C "$root" "c3_recovery_$mode"
  sha256sum "$dir.tar.gz"
done

python - "$root" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
reports = [json.loads((root / f"c3_recovery_{m}" / "summary.json").read_text()) for m in ("T33", "orig")]
print("C3 both positions pass:", all(r["position_pass"] for r in reports))
print("Historical A1 comparison runs offline on the downloaded results.")
PY
