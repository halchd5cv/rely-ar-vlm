#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out="${OUT_DIR:-/root/autodl-tmp/outputs/run52}"
dev="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
model="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
mkdir -p "$out"
python -u -m research.visual_memory.eval_run44 e19 --manifest "$dev" --model-name "$model" --out-dir "$out/e19"
tar -czf "$out/e19.tar.gz" -C "$out" e19
echo "$out/e19.tar.gz"
python - "$dev" "$out" <<'PY'
import json
import sys
from pathlib import Path
from research.visual_memory.eval_position_controls import load_dev32
from research.visual_memory.title_controls import preview_ocr

out = Path(sys.argv[2])
result = json.loads((out / "e19/summary.json").read_text())["e19"]
if not all(result[k+"_exact"] for k in ("baseline", "sham", "title", "restore")):
    print("E18 reference mismatch. Retain e19.tar.gz for diagnosis.")
preview_ocr(load_dev32(Path(sys.argv[1])), out / "ocr_preview")
PY
tar -czf "$out/ocr_preview.tar.gz" -C "$out" ocr_preview
echo "$out/ocr_preview.tar.gz"
