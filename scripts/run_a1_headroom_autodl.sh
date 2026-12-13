#!/usr/bin/env bash
# Gate A1 (G3a): Shared vs. per-question Oracle headroom on dev32 (32 videos, 96 questions)
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

TEACHER="${TEACHER:-orig}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/a1_headroom_${TEACHER}}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"

mkdir -p "$OUT_DIR"
python -u -m research.visual_memory.a1_oracle_headroom \
  --manifest "$MANIFEST_512F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR" \
  --teacher "$TEACHER" \
  --budgets 1900 3800 \
  --num-segments 16 \
  --utility-shifts 1

tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "${OUT_DIR}.tar.gz"

python - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
s = json.loads((Path(sys.argv[1]) / "summary.json").read_text(encoding="utf8"))
for cap, g in s["a1_gates"].items():
    print(f"=== Budget {cap} ===")
    print("  best_blind:", round(g["best_blind_accuracy"], 4))
    print("  kl_headroom_vs_best_blind:", round(g["kl_headroom_vs_best_blind"], 4))
    print("  kl_c_minus_a_gap:", round(g["kl_c_minus_a_gap"], 4))
    print("  gate_pass_kl:", g["gate_pass_kl"])
PY
