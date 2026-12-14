#!/usr/bin/env bash
# Gate C2: In-distribution backbone attention recall diagnostic against A1 Oracle (~1-2 min on GPU)
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

TEACHER="${TEACHER:-orig}"
BACKBONE_CAP="${BACKBONE_CAP:-1900}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/c2_recall_${TEACHER}}"
A1_DIR="${A1_DIR:-/root/autodl-tmp/outputs/a1_headroom_${TEACHER}}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"

if [[ ! -d "$A1_DIR" ]]; then
  echo "Missing A1 archive dir: $A1_DIR"
  exit 1
fi

mkdir -p "$OUT_DIR"
python -u -m research.visual_memory.c2_in_dist_recall \
  --manifest "$MANIFEST_512F" \
  --a1-dir "$A1_DIR" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR" \
  --backbone-cap "$BACKBONE_CAP" \
  --num-segments 16 \
  --teacher "$TEACHER"

tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "${OUT_DIR}.tar.gz"

python - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
s = json.loads((Path(sys.argv[1]) / "summary.json").read_text(encoding="utf8"))
for key in ("mean_pool_vs_u_gt", "sum_pool_vs_u_gt"):
    r = s[key]
    print(f"=== {key} (random=0.250) ===")
    print("  best_raw   :", r["best_raw"])
    print("  best_causal:", r["best_causal"])
    for cn, cv in r["contrasts"].items():
        print(f"  {cn}: delta={cv['delta']:+.4f}, ci95={[round(x, 4) for x in cv['ci95']]}, pos={cv['positive_videos']}/32")
    print("  gate_pass_recall_040:", r["gate_pass_recall_040"], "gate_pass_recall_045:", r["gate_pass_recall_045"])
PY
