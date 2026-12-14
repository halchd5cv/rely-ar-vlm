#!/usr/bin/env bash
# Option C Gate C1: Bounded visual memory + causally debiased query retrieval on dev32
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

TEACHER="${TEACHER:-orig}"
PROBE_LAYER="${PROBE_LAYER:-14}"
BACKBONE_RATIO="${BACKBONE_RATIO:-0.5}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/fixed_c1_retrieval_${TEACHER}}"
A1_DIR="${A1_DIR:-/root/autodl-tmp/outputs/a1_headroom_${TEACHER}}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"

mkdir -p "$OUT_DIR"
A1_ARGS=()
if [[ -d "$A1_DIR" ]]; then
  A1_ARGS=(--a1-dir "$A1_DIR")
fi

python -u -m research.visual_memory.c1_query_retrieval \
  --manifest "$MANIFEST_512F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR" \
  --teacher "$TEACHER" \
  --probe-layer "$PROBE_LAYER" \
  --backbone-ratio "$BACKBONE_RATIO" \
  --budgets 1900 3800 \
  --num-segments 16 \
  "${A1_ARGS[@]}"

tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "${OUT_DIR}.tar.gz"

python - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
s = json.loads((Path(sys.argv[1]) / "summary.json").read_text(encoding="utf8"))
for cap, c in s["c1_contrasts"].items():
    print(f"=== Budget {cap} ===")
    for k in (
        f"c_l0_raw_{cap}_minus_cand_{cap}",
        f"c_l0_causal_{cap}_minus_cand_{cap}",
        f"c_lm_raw_pure_{cap}_minus_cand_{cap}",
        f"c_lm_causal_pure_{cap}_minus_cand_{cap}",
        f"c_lm_raw_hyb_{cap}_minus_cand_{cap}",
        f"c_lm_causal_hyb_{cap}_minus_cand_{cap}",
        f"c_lm_causal_hyb_{cap}_minus_raw_hyb_{cap}",
    ):
        v = c[k]
        ci = [round(x * 100, 2) for x in v["ci95"]]
        print(f"  {k}: {v['delta']*100:+.2f}pp, ci95={ci}, pos={v['positive_videos']}/32")
if "oracle_alignment" in s:
    print("=== Oracle Recall vs A1 q_u_gt ===")
    for sc, vals in s["oracle_alignment"].items():
        print(f"  {sc}: top4_recall={vals['top4_recall_vs_u_gt']:.3f}, spearman={vals['spearman_vs_u_gt']:.3f}")
PY
