#!/usr/bin/env bash
# Option C v2: coarse-to-fine backbone-attention retrieval + 2x2-merged cand backbone on dev32
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

TEACHER="${TEACHER:-T33}"
PRECISION="${PRECISION:-int4}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/fixed_optc_v2_${PRECISION}_${TEACHER}}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"

mkdir -p "$OUT_DIR"
python -u -m research.visual_memory.eval_option_c_v2 \
  --manifest "$MANIFEST_512F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR" \
  --teacher "$TEACHER" \
  --precision "$PRECISION" \
  --budgets 1900 3800 \
  --backbone-cap 1900 \
  --backbone-ratio 0.5 \
  --num-segments 16 \
  --merge-threshold 0.5

tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "${OUT_DIR}.tar.gz"

python - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
s = json.loads((Path(sys.argv[1]) / "summary.json").read_text(encoding="utf8"))
print("=== Arms & Overhead ===")
for arm, st in s["arms"].items():
    ov = s["overhead"][arm]
    storage = ov["mean_storage_bytes"] / (1024 ** 2)
    print(f"  {arm:28s}: acc={st['mean_accuracy']*100:6.2f}% (orig={st['original_correct']}/96, all4={st['all_correct_questions']}/96, consistent={st['stable_questions']}/96) | "
          f"storage={storage:.1f}MiB, write={ov['mean_write_ms']:.1f}ms, loc={ov['mean_localize_ms']:.1f}ms, neutral/video={ov['mean_neutral_ms']:.1f}ms, read={ov['mean_read_ms']:.1f}ms")
print("=== Contrasts ===")
for cap, cdict in s["optc_v2_contrasts"].items():
    for cn, cv in cdict.items():
        ci = [round(x * 100, 2) for x in cv["ci95"]]
        print(f"  [{cap}] {cn}: {cv['delta']*100:+.2f}pp, ci95={ci}, pos={cv['positive_videos']}/32")
PY
