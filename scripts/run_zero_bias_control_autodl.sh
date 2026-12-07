#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST="${MANIFEST:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/zero_bias_control}"
cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"
python - "$MANIFEST" "$OUT_DIR/manifest.jsonl" <<'PY'
import json, sys
from pathlib import Path
qids = {"850-1", "850-3", "646-2", "792-1", "780-3", "621-2", "856-3"}
rows = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines() if x.strip()]
selected = [r for r in rows if str(r["question_id"]) in qids]
assert len(selected) == len(qids)
assert {str(r["question_id"]) for r in selected} == qids
Path(sys.argv[2]).write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in selected), encoding="utf-8")
PY
for ratio in 0.25 0.50; do
  for mode in merge_only merge_zero_bias merge_with_logw; do
    python -m research.visual_memory.eval_native_videos       --mode cloud --method StreamingZeroProbe --model-name "$MODEL_PATH"       --manifest "$OUT_DIR/manifest.jsonl" --budget-ratio "$ratio"       --merge-mode "$mode" --merge-threshold 0.5       --dtype bfloat16 --attn-impl sdpa --out-dir "$OUT_DIR/${mode}_${ratio}"
  done
done
python - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
report = {}
for ratio in ("0.25", "0.50"):
    def read(mode):
        rows = [json.loads(x) for x in (root/f"{mode}_{ratio}"/"predictions.jsonl").read_text().splitlines()]
        return {r["question_id"]:r for r in rows}
    a, b = read("merge_only"), read("merge_zero_bias")
    assert a.keys() == b.keys()
    report[ratio] = []
    for q in a:
        assert a[q]["kept_per_tgrid"] == b[q]["kept_per_tgrid"]
        report[ratio].append({"question_id": q, "prediction_changed": a[q]["pred"] != b[q]["pred"],
          "max_abs_logit_delta": max(abs(a[q]["option_logits"][k]-b[q]["option_logits"][k]) for k in a[q]["option_logits"])})
(root/"ZERO_BIAS_COMPARISON.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
PY