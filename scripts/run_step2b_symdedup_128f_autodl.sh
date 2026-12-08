#!/usr/bin/env bash
set -euo pipefail

# Priority 1 (Step 2B limited-scope single-variable test on 128f @ 0.25):
#   Compare same-round current candidate vs priority-ordered symmetric intra-frame dedup:
#     1. candidate_forward_025 (block=2, merge_only, th=0.5, intra_frame_dedup_order=forward)
#     2. step2b_symdedup_025   (block=2, merge_only, th=0.5, intra_frame_dedup_order=symmetric)
#   Both save full kept_indices + input_sha256_16 + kept_indices_sha256_16 for full #94 traceability.

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_128F="${MANIFEST_128F:-$REPO_ROOT/research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl}"
ARCHIVED_RUN24_025="${ARCHIVED_RUN24_025:-$REPO_ROOT/research/results/baselines_2026/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl}"
FULL_128F_PRED="${FULL_128F_PRED:-$REPO_ROOT/research/results/baselines_2026/native_videos_long32_128f/full_video_native/predictions.jsonl}"

OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/step2b_symdedup_128f_025}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"

echo "=== [Step 2B][1/4] Same-round Candidate Forward (block=2, merge_only, th=0.5, forward) ==="
python -m research.visual_memory.eval_native_videos \
  --mode cloud \
  --method StreamingZeroProbe \
  --manifest "$MANIFEST_128F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR/candidate_forward_025" \
  --budget-ratio 0.25 \
  --spatial-block-size 2 \
  --merge-mode merge_only \
  --merge-threshold 0.5 \
  --intra-frame-dedup-order forward \
  --save-kept-indices \
  --dtype "$DTYPE" \
  --attn-impl "$ATTN_IMPL"

echo "=== [Step 2B][2/4] Step 2B Symmetric Dedup (block=2, merge_only, th=0.5, symmetric) ==="
python -m research.visual_memory.eval_native_videos \
  --mode cloud \
  --method StreamingZeroProbe \
  --manifest "$MANIFEST_128F" \
  --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR/step2b_symdedup_025" \
  --budget-ratio 0.25 \
  --spatial-block-size 2 \
  --merge-mode merge_only \
  --merge-threshold 0.5 \
  --intra-frame-dedup-order symmetric \
  --save-kept-indices \
  --dtype "$DTYPE" \
  --attn-impl "$ATTN_IMPL"

echo "=== [Step 2B][3/4] Paired Statistical Comparison ==="
BASE_SPEC="$OUT_DIR/candidate_forward_025/predictions.jsonl:StreamingZeroProbe_spatial2x2_merge_only"
[ -f "$FULL_128F_PRED" ] && BASE_SPEC="$BASE_SPEC,$FULL_128F_PRED:FullVideoNative@0.25"

python -m research.visual_memory.compare_runs \
  --primary "$OUT_DIR/step2b_symdedup_025/predictions.jsonl:StreamingZeroProbe_spatial2x2_symdedup_merge_only" \
  --baselines "$BASE_SPEC" \
  --budget-ratio 0.25 \
  --out-json "$OUT_DIR/paired_step2b_128f_025.json" \
  | tee "$OUT_DIR/PAIRED_STEP2B_128F_025.md"

echo "=== [Step 2B][4/4] Detailed Traceability, Flips & Geometry Report ==="
python - "$OUT_DIR" "$ARCHIVED_RUN24_025" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np

out_dir = Path(sys.argv[1])
archived_path = Path(sys.argv[2])

def load_map(path: Path) -> dict[tuple[str, str], dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {(r["video_id"], r["question_id"]): r for r in rows}

def gt_margin(row: dict) -> float:
    logits = row["option_logits"]
    ans = row["answer"]
    other = max(float(v) for k, v in logits.items() if k != ans)
    return float(logits[ans]) - other

fwd_map = load_map(out_dir / "candidate_forward_025" / "predictions.jsonl")
sym_map = load_map(out_dir / "step2b_symdedup_025" / "predictions.jsonl")
fwd_sum = json.loads((out_dir / "candidate_forward_025" / "summary.json").read_text(encoding="utf-8"))
sym_sum = json.loads((out_dir / "step2b_symdedup_025" / "summary.json").read_text(encoding="utf-8"))

keys = sorted(fwd_map.keys())
assert set(keys) == set(sym_map.keys()) and len(keys) == 96

input_hash_matches = sum(1 for k in keys if fwd_map[k]["input_sha256_16"] == sym_map[k]["input_sha256_16"])

jaccards = []
rep_rates = []
gained = []
lost = []
margin_deltas = []
row_dist_fwd = np.zeros(6, dtype=np.int64)
row_dist_sym = np.zeros(6, dtype=np.int64)
grid6x10_q = 0

for k in keys:
    rf, rs = fwd_map[k], sym_map[k]
    sf = set(rf["kept_indices"])
    ss = set(rs["kept_indices"])
    inter = len(sf & ss)
    union = len(sf | ss)
    j = inter / union if union else 1.0
    jaccards.append(j)
    rep_rates.append((1.0 - j) / (1.0 + j) if (1.0 + j) > 0 else 0.0)
    margin_deltas.append(gt_margin(rs) - gt_margin(rf))
    if rs["correct"] > rf["correct"]:
        gained.append((k[1], rf["pred"], rs["pred"], gt_margin(rf), gt_margin(rs)))
    elif rs["correct"] < rf["correct"]:
        lost.append((k[1], rf["pred"], rs["pred"], gt_margin(rf), gt_margin(rs)))
    if rf["total_vis_tokens"] > 0 and rf["num_tgrids"] > 0 and (rf["total_vis_tokens"] // rf["num_tgrids"]) == 60:
        grid6x10_q += 1
        for idx in rf["kept_indices"]:
            row_dist_fwd[(idx % 60) // 10] += 1
        for idx in rs["kept_indices"]:
            row_dist_sym[(idx % 60) // 10] += 1

arch_note = "Archived Run 24 file not found."
if archived_path.is_file():
    arch_map = load_map(archived_path)
    max_logit_diff = max(
        abs(float(fwd_map[k]["option_logits"][l]) - float(arch_map[k]["option_logits"][l]))
        for k in keys for l in ("A", "B", "C", "D")
    )
    arch_flips = [k[1] for k in keys if fwd_map[k]["pred"] != arch_map[k]["pred"]]
    arch_note = f"vs Archived Run 24: max_logit_diff={max_logit_diff:.6f}, pred_flips={len(arch_flips)} ({arch_flips})"

lines = [
    "# Step 2B (`128f @ 0.25`) Symmetric Dedup Report",
    "",
    f"- **Input Hash Parity (`input_sha256_16`)**: `{input_hash_matches} / {len(keys)}`",
    f"- **Same-round Candidate Check**: {arch_note}",
    f"- **Accuracy**: `forward` = `{fwd_sum['correct']}/96` (`{fwd_sum['acc']:.4f}`) vs `symmetric` = `{sym_sum['correct']}/96` (`{sym_sum['acc']:.4f}`), net `{sym_sum['correct'] - fwd_sum['correct']:+d}`",
    f"- **Selection Jaccard & Replacement Rate (#90)**: mean Jaccard = `{np.mean(jaccards):.4f}`, mean one-sided replacement `(1-J)/(1+J)` = `{np.mean(rep_rates)*100:.2f}%`",
    f"- **GT Margin Delta (`sym - fwd`)**: mean = `{np.mean(margin_deltas):+.4f}`",
    f"- **Timing (`select / forward / wall` ms)**: `fwd` = `{fwd_sum['mean_select_ms']:.2f} / {fwd_sum['mean_forward_ms']:.2f} / {fwd_sum['mean_wall_ms']:.2f}` vs `sym` = `{sym_sum['mean_select_ms']:.2f} / {sym_sum['mean_forward_ms']:.2f} / {sym_sum['mean_wall_ms']:.2f}`",
    f"- **6x10 Grid Row Distribution (`y=0..5`, {grid6x10_q} questions)**: `fwd` = `{row_dist_fwd.tolist()}` | `sym` = `{row_dist_sym.tolist()}`",
    f"- **0->1 Gained ({len(gained)})**: `{gained}`",
    f"- **1->0 Lost ({len(lost)})**: `{lost}`",
]
report_md = "\n".join(lines) + "\n"
(out_dir / "STEP2B_128F_025_REPORT.md").write_text(report_md, encoding="utf-8")
print(report_md)
PY

echo "=== [Step 2B] Packaging archive ==="
cd "$(dirname "$OUT_DIR")" && tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
