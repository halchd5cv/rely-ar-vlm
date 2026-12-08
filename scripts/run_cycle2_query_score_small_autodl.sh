#!/usr/bin/env bash
# Run 40 (Cycle 2 Step 3/4): Small-batch pre-check on 7 dev videos (21q) covering all 9
# selection_loss_full512_right questions, comparing query_weight=0.0 vs 0.5 with all else fixed.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/cycle2_query_score_dev7_run40}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
WARMUP_ITEMS="${WARMUP_ITEMS:-1}"

REF_CAND_96Q="${REF_CAND_96Q:-$REPO_DIR/research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl}"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR/manifests" "$OUT_DIR/summary"

DEV7_512F="$OUT_DIR/manifests/dev7_selection_loss_512f.jsonl"
echo "=== [Run 40] Filtering 7 dev videos (21q) covering all 9 selection_loss_full512_right items ==="
python -m research.visual_memory.calibrate_resource_protocol \
  --action prepare-manifest \
  --manifest "$MANIFEST_512F" \
  --out-manifest "$DEV7_512F" \
  --video-ids 0iED5BojTMI 0kRsiSdDFYg 2LDriAWltwM 3HEYqZgC4ko 3MJNKd10kxM 74TEQfw6L60 7MFKy7DJsCY

COMMON_ARGS=(
  --mode cloud --method StreamingZeroProbe --manifest "$DEV7_512F" --model-name "$MODEL_PATH"
  --budget-ratio 0.125 --token-cap 1900 --spatial-block-size 2 --merge-mode merge_only --merge-threshold 0.5
  --warmup-items "$WARMUP_ITEMS" --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"
)

echo "=== [Run 40 1/2] Regression control: query_weight=0.0 ==="
python -m research.visual_memory.eval_native_videos "${COMMON_ARGS[@]}" \
  --query-weight 0.0 --out-dir "$OUT_DIR/qw000"

echo "=== [Run 40 2/2] Cycle 2 single hypothesis: query_weight=0.5 ==="
python -m research.visual_memory.eval_native_videos "${COMMON_ARGS[@]}" \
  --query-weight 0.5 --out-dir "$OUT_DIR/qw050"

echo "=== [Run 40 Summary] Comparing qw050 vs qw000 (and 96q archive) ==="
OUT_DIR="$OUT_DIR" REF_CAND_96Q="$REF_CAND_96Q" python - <<'PY'
import json
import os
from pathlib import Path
import numpy as np

out_dir = Path(os.environ["OUT_DIR"])
ref_path = Path(os.environ["REF_CAND_96Q"])
sel_loss_qids = {
    ("0iED5BojTMI", "780-3"),
    ("0kRsiSdDFYg", "884-1"),
    ("2LDriAWltwM", "883-1"),
    ("3HEYqZgC4ko", "856-2"),
    ("3HEYqZgC4ko", "856-3"),
    ("3MJNKd10kxM", "822-1"),
    ("74TEQfw6L60", "657-1"),
    ("74TEQfw6L60", "657-3"),
    ("7MFKy7DJsCY", "660-2"),
}

def load_map(p):
    return {(str(r["video_id"]), str(r["question_id"])): r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}

r0 = load_map(out_dir / "qw000" / "predictions.jsonl")
r5 = load_map(out_dir / "qw050" / "predictions.jsonl")
keys = sorted(r0.keys())

reg_flips = None
if ref_path.is_file():
    ref = load_map(ref_path)
    reg_flips = sum(1 for k in keys if str(r0[k]["pred"]) != str(ref[k]["pred"]))

c0 = sum(int(r0[k]["correct"]) for k in keys)
c5 = sum(int(r5[k]["correct"]) for k in keys)
recovered = [k for k in sorted(sel_loss_qids) if int(r0[k]["correct"]) == 0 and int(r5[k]["correct"]) == 1]
all_gained = [k for k in keys if int(r0[k]["correct"]) == 0 and int(r5[k]["correct"]) == 1]
all_lost = [k for k in keys if int(r0[k]["correct"]) == 1 and int(r5[k]["correct"]) == 0]

sel0 = float(np.mean([float(r0[k]["select_ms"]) for k in keys]))
sel5 = float(np.mean([float(r5[k]["select_ms"]) for k in keys]))
fwd0 = float(np.mean([float(r0[k]["forward_ms"]) for k in keys]))
fwd5 = float(np.mean([float(r5[k]["forward_ms"]) for k in keys]))
kv0 = float(np.mean([float(r0[k]["kv_mib"]) for k in keys]))
kv5 = float(np.mean([float(r5[k]["kv_mib"]) for k in keys]))
gpu0 = max(float(r0[k]["peak_gpu_mib"]) for k in keys)
gpu5 = max(float(r5[k]["peak_gpu_mib"]) for k in keys)

summary = {
    "num_questions": len(keys),
    "qw000_vs_archive_flips": reg_flips,
    "qw000_correct": c0,
    "qw050_correct": c5,
    "net_delta_correct": c5 - c0,
    "selection_loss_recovered_count": len(recovered),
    "selection_loss_recovered_qids": [f"{v}/{q}" for v, q in recovered],
    "all_gained_qids": [f"{v}/{q}" for v, q in all_gained],
    "all_lost_qids": [f"{v}/{q}" for v, q in all_lost],
    "select_ms_qw000": sel0,
    "select_ms_qw050": sel5,
    "delta_select_ms": sel5 - sel0,
    "select_overhead_gate_pass": (sel5 - sel0) <= 20.0,
    "forward_ms_qw000": fwd0,
    "forward_ms_qw050": fwd5,
    "kv_mib_qw000": kv0,
    "kv_mib_qw050": kv5,
    "peak_gpu_mib_qw000": gpu0,
    "peak_gpu_mib_qw050": gpu5,
}
(out_dir / "summary" / "cycle2_dev7_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
md = "\n".join([
    "# Run 40 Cycle 2 Small-Batch Pre-Check (`dev7`, 21q)",
    "",
    f"- `qw000` vs 96q archive flips: `{reg_flips}`",
    f"- Correct: `qw000 = {c0}/{len(keys)}` -> `qw050 = {c5}/{len(keys)}` (`{c5 - c0:+d}`)",
    f"- `selection_loss_full512_right` recovered: `{len(recovered)} / 9` (`{summary['selection_loss_recovered_qids']}`)",
    f"- All gained: `{summary['all_gained_qids']}` | All lost (regressions): `{summary['all_lost_qids']}`",
    f"- Mean `select_ms`: `{sel0:.2f}` -> `{sel5:.2f}` (`{sel5 - sel0:+.2f} ms`, <=20ms gate: `{summary['select_overhead_gate_pass']}`)",
    f"- Mean `forward_ms`: `{fwd0:.1f}` -> `{fwd5:.1f}` | Mean `kv_mib`: `{kv0:.2f}` -> `{kv5:.2f}` | Max Peak GPU: `{gpu0:.1f}` -> `{gpu5:.1f}`",
]) + "\n"
(out_dir / "summary" / "CYCLE2_DEV7_REPORT.md").write_text(md, encoding="utf-8")
print(md)
PY

echo "=== [Run 40] Packaging archive ==="
cd "$(dirname "$OUT_DIR")"
tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
