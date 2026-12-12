#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out="${OUT_DIR:-/root/autodl-tmp/outputs/run54}"
dev="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
model="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
mkdir -p "$out"
python - <<'PY'
import torch
from research.visual_memory.eval_native_videos import merge_dropped_into_kept_intra_tgrid_torch as merge
clean = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [-1., -1.]], device="cuda")
edited = clean.clone()
edited[2] = clean[1]
ids = torch.tensor([0, 1], device="cuda")
dest = torch.empty(4, dtype=torch.long, device="cuda")
dynamic, _, _ = merge(edited, ids, 1, destinations=dest)
assert dest.tolist() == [0, 1, 1, -1] and torch.equal(dynamic, clean[:2])
fixed, _, _ = merge(edited, ids, 1, routing_feats=clean, destinations=dest)
assert dest.tolist() == [0, 1, 0, -1] and fixed.tolist() == [[0.5, 0.5], [0., 1.]]
print("Merge check passed")
PY
for stage in e22 e23; do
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
