"""Audit C11 dev32 A/B/C/D decomposition archive and export summary CSVs."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))

from research.visual_memory import c11_decompose_dev32 as d32  # noqa: E402

data_dir = repo / "research/results/baselines_2026/c11_decompose_dev32_20261215T125507Z"
for line in (out / "SHA256SUMS").read_text(encoding="utf8").splitlines():
    digest, rel = line.split(maxsplit=1)
    if hashlib.sha256((repo / rel).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {rel}")

run = json.loads((data_dir / "run.json").read_text(encoding="utf8"))
assert (run["commit"], run["attention"], run["caps"], run["manifest_sha256"]) == (
    "8140832",
    "sdpa",
    [1900, 3800],
    d32.DEV32_MANIFEST_SHA256,
)

all_rows = []
for i in range(1, 33):
    lines = (data_dir / f"video_{i:02d}.jsonl").read_text(encoding="utf8").splitlines()
    all_rows.extend(json.loads(line) for line in lines if line.strip())

by_key = {(r["video_id"], r["question_id"], r["mode"], r["arm"], r["shift"]): r for r in all_rows}
assert len(by_key) == len(all_rows)
for r in all_rows:
    logits = np.asarray(r["logits"], dtype=float)
    assert logits.shape == (4,) and np.isfinite(logits).all()
    assert r["pred"] in "ABCD" and r["correct"] in (0, 1)
    assert np.isfinite(r["margin"])
    assert re.fullmatch(r"[0-9a-f]{64}", r["position_hash"])

q_keys = sorted({(r["video_id"], r["question_id"]) for r in all_rows})
assert len(q_keys) == 96
for v, q in q_keys:
    for mode in d32.MODES:
        for s in range(4):
            for cap in (1900, 3800):
                h_merge = by_key[v, q, mode, f"merge_{cap}", s]["position_hash"]
                h_tpack = by_key[v, q, mode, f"d_tpack_{cap}", s]["position_hash"]
                h_1d = by_key[v, q, mode, f"d_1d_{cap}", s]["position_hash"]
                assert h_merge != h_tpack and h_merge != h_1d and h_tpack != h_1d

summary = json.loads((data_dir / "summary.json").read_text(encoding="utf8"))
peak_bytes = summary.pop("peak_allocated_bytes")
assert d32.summarize(all_rows, [1900, 3800]) == summary

# Cross-check C9 SDPA parity on full (teacher) and merge_3800 (cand)
c9_root = repo / "research/results/baselines_2026/cycle2_c9_paired_sdpa"
max_diff = {m: {"full": 0.0, "merge_3800": 0.0} for m in d32.MODES}
for m in d32.MODES:
    for i in range(1, 33):
        with np.load(c9_root / m / f"video_{i:02d}.npz") as z:
            vid = str(z["video_id"])
            for qi, qid in enumerate(z["question_ids"]):
                for s in range(4):
                    df = float(np.max(np.abs(z["teacher"][qi, s] - by_key[vid, str(qid), m, "full", s]["logits"])))
                    dc = float(np.max(np.abs(z["cand"][qi, s] - by_key[vid, str(qid), m, "merge_3800", s]["logits"])))
                    max_diff[m]["full"] = max(max_diff[m]["full"], df)
                    max_diff[m]["merge_3800"] = max(max_diff[m]["merge_3800"], dc)
print("C9 SDPA max abs logit diff:", max_diff)
print("Peak allocated GiB:", round(peak_bytes / 2**30, 3))

with (out / "arms.csv").open("w", newline="", encoding="utf8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["arm", "mode", "all4_acc_pct", "all4_margin", "held123_acc_pct", "held123_margin"])
    for key, val in summary["arms"].items():
        arm, mode = key.rsplit("__", 1)
        w.writerow([
            arm, mode,
            val["all4"]["acc_pct"], val["all4"]["mean_margin"],
            val["held123"]["acc_pct"], val["held123"]["mean_margin"],
        ])

with (out / "contrasts.csv").open("w", newline="", encoding="utf8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["contrast", "split", "delta_pp", "ci95_low", "ci95_high", "broken", "corrected"])
    for key, val in summary["contrasts"].items():
        cname, split = key.rsplit("__", 1)
        w.writerow([
            cname, split, val["delta_pp"], val["ci95_pp"][0], val["ci95_pp"][1],
            val["broken"], val["corrected"],
        ])

arms_883 = [
    "full", "raw_3800", "merge_3800", "d_tpack_3800", "d_1d_3800",
    "slot_add1244_drop1113", "slot_feat1244_pos1113", "slot_feat1113_pos1244",
]
with (out / "slot_883.csv").open("w", newline="", encoding="utf8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["question", "mode", "arm", "pred_123", "held123_correct", "held123_margin", "all4_correct", "all4_margin"])
    for q in ("883-1", "883-2", "883-3"):
        for mode in d32.MODES:
            for arm in arms_883:
                h_rows = [by_key["2LDriAWltwM", q, mode, arm, s] for s in (1, 2, 3)]
                a_rows = [by_key["2LDriAWltwM", q, mode, arm, s] for s in (0, 1, 2, 3)]
                w.writerow([
                    q, mode, arm,
                    "".join(r["pred"] for r in h_rows),
                    sum(r["correct"] for r in h_rows),
                    round(float(np.mean([r["margin"] for r in h_rows])), 6),
                    sum(r["correct"] for r in a_rows),
                    round(float(np.mean([r["margin"] for r in a_rows])), 6),
                ])
