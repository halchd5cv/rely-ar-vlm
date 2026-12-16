"""Recheck the 2db03d6 run and compare with the original C11/C12 records."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))
from research.visual_memory import c12_paired_dev32 as run
from research.visual_memory.c12_statistics import analyze

root = repo / "research/results/baselines_2026"
d = root / "c11_c12_v2_dev32"
for line in (out / "SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((d / filename).read_bytes()).hexdigest() == digest

def scores(folder):
    return [json.loads(l) for p in sorted(folder.glob("video_*.jsonl"))
            for l in p.read_text().splitlines()]

def key(r, arm):
    return r["video_id"], r["question_id"], r["mode"], r["shift"], arm

rows = scores(d)
stats = [s for p in sorted(d.glob("video_*_stats.json")) for s in json.loads(p.read_bytes())]
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "2db03d6" and meta["strict_algorithms"]
assert meta["manifest_sha256"] == run.DEV32_MANIFEST_SHA256
assert len(rows) == 8448 and len(stats) == 224
summary = run.controlled_summary(rows, stats, run.DEFAULT_METHODS)
summary["peak_allocated_bytes"] = max(s["peak_allocated_bytes"] for s in stats)
assert summary == json.loads((d/"summary.json").read_bytes())
with TemporaryDirectory() as tmp:
    analyze(rows, Path(tmp))
    for f in ["adjusted.csv", "common_T33.csv"]:
        assert (Path(tmp)/f).read_text() == (d/f).read_text(), f

old = {key(r, r["arm"]): r for folder in ["c11_decompose_dev32", "c12_paired_dev32"]
       for r in scores(root/folder)}
current = {key(r, r["arm"]): r for r in rows}
for s in stats:
    a = s["arm"]
    if a == "videomemcomp":
        assert len(s["layer_tokens"]) == 28 and sum(s["layer_tokens"]) == 49000
        assert s["resident_bytes"] == 49000*(2048+4)
    else:
        assert s["resident_bytes"] == s["kept_vis_tokens"]*(3584*2+24)
        if a == "fluxmem_cap1900":
            assert s["kept_vis_tokens"] == min(s["before_cap"], 1900)
        if a not in ("full", "merge_3800"):
            assert s["kept_vis_tokens"] <= 1900
    if a not in ("full", "merge_3800"):
        assert s["resident_bytes"] <= run.LIMIT

for a in run.DEFAULT_METHODS:
    group = [r for r in rows if r["arm"] == a]
    prev = [old[key(r, a.replace("_cap1900", ""))] for r in group]
    assert all(x["answer"] == y["answer"] for x,y in zip(group,prev))
    print(a, "changed logits / pred", sum(x["logits"] != y["logits"] for x,y in zip(group,prev)),
          sum(x["pred"] != y["pred"] for x,y in zip(group,prev)))
    cost = [s["write_ms"] + sum(r["answer_ms"] for r in group if r["video_id"] == s["video_id"]
                              and r["mode"] == "T33" and r["shift"] == 0) for s in stats if s["arm"] == a]
    print("median write + 3 questions", round(np.median(cost), 1))
    t = [r for r in group if r["mode"]=="T33"]
    print("T33 correct / strict", sum(r["correct"] for r in t), sum(r["margin"]>0 for r in t))

for cap in [1900,3800]:
    for variant in ["visual_1d","no_hw"]:
        for mode in run.MODES:
            subset = [r for r in rows if r["arm"] == f"{variant}_{cap}" and r["mode"] == mode]
            ref = [current[key(r, f"merge_{cap}")] for r in subset]
            assert all(x["position_hash"] != y["position_hash"] for x,y in zip(subset,ref))
            print(variant, cap, mode, "flips / net", sum(x["pred"] != y["pred"] for x,y in zip(subset,ref)),
                  sum(x["correct"]-y["correct"] for x,y in zip(subset,ref)))

def common(path):
    with path.open() as f:
        return [list(r.values()) for r in csv.DictReader(f)]
assert common(d/"common_T33.csv") == common(out.parent/"c12-paired/common_T33.csv")
print("All checks passed")
