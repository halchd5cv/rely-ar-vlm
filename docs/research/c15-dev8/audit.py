"""Verify C15 raw cases against C14, then reconstruct paired outcomes."""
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
from research.visual_memory import c15_budget_allocation as c

root = repo / "research/results/baselines_2026"
d = root / "c15_dev8"
for line in (out/"SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((d/filename).read_bytes()).hexdigest() == digest
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "f46eb10" and meta["manifest_sha256"] == c.DEV32_MANIFEST_SHA256
assert meta["script_sha256"] == hashlib.sha256(Path(c.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert sorted(meta["targets"]) == sorted(c.FROZEN)
cases, details = [], []
for q in meta["targets"]:
    name = f"case_{q}.json"
    case = json.loads((d/name).read_bytes())
    prev = json.loads((root/"c14_dev8"/name).read_bytes())
    cases.append(case)
    assert all(case[k] == prev[k] for k in ("kept","grid","video_id","target","selected","control"))
    items = [dict(r,video_id=prev["video_id"]) for r in prev["rows"] if r["arm"]=="full" and r["shift"]==0]
    c.validate(case,q,items)
    def lookup(obj):
        return {(r["question_id"],r["shift"],r["arm"]):r for r in obj["rows"]}
    old, new = lookup(prev), lookup(case)
    assert all(new[k]==old[k] for k in new if k[-1] in ("full",c.BASE))
    original = set(case["kept"])
    targets = case["selected"], case["control"]
    for arm in c.MATCHED:
        idx = case["indices"][arm]
        assert len(set(idx)) == len(idx) == 3500 and idx == sorted(idx)
        if arm != "direct":
            assert original <= set(idx)
            quotas = np.bincount(np.array(list(set(idx)-original))//1920,minlength=8)
            if arm in ("local","control"):
                assert quotas[targets[int(arm=="control")]] == 1600
            elif arm == "uniform":
                assert list(quotas) == [200]*8
            else:
                assert quotas[targets[0]] == 800
                assert sorted(np.delete(quotas,targets[0])) == [114]*5+[115]*2
    for s in range(1,4):
        row = dict(question=q,shift=s,shared=(q,s) in c.SHARED_HELD,
                   window=case["selected"],control=case["control"])
        for arm in c.ARMS:
            r = new[q,s,arm]
            x = np.roll(r["logits"],-s)
            gt = "ABCD".index(r["answer"])
            assert r["margin"] == x[gt]-np.delete(x,gt).max()
            row[arm] = r["margin"]
            row[arm+"_tokens"] = r["tokens"]
        row["full_only"] = row["full"]>0>=row[c.BASE]
        row["mixed_vs_local"] = row["mixed"]-row["local"]
        row["mixed_vs_uniform"] = row["mixed"]-row["uniform"]
        row["direct_kept_overlap"] = len(original & set(case["indices"]["direct"]))
        details.append(row)
with TemporaryDirectory() as tmp:
    summary = c.summarize(cases,Path(tmp))
    assert summary == json.loads((d/"summary.json").read_bytes())
    assert (Path(tmp)/"held.csv").read_text() == (d/"held.csv").read_text()
with (out/"target_margins.csv").open("w",encoding="utf8",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(details[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(details)
for key in ("shared","full_only","all"):
    subset = [r for r in details if key=="all" or r[key]]
    assert len(subset)=={"shared":7,"full_only":11,"all":24}[key]
    print(key, [sum(r[a]>0 for r in subset) for a in c.ARMS])
    for field in ("mixed_vs_local","mixed_vs_uniform"):
        v = [np.mean([r[field] for r in subset if r["question"]==q]) for q in sorted({r["question"] for r in subset})]
        print(field, np.mean(v), np.round(v,3))
print("Verified",sum(len(x["rows"]) for x in cases),"scores")
with (d/"held.csv").open() as f:
    held = list(csv.DictReader(f))
assert len(held) == 72
for arm in c.ARMS:
    strict = [r for r in held if float(r[arm+"_margin"]) > 0]
    shared = [(r["question"],r["shift"]) for r in strict if r["shared_held"]=="True"]
    print(arm, len(strict), sum(int(r[arm+"_correct"]) for r in held), shared)
for ref in ("local","uniform","direct"):
    delta = [sum(int(float(r["mixed_margin"])>0)-int(float(r[ref+"_margin"])>0)
                 for r in held if r["video"]==v) for v in sorted({r["video"] for r in held})]
    print(ref, "mixed strict wins/draws/losses by video", sum(x>0 for x in delta), delta.count(0), sum(x<0 for x in delta))
