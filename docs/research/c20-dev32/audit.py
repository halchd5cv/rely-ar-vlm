"""C20 archive, paired masking and held-shift verification."""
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
from research.visual_memory import c20_localization as c

root = repo/"research/results/baselines_2026"
d = root/"c20_dev32"
for line in (out/"SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((d/filename).read_bytes()).hexdigest() == digest
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "8cc6dde" and meta["manifest_sha256"] == c.DEV32_MANIFEST_SHA256
assert meta["script_sha256"] == hashlib.sha256(Path(c.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert meta["targets"] == sorted(c.REFERENCES)
cases, records = [], []

def lookup(obj):
    return {(r["question_id"],r["shift"],r["arm"]):r for r in obj["rows"]}

for v in meta["targets"]:
    name = f"case_{v}.json"
    case = json.loads((d/name).read_bytes())
    old = json.loads((root/"c19_dev32"/name).read_bytes())
    items = [r for r in old["rows"] if r["arm"]==c.ENDPOINTS[0] and r["shift"]==0]
    c.validate(case,v,items)
    cases.append(case)
    before, now = lookup(old), lookup(case)
    assert case["indices"] == old["indices"] and case["grid"] == old["grid"]
    for key,r in now.items():
        if key[-1] in c.ENDPOINTS:
            assert before[key]==r
        logits = np.roll(r["logits"],-r["shift"])
        gt = "ABCD".index(r["answer"])
        assert r["margin"]==logits[gt]-np.delete(logits,gt).max()
    plans = {a:np.array(idx) for a,idx in case["indices"].items()}
    seg = c.segments(int(np.prod(case["grid"]))//4,256)
    masks = c.masks(seg,plans)
    for family in c.FAMILIES:
        np.testing.assert_array_equal(np.sort(masks[family].flatten()),
            np.flatnonzero(~np.isin(plans["equal_2"],plans[c.BASE])))
    assert all(len(np.intersect1d(a,b))==25 for a in masks["local"] for b in masks["spread"])
    split = "replay8" if c.REFERENCES[v][0] else "dev24"
    for q in sorted(r["question_id"] for r in items):
        rec = dict(video=v,split=split,question=q)
        for fam in c.FAMILIES:
            changes = np.array([[[abs(now[q,s,f"{j}_{fam}_{i}"]["margin"]-now[q,s,a]["margin"])
                                for j,a in enumerate(c.ENDPOINTS)] for s in range(4)] for i in range(8)])
            scores = changes[:,0].mean(1)
            top = np.flatnonzero(scores==scores.max())
            held = changes[:,1:].mean((1,2))
            rec[fam+"_groups"] = "|".join(map(str,top))
            rec[fam+"_ties"] = len(top)
            rec[fam+"_screen"] = scores.max()
            rec[fam+"_held"] = held[top].mean()
            rec[fam+"_all"] = held.mean()
        rec["gap"] = rec["local_held"]-rec["spread_held"]
        records.append(rec)
with TemporaryDirectory() as tmp:
    summary = c.summarize(cases,Path(tmp))
    assert summary == json.loads((d/"summary.json").read_bytes())
    for f in ("groups.csv","per_video.csv"):
        assert (Path(tmp)/f).read_text()==(d/f).read_text()
with (out/"questions.csv").open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
print("Verified",sum(len(x["rows"]) for x in cases))
for split in ("dev24","replay8"):
    group=[r for r in records if r["split"]==split]
    gap=np.array([r["gap"] for r in group])
    assert np.isclose(gap.mean(),summary[split]["top_gap_held_abs_margin"])
    print(split, "questions local/tied/spread",sum(gap>1e-9),sum(abs(gap)<1e-9),sum(gap< -1e-9))
    for fam in c.FAMILIES:
        print(fam, "screen tied questions",sum(r[fam+"_ties"]>1 for r in group))
        for k in ("held","all"):
            assert np.isclose(np.mean([r[fam+"_"+k] for r in group]),summary[split][fam+("_top" if k=="held" else "_all")+"_held_abs_margin"])
    unique = [r["gap"] for r in group if r["local_ties"]==r["spread_ties"]==1]
    print("both unique",len(unique),np.mean(unique))
    print("largest gaps",sorted([(r["question"],round(r["gap"],3)) for r in group],key=lambda a:abs(a[1]), reverse=True)[:6])
