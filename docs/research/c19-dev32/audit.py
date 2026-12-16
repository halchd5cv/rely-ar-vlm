"""Verify C19 anchors and compare the same crossed cell against both aligned endpoints."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))
from research.visual_memory import c19_content_position as c

root = repo/"research/results/baselines_2026"
d = root/"c19_dev32"
for line in (out/"SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((d/filename).read_bytes()).hexdigest() == digest
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "518e9e5" and meta["manifest_sha256"] == c.DEV32_MANIFEST_SHA256
assert meta["script_sha256"] == hashlib.sha256(Path(c.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert meta["targets"] == sorted(c.REFERENCES)
cases, records = [], []

def tied(r):
    x = r["logits"]
    return x.count(max(x)) > 1

for v in meta["targets"]:
    name = f"case_{v}.json"
    case = json.loads((d/name).read_bytes())
    old = json.loads((root/"c18_dev32"/name).read_bytes())
    items = [r for r in old["rows"] if r["arm"]==c.NATURAL[0] and r["shift"]==0]
    c.validate(case,v,items)
    cases.append(case)
    def lookup(obj):
        return {(r["question_id"],r["shift"],r["arm"]):r for r in obj["rows"]}
    before, now = lookup(old), lookup(case)
    assert case["indices"] == old["indices"] and case["grid"] == old["grid"]
    for key,r in now.items():
        if key[-1] in c.NATURAL:
            assert before[key]==r
        x = np.roll(r["logits"],-r["shift"])
        gt = "ABCD".index(r["answer"])
        assert r["margin"] == x[gt]-np.delete(x,gt).max()
    split = "replay8" if c.REFERENCES[v][0] else "dev24"
    for q in sorted(r["question_id"] for r in items):
        counts = Counter(dict.fromkeys(("n","content","coords","different","follow_content",
            "follow_coords","other","clean","clean_content","clean_coords","clean_diff",
            "clean_follow_content","clean_follow_coords","clean_other","tie_flip_content","tie_flip_coords"),0))
        for shift in range(4):
            for quota in c.QUOTAS:
                for i in c.PHASES:
                    for j in c.PHASES:
                        if i==j:
                            continue
                        # x has content from a and coordinates from b.
                        a,b,x = [now[q,shift,c.cell(quota,h,k)] for h,k in ((i,i),(j,j),(i,j))]
                        assert x["position_hash"] == b["position_hash"]
                        for label,ref in (("content",b),("coords",a)):
                            if x["pred"]!=ref["pred"] and (tied(x) or tied(ref)):
                                counts["tie_flip_"+label] += 1
                        for p in ("","clean_"):
                            if p and any(tied(r) for r in (a,b,x)):
                                continue
                            counts["clean" if p else "n"] += 1
                            counts[p+"content"] += x["pred"]!=b["pred"]
                            counts[p+"coords"] += x["pred"]!=a["pred"]
                            if a["pred"]!=b["pred"]:
                                counts["clean_diff" if p else "different"] += 1
                                kind = ("follow_content" if x["pred"]==a["pred"] else
                                        "follow_coords" if x["pred"]==b["pred"] else "other")
                                counts[p+kind] += 1
        records.append(dict(video=v,split=split,question=q,**counts))

with TemporaryDirectory() as tmp:
    summary = c.summarize(cases,Path(tmp))
    assert summary == json.loads((d/"summary.json").read_bytes())
    assert (Path(tmp)/"per_video.csv").read_text()==(d/"per_video.csv").read_text()
with (out/"questions.csv").open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
print("Verified",sum(len(x["rows"]) for x in cases))
for split in ("dev24","replay8"):
    group=[r for r in records if r["split"]==split]
    totals={k:sum(r[k] for r in group) for k in counts}
    print(split,totals)
    for k in ("content","coords"):
        assert np.isclose(100*totals[k]/totals["n"],summary[split]["both"][k+"_flip_pct"])
    gap=np.array([r["content"]-r["coords"] for r in group]).reshape(-1,3).sum(1)
    print("video win/tie/loss",sum(gap>0),sum(gap==0),sum(gap<0))
    print("clean flip rates",*[100*totals["clean_"+k]/totals["clean"] for k in ("content","coords")])
