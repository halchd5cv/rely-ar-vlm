"""Verify C17 vs C16. Paired unit is video; offsets and rotations are repeated measures."""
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
from research.visual_memory import c17_quota_offset as c

root = repo/"research/results/baselines_2026"
d = root/"c17_dev32"
for line in (out/"SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((d/filename).read_bytes()).hexdigest() == digest
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "1beb7e5" and meta["manifest_sha256"] == c.DEV32_MANIFEST_SHA256
assert meta["script_sha256"] == hashlib.sha256(Path(c.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert meta["targets"] == sorted(c.REFERENCES)
cases, records = [], []
for v in meta["targets"]:
    name = f"case_{v}.json"
    case = json.loads((d/name).read_bytes())
    old = json.loads((root/"c16_dev32"/name).read_bytes())
    items = [r for r in old["rows"] if r["arm"]=="full" and r["shift"]==0]
    c.validate(case,v,items)
    cases.append(case)
    def refs(obj):
        return {(r["question_id"],r["shift"],r["arm"]):r for r in obj["rows"] if r["arm"] in c.REF}
    assert refs(case)==refs(old)
    idx = case["indices"]
    assert all(idx[a]==old["indices"][a] for a in c.REF)
    base = idx[c.BASE]
    seg = np.arange(len(old["indices"]["full"]))//(len(old["indices"]["full"])//8)
    quotas = np.array(old["resources"]["global"]["extra_counts"])
    for p,(left,right) in c.PAIRS.items():
        for arm,counts in [(left,[200]*8),(right,quotas)]:
            extra = np.setdiff1d(idx[arm],base)
            assert len(extra)==1600 and len(set(idx[arm]))==3500
            for i,k in enumerate(counts):
                pool = np.setdiff1d(np.flatnonzero(seg==i),base)
                expected = pool[np.floor((np.arange(k)+p/4)*len(pool)/k).astype(int)]
                np.testing.assert_array_equal(extra[seg[extra]==i],expected)
        rec = dict(video=v,split="replay8" if c.REFERENCES[v][0] else "dev24",
                   phase=p/4,quota_moves=int(abs(quotas-200).sum()//2),
                   different_slots=len(set(idx[left])-set(idx[right])))
        for arm,label in [(left,"equal"),(right,"derived")]:
            rows = [r for r in case["rows"] if r["arm"]==arm]
            rec[label]=sum(r["margin"]>0 for r in rows)
            rec[label+"_regular"]=sum(r["correct"] for r in rows)
            rec[label+"_margin"]=np.mean([r["margin"] for r in rows])
        records.append(rec)
with TemporaryDirectory() as tmp:
    summary = c.summarize(cases,Path(tmp))
    assert summary == json.loads((d/"summary.json").read_bytes())
    assert (Path(tmp)/"per_video.csv").read_text()==(d/"per_video.csv").read_text()
with (out/"paired.csv").open("w", encoding="utf8", newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
print("Verified",sum(len(a["rows"]) for a in cases))
for split in ("dev24","replay8"):
    group=[r for r in records if r["split"]==split]
    print(split,[(k,np.mean([r[k] for r in group]),sum(r[k] for r in group))
                 for k in ("quota_moves","different_slots","equal","derived","equal_regular","derived_regular")])
    x = np.array([r["equal"]-r["derived"] for r in group]).reshape(-1,3)
    print("phase delta",x.sum(0),"leave one out",np.array([x.sum()-x.sum(1).max(),x.sum()-x.sum(1).min()])*100/(36*(len(x)-1)))
    assert x.sum()==summary[split]["equal_minus_derived"]["fixed"]-summary[split]["equal_minus_derived"]["broken"]
