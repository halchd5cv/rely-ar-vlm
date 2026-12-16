"""Check frozen C17 controls, paired scores and heterogeneity by question."""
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
from research.visual_memory import c18_merge_ablation as c

root = repo/"research/results/baselines_2026"
d = root/"c18_dev32"
for line in (out/"SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((d/filename).read_bytes()).hexdigest() == digest
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "e65523f" and meta["manifest_sha256"] == c.DEV32_MANIFEST_SHA256
assert meta["script_sha256"] == hashlib.sha256(Path(c.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert meta["targets"] == sorted(c.REFERENCES)
cases, records = [], []
for v in meta["targets"]:
    name = f"case_{v}.json"
    case = json.loads((d/name).read_bytes())
    old = json.loads((root/"c17_dev32"/name).read_bytes())
    items = [r for r in old["rows"] if r["arm"]==c.BASE and r["shift"]==0]
    c.validate(case,v,items)
    cases.append(case)
    def lookup(obj):
        return {(r["question_id"],r["shift"],r["arm"]):r for r in obj["rows"]}
    before, now = lookup(old), lookup(case)
    assert case["indices"] == old["indices"] and case["grid"] == old["grid"]
    split = "replay8" if c.REFERENCES[v][0] else "dev24"
    for q in sorted(r["question_id"] for r in items):
        pairs = []
        for s in range(4):
            for a,b in c.PAIRS:
                x,y=now[q,s,a],now[q,s,b]
                assert x==before[q,s,a] and x["position_hash"]==y["position_hash"]
                for r in (x,y):
                    logits = np.roll(r["logits"],-s)
                    gt = "ABCD".index(r["answer"])
                    assert r["margin"]==logits[gt]-np.delete(logits,gt).max()
                pairs.append((x["margin"],y["margin"]))
        m,r=np.array(pairs).T
        records.append(dict(video=v,split=split,question=q,merged=int(sum(m>0)),raw=int(sum(r>0)),
            fixed=int(sum((m>0)&(r<=0))),broken=int(sum((m<=0)&(r>0))),
            fixed_no_tie=int(sum((m>0)&(r<0))),broken_no_tie=int(sum((m<0)&(r>0))),
            margin_gap=float(np.mean(m-r))))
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
    print(split, {k:sum(r[k] for r in group) for k in ("merged","raw","fixed","broken","fixed_no_tie","broken_no_tie")})
    delta=np.array([r["merged"]-r["raw"] for r in group])
    print("questions",sum(delta>0),sum(delta==0),sum(delta<0))
    v=delta.reshape(-1,3).sum(1)
    print("leave one out pp",100*(v.sum()-np.array([v.max(),v.min()]))/(72*(len(v)-1)))
    print([(r["question"],r["fixed"],r["broken"]) for r in group if r["fixed"]+r["broken"]>=3])
    for field in ("flip_rate","margin_sd"):
        gaps=[c.sensitivity(x,"")[int(field=="margin_sd")]-c.sensitivity(x,"raw_")[int(field=="margin_sd")]
              for x in cases if c.REFERENCES[x["video_id"]][0]==(split=="replay8")]
        draws=np.random.default_rng(18).choice(gaps,(10000,len(gaps)))
        print(field,np.mean(gaps),np.quantile(draws.mean(1),[.025,.975]))
