"""Verify C21 scores, compare frozen masks and test within-video transfer."""
import csv, hashlib, json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))
from research.visual_memory import c20_localization as c, c21_intersection as b

d = repo/"research/results/baselines_2026/c21_dev32"
for line in (out/"SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((d/name).read_bytes()).hexdigest() == digest
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "5d1500b" and meta["targets"] == sorted(c.REFERENCES)
assert meta["manifest_sha256"] == c.DEV32_MANIFEST_SHA256
for key, mod in [("script",c), ("grid",b)]:
    assert meta[key+"_sha256"] == hashlib.sha256(Path(mod.__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
cases, records = [], []
for v in meta["targets"]:
    name = f"case_{v}.json"
    case = json.loads((d/name).read_bytes())
    old = json.loads((d.parent/"c20_dev32"/name).read_bytes())
    items = [r for r in old["rows"] if not r["shift"] and r["arm"] == c.ENDPOINTS[0]]
    c.validate(case,v,items,True)
    assert len(case["rows"]) == 1272 and case["indices"] == old["indices"]
    rows = {(r["question_id"],r["shift"],r["arm"]):r for r in case["rows"]}
    for r in old["rows"]:
        if not r["shift"] or r["arm"] in c.ENDPOINTS:
            assert rows[r["question_id"],r["shift"],r["arm"]] == r
    weights = {}
    groups = c.analyze_video(old)
    for item in items:
        q = item["question_id"]
        u,w = [np.array([r["selected"] for r in groups if r["question"] == q and r["family"] == f])
               for f in c.FAMILIES]
        u,w = u/u.sum(), w/w.sum()
        hit = np.outer(u,w)
        control = (np.outer(u,1-w)+np.outer(1-u,w))/14
        weights[q] = hit,control
    for rec in b.analyze_video(case):
        q = rec["question"]
        hit, ctrl = weights[q]
        changes = np.zeros((8,8,4))
        for i,k in np.ndindex(8,8):
            for j,a in enumerate(c.ENDPOINTS):
                for s in (1,2,3):
                    x,y = rows[q,s,a], rows[q,s,f"{j}_cell_{i}_{k}"]
                    clean = all(r["logits"].count(max(r["logits"])) == 1 for r in (x,y))
                    changes[i,k] += np.array([abs(x["margin"]-y["margin"]), x["pred"]!=y["pred"],
                                              clean and x["pred"]!=y["pred"], y["correct"]-x["correct"]])/6
        gap = changes[:,:,0]
        assert np.isclose(((hit-ctrl)*gap).sum(),rec["abs_margin_gap"])
        assert np.isclose(((hit-ctrl)*changes[:,:,1]).sum()*100,rec["flip_pct_gap"])
        rec["transfer_gap"] = np.mean([((h-t)*gap).sum() for p,(h,t) in weights.items() if p!=q])
        rec["unique"] = int(hit.max()==1)
        for label, mask in [("hit",hit),("control",ctrl)]:
            rec[label+"_clean_pct"] = 100*(mask*changes[:,:,2]).sum()
            rec[label+"_accuracy_delta_pp"] = 100*(mask*changes[:,:,3]).sum()
        records.append(rec)
    cases.append(case)
with TemporaryDirectory() as tmp:
    assert b.summarize(cases,Path(tmp)) == json.loads((d/"summary.json").read_bytes())
with (out/"audit_questions.csv").open("w",newline="",encoding="utf8") as f:
    writer = csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
for split in ("dev24","replay8"):
    subset = [r for r in records if r["split"]==split]
    for key in ("abs_margin_gap","transfer_gap","hit_clean_pct","control_clean_pct","hit_accuracy_delta_pp","control_accuracy_delta_pp"):
        x=np.array([np.mean([r[key] for r in subset if r["video"]==v]) for v in sorted({r["video"] for r in subset})])
        boot=np.random.default_rng(21).choice(x,size=(10000,len(x))).mean(1)
        print(split,key,x.mean(),(x>1e-10).sum(),np.quantile(boot,[.025,.975]),"drop max",(x.sum()-x.max())/(len(x)-1))
    unique=[r["abs_margin_gap"] for r in subset if r["unique"]]
    print(len(unique),np.mean(unique))
