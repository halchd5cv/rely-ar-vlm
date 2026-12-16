"""C26: finite-grid hindsight bounds and cross-rotation diagnostic."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0,str(repo))
from research.visual_memory.c20_localization import ENDPOINTS, REFERENCES

src = repo/"research/results/baselines_2026/c25_dev32"


def metrics(x):
    # [endpoint, candidate, rotation]. Pick ONE cell before averaging endpoints.
    means = x.mean(axis=2)
    uniform = means.mean()
    best = means.max(axis=1).mean()
    worst = means.min(axis=1).mean()
    shared = means.mean(axis=0).max()
    assert worst <= uniform+1e-12 and uniform <= shared+1e-12 and shared <= best+1e-12
    # Auxiliary only: labels of two rotations choose tied winners, score the third.
    held = []
    for s in range(3):
        train = np.delete(x,s,axis=2).sum(axis=2)
        weights = train == train.max(axis=1,keepdims=True)
        held.extend(np.average(x[:,:,s],axis=1,weights=weights))
    return dict(random=100*uniform,best=100*best,worst=100*worst,shared=100*shared,
                headroom=100*(best-uniform),shared_gain=100*(shared-uniform),
                cross_gain=100*(np.mean(held)-uniform))


def analyze(case):
    v = case["video_id"]
    split = "replay8" if REFERENCES[v][0] else "dev24"
    rows = {(r["question_id"],r["arm"],r["shift"]):r for r in case["rows"]}
    assert len(rows)==len(case["rows"])==1272
    for q in sorted(case["selection"]):
        x = np.empty((2,64,3))
        credit = np.empty_like(x)
        base = np.empty((2,1,3))
        for j,a in enumerate(ENDPOINTS):
            for s in (1,2,3):
                base[j,0,s-1] = rows[q,a,s]["correct"]
                for i,k in np.ndindex(8,8):
                    r = rows[q,f"{j}_drop_{i}_{k}",s]
                    logits = np.asarray(r["logits"])
                    gt = ("ABCD".index(r["answer"])+s)%4
                    assert int(logits.argmax()==gt)==r["correct"] and r["tokens"]==3475
                    x[j,8*i+k,s-1] = r["correct"]
                    credit[j,8*i+k,s-1] = (logits[gt]==logits.max())/np.sum(logits==logits.max())
        unchanged = (x==base).all(axis=1)
        fixed = (x==x[:,:1,:]).all(axis=1)
        gains = x.mean(axis=2).max(axis=1)-base.mean(axis=2).ravel()
        rec = dict(video=v,split=split,question=q,full=100*base.mean(),**metrics(x),
                   unchanged_question=int(unchanged.all()),fixed_question=int(fixed.all()),
                   unchanged_endpoints=int(unchanged.all(axis=1).sum()),
                   unchanged_rotations=int(unchanged.sum()),improvable=int((gains>0).sum()),
                   correctable=int(((base[:,0,:]==0)&(x.max(axis=1)==1)).sum()),
                   wrong=int((base==0).sum()))
        rec.update({"tie_"+k:val for k,val in metrics(credit).items()})
        yield rec


def main():
    for line in (out.parent/"c25-dev32/SHA256SUMS").read_text().splitlines():
        digest,name = line.split()
        assert hashlib.sha256((src/name).read_bytes()).hexdigest()==digest
    original = json.loads((src/"summary.json").read_bytes())
    records = [r for v in sorted(REFERENCES)
               for r in analyze(json.loads((src/f"case_{v}.json").read_bytes()))]
    assert len(records)==96
    with (out/"questions.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {}
    for split,n in (("dev24",24),("replay8",8)):
        group = [r for r in records if r["split"]==split]
        videos = sorted({r["video"] for r in group})
        assert len(videos)==n and len(group)==3*n
        idx = np.random.default_rng(26).integers(n,size=(10000,n))
        stats = summary[split] = {}
        for key in list(records[0])[3:]:
            if isinstance(group[0][key],int):
                stats[key] = sum(r[key] for r in group)
                continue
            values = np.array([np.mean([r[key] for r in group if r["video"]==v]) for v in videos])
            stats[key] = float(values.mean())
            if key in ("headroom","shared_gain","cross_gain","tie_headroom","tie_cross_gain"):
                stats[key+"_ci"] = np.quantile(values[idx].mean(axis=1),[.025,.975]).tolist()
        assert np.isclose(stats["full"],original[split]["correct_full"])
        assert np.isclose(stats["random"],original[split]["correct_drop_random"])
        print(split,stats)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
