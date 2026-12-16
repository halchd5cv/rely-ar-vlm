"""C24: reverse-score only tied winners. No answers or held scores enter selection."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent/"c23-dev32"))
import screen as c23
from screen import c22


def refine(scores, direction):
    first = {a:x for a,x in scores.items() if a == c22.ends[direction]
             or a.startswith(f"{direction}_")}
    initial = c23.select(first,direction)
    reverse = 1-direction
    extra = {}
    winners = []
    for family,idx in zip(("local","spread"),initial):
        if len(idx) == 1:
            winners.append(idx)
            continue
        endpoint = c22.ends[reverse]
        extra[endpoint] = scores[endpoint]
        names = [f"{reverse}_{family}_{i}" for i in idx]
        extra.update({a:scores[a] for a in names})
        delta = np.array([extra[a]-extra[endpoint] for a in names])
        # Initial distances tie, so ranking by reverse distance suffices.
        d = np.linalg.norm(delta-delta.mean(axis=1,keepdims=True),axis=1)
        winners.append([i for i,x in zip(idx,d) if x == d.max()])
    count = len(first)+len(extra)
    assert count == 17+int(bool(extra))+sum(len(i) for i in initial if len(i)>1)
    assert 17 <= count <= 34
    return initial,winners,count


def video(v,ref):
    old,new = [json.loads((c22.root/f"{run}_dev32/case_{v}.json").read_bytes())["rows"]
               for run in ("c20","c21")]
    qs = sorted({r["question_id"] for r in old})
    for j in (0,1):
        selections = {}
        for q in qs:
            scores = {r["arm"]:np.array(r["logits"],float) for r in old
                      if r["question_id"]==q and r["shift"]==0}
            initial,idx,cost = refine(scores,j)
            r = ref[v,q,j]
            assert initial == [json.loads(r[k]) for k in ("rows","cols")]
            selections[q] = idx,cost
        for q,(idx,cost) in selections.items():
            r = ref[v,q,j]
            rows = {(x["shift"],x["arm"]):x for x in new if x["question_id"]==q and x["shift"]}
            assert len(rows) == 390
            grid = c22.held_grid(rows)
            m = grid[:,:,0]
            h,c = c22.masks(idx)
            gap = ((h-c)*m).sum()
            prior = float(r["gap"])
            if cost == 17:
                assert gap == prior
            transfer = np.mean([((u-w)*m).sum() for p in qs if p!=q
                                for u,w in [c22.masks(selections[p][0])]])
            yield dict(video=v,question=q,split=r["split"],direction=j,rows=idx[0],cols=idx[1],
                       cost=cost,tied=int(any(len(a)>1 for a in idx)),hit=(h*m).sum(),
                       control=(c*m).sum(),gap=gap,vs_c23=gap-prior,vs_c22=gap-float(r["c22_gap"]),
                       transfer=transfer,c23_transfer=float(r["transfer"]),
                       flip_pct=(h*grid[:,:,1]).sum(),accuracy_pp=(h*grid[:,:,3]).sum())


def summarize(rows,n):
    videos = sorted({r["video"] for r in rows})
    assert len(videos)==n and len(rows)==3*n
    counts = Counter(r["cost"] for r in rows)
    stats = dict(cost_histogram=dict(sorted(counts.items())),maximum=max(counts),
                 initial_ties=len(rows)-counts[17],remaining=sum(r["tied"] for r in rows))
    rng = np.random.default_rng(24)
    sample = rng.integers(n,size=(10000,n))
    for key in list(rows[0])[6:]:
        x = np.array([np.mean([r[key] for r in rows if r["video"]==v]) for v in videos])
        stats[key] = float(x.mean())
        if key in ("gap","vs_c23","vs_c22","transfer","accuracy_pp"):
            stats[key+"_ci"] = np.quantile(x[sample].mean(1),[.025,.975]).tolist()
        if key == "gap":
            stats["positive"] = int((x>1e-10).sum())
            if n == 24:
                null = (rng.choice([-1,1],size=(100000,n))*x).mean(1)
                stats["p"] = (1+int((abs(null)>=abs(x.mean())-1e-10).sum()))/100001
    stats["saved_pct"] = 100*(1-stats["cost"]/34)
    return stats


if __name__ == "__main__":
    for run in ("c20","c21"):
        for line in (out.parent/f"{run}-dev32"/"SHA256SUMS").read_text().splitlines():
            digest,name = line.split()
            assert hashlib.sha256((c22.root/f"{run}_dev32"/name).read_bytes()).hexdigest()==digest
    with (c23.out/"questions.csv").open() as f:
        ref = {(r["video"],r["question"],int(r["direction"])):r for r in csv.DictReader(f)}
    records = [r for v in sorted({v for v,q,j in ref}) for r in video(v,ref)]
    assert len(records)==len(ref)==192
    with (out/"questions.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {f"{s}_{j}":summarize([r for r in records if r["split"]==s and r["direction"]==j],n)
               for s,n in (("dev24",24),("replay8",8)) for j in range(2)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    for k,v in summary.items():
        print(k, v if k.startswith("dev") else [v[a] for a in ("cost","maximum","initial_ties","remaining","gap","transfer","positive")])
