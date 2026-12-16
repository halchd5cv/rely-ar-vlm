"""C23: freeze direction 0 for screening, replicate with 1, evaluate both as in C22."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent/"c22-dev32"))
import analyze as c22


def select(scores, j):
    assert len(scores) == 17
    x = scores[c22.ends[j]]
    result = []
    for family in ("local", "spread"):
        delta = np.array([scores[f"{j}_{family}_{i}"] - x for i in range(8)])
        dist = np.linalg.norm(delta-delta.mean(axis=1, keepdims=True), axis=1)
        # Independent check via all six pairwise option differences.
        pairs = sum((delta[:,a]-delta[:,b])**2 for a in range(4) for b in range(a))/4
        top = np.flatnonzero(dist == dist.max()).tolist()
        assert top == np.flatnonzero(pairs == pairs.max()).tolist()
        result.append(top)
    return result


def run_video(v, ref):
    old,new = [json.loads((c22.root/f"{run}_dev32/case_{v}.json").read_bytes())["rows"]
               for run in ("c20","c21")]
    qs = sorted({r["question_id"] for r in old})
    assert len(qs) == 3
    grids = {}
    for q in qs:
        rows = {(r["shift"],r["arm"]):r for r in new if r["question_id"] == q and r["shift"]}
        assert len(rows) == 390
        grids[q] = c22.held_grid(rows)
    for j,endpoint in enumerate(c22.ends):
        choices = {}
        for q in qs:
            scores = {r["arm"]:np.array(r["logits"],float) for r in old
                      if r["question_id"] == q and r["shift"] == 0
                      and (r["arm"] == endpoint or r["arm"].startswith(f"{j}_"))}
            choices[q] = select(scores,j)
        for q,idx in choices.items():
            r = ref[v,q]
            grid = grids[q]
            m = grid[:,:,0]
            h,c = c22.masks(idx)
            u,w = c22.masks([json.loads(r[k]) for k in ("rows","cols")])
            baseline = ((u-w)*m).sum()
            assert np.isclose(baseline,float(r["gap"]))
            gap = ((h-c)*m).sum()
            transfer = np.mean([((a-b)*m).sum() for p in qs if p != q
                                for a,b in [c22.masks(choices[p])]])
            single = []
            for pos in (0,-1):
                a,b = c22.masks([[axis[pos]] for axis in idx])
                single.append(((a-b)*m).sum())
            yield dict(video=v,question=q,split=r["split"],direction=j,rows=idx[0],cols=idx[1],
                       tied=int(any(len(x)>1 for x in idx)),gap=gap,c22_gap=baseline,
                       vs_c22=gap-baseline,transfer=transfer,c22_transfer=float(r["transfer"]),
                       hit=(h*m).sum(),control=(c*m).sum(),random=m.mean(),
                       flip_pct=(h*grid[:,:,1]).sum(),control_flip_pct=(c*grid[:,:,1]).sum(),
                       accuracy_pp=(h*grid[:,:,3]).sum(),first=single[0],last=single[1])


def summarize(rows,n):
    videos = sorted({r["video"] for r in rows})
    assert len(videos) == n and len(rows) == n*3
    rng = np.random.default_rng(23)
    sample = rng.integers(n,size=(10000,n))
    stats = dict(ties=sum(r["tied"] for r in rows))
    for k in list(rows[0])[7:]:
        x = np.array([np.mean([r[k] for r in rows if r["video"] == v]) for v in videos])
        stats[k] = float(x.mean())
        if k in ("gap","transfer","vs_c22","accuracy_pp"):
            stats[k+"_ci"] = np.quantile(x[sample].mean(1),[.025,.975]).tolist()
        if k == "gap":
            stats["positive"] = int((x>1e-10).sum())
            stats["drop_max"] = float((x.sum()-x.max())/(n-1))
            if n == 24:
                null = (rng.choice([-1,1],size=(100000,n))*x).mean(1)
                stats["p"] = (1+int((abs(null)>=abs(x.mean())-1e-10).sum()))/100001
    stats["ratio"] = stats["gap"]/stats["c22_gap"]
    return stats


def main():
    for run in ("c20","c21"):
        for line in (out.parent/f"{run}-dev32"/"SHA256SUMS").read_text().splitlines():
            digest,name = line.split()
            assert hashlib.sha256((c22.root/f"{run}_dev32"/name).read_bytes()).hexdigest() == digest
    with (c22.out/"questions.csv").open() as f:
        ref = {(r["video"],r["question"]):r for r in csv.DictReader(f)}
    records = [r for v in sorted({v for v,q in ref}) for r in run_video(v,ref)]
    assert len(records) == 192
    with (out/"questions.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {f"{s}_{j}":summarize([r for r in records if r["split"]==s and r["direction"]==j],n)
               for s,n in (("dev24",24),("replay8",8)) for j in range(2)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    for key,value in summary.items():
        print(key,value)


if __name__ == "__main__":
    main()
