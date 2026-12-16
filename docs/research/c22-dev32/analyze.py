"""C22 offline screen. Only four shift-zero scores per arm enter selection."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
root = out.parents[2]/"research/results/baselines_2026"
ends = ("equal_c1_p2", "equal_c3_p2")


def select(scores):
    winners = []
    for family in ("local", "spread"):
        # Mean of two norms, not norm of the averaged bidirectional change.
        delta = np.array([[scores[f"{j}_{family}_{i}"] - scores[a]
                           for j,a in enumerate(ends)] for i in range(8)])
        centered = delta - delta.mean(axis=-1, keepdims=True)
        sensitivity = np.linalg.norm(centered, axis=-1).mean(axis=1)
        winners.append(np.flatnonzero(sensitivity == sensitivity.max()).tolist())
    return winners


def masks(indices):
    u,v = [np.isin(np.arange(8), idx)/len(idx) for idx in indices]
    hit = np.outer(u,v)
    control = (np.outer(u,1-v)+np.outer(1-u,v))/14
    assert np.isclose(hit.sum(),1) and np.isclose(control.sum(),1)
    return hit,control


def held_grid(rows):
    grid = np.zeros((8,8,4))
    for i,k in np.ndindex(8,8):
        for j,a in enumerate(ends):
            for s in (1,2,3):
                x,y = rows[s,a],rows[s,f"{j}_cell_{i}_{k}"]
                flip = x["pred"] != y["pred"]
                clean = all(r["logits"].count(max(r["logits"])) == 1 for r in (x,y))
                grid[i,k] += [abs(y["margin"]-x["margin"]),100*flip,
                              100*(flip and clean),100*(y["correct"]-x["correct"])]
    return grid/6


def analyze(v, old, new, reference):
    selected = {}
    for q in sorted({r["question_id"] for r in old}):
        scores = {r["arm"]:np.asarray(r["logits"],float) for r in old
                  if r["question_id"] == q and r["shift"] == 0}
        assert len(scores) == 34
        selected[q] = select(scores)
        assert selected[q] == select({a:x+n for n,(a,x) in enumerate(scores.items())})
    assert len(selected) == 3
    for q,idx in selected.items():
        rows = {(r["shift"],r["arm"]):r for r in new if r["question_id"] == q and r["shift"]}
        assert len(rows) == 390
        grid = held_grid(rows)
        margin = grid[:,:,0]
        hit,ctrl = masks(idx)
        ref = reference[v,q]
        orig,other = masks([json.loads(ref[k]) for k in ("rows","cols")])
        baseline = ((orig-other)*margin).sum()
        assert np.isclose(baseline,float(ref["abs_margin_gap"]))
        assert np.isclose((orig*margin).sum(),float(ref["abs_margin_hit"]))
        transfer = np.mean([((h-c)*margin).sum() for p,indices in selected.items()
                            if p != q for h,c in [masks(indices)]])
        gap = ((hit-ctrl)*margin).sum()
        rec = dict(video=v,split=ref["split"],question=q,rows=idx[0],cols=idx[1],
                   tied=int(any(len(a)>1 for a in idx)),gap=gap,random=margin.mean(),
                   vs_random=(hit*margin).sum()-margin.mean(),c21_gap=baseline,
                   vs_c21=gap-baseline,transfer=transfer,same_minus_transfer=gap-transfer)
        for i,name in enumerate(("margin","flip_pct","clean_pct","accuracy_pp")):
            for label,mask in (("hit",hit),("ctrl",ctrl)):
                rec[label+"_"+name] = (mask*grid[:,:,i]).sum()
        yield rec


def main():
    for run in ("c20","c21"):
        for line in (out.parent/f"{run}-dev32"/"SHA256SUMS").read_text().splitlines():
            digest,name = line.split()
            assert hashlib.sha256((root/f"{run}_dev32"/name).read_bytes()).hexdigest() == digest
    with (out.parent/"c21-dev32/audit_questions.csv").open() as f:
        ref = {(r["video"],r["question"]):r for r in csv.DictReader(f)}
    records = []
    for v in sorted({v for v,q in ref}):
        old,new = [json.loads((root/f"{run}_dev32/case_{v}.json").read_bytes())["rows"]
                   for run in ("c20","c21")]
        records.extend(analyze(v,old,new,ref))
    assert len(records) == len(ref) == 96
    with (out/"questions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {}
    for split,n in (("dev24",24),("replay8",8)):
        subset = [r for r in records if r["split"] == split]
        videos = sorted({r["video"] for r in subset})
        assert len(videos) == n and len(subset) == n*3
        stats = summary[split] = dict(tied_questions=sum(r["tied"] for r in subset))
        rng = np.random.default_rng(22)
        sample = rng.integers(n,size=(10000,n))
        for key in list(records[0])[6:]:
            x = np.array([np.mean([r[key] for r in subset if r["video"] == v]) for v in videos])
            stats[key] = float(x.mean())
            if key in ("gap","vs_random","vs_c21","transfer","same_minus_transfer","hit_accuracy_pp"):
                stats[key+"_ci"] = np.quantile(x[sample].mean(1),[.025,.975]).tolist()
            if key == "gap":
                stats["positive"] = int((x>1e-10).sum())
                stats["drop_max"] = float((x.sum()-x.max())/(n-1))
                if split == "dev24":
                    null = (rng.choice([-1,1],size=(100000,n))*x).mean(1)
                    stats["p"] = (1+int((abs(null)>=abs(x.mean())-1e-10).sum()))/100001
        print(split,stats)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
