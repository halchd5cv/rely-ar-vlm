"""Pair distant keyframes under a single global memory budget."""
import numpy as np
from research.visual_memory.c33_binding import metric

MODES = ("single","pair","sham")
ARMS = ["stc"]+[f"{mode}_{kind}" for mode in ("blind","query") for kind in MODES]


def medoids(sim):
    # 64 contiguous segments by complete greedy merging of the most similar neighbors.
    # Each segment is represented by the observed frame closest to its centroid.
    blocks = [[i] for i in range(256)]
    edges = np.diag(sim,1)
    for edge in np.argsort(-edges,kind="stable")[:192]:
        j = next(i for i,g in enumerate(blocks) if g[-1]==edge)
        blocks[j:j+2] = [blocks[j]+blocks[j+1]]
    return np.array([g[int(sim[np.ix_(g,g)].sum(1).argmax())] for g in blocks])


def allocate(sim, salience, core, width, priority):
    reps = medoids(sim)
    order = reps[np.argsort(-salience[reps],kind="stable")]
    anchors = order[:16]
    slots = {}
    for method in MODES:
        partners = []
        for anchor in anchors:
            free = [int(j) for j in order[16:] if j not in partners]
            if method=="single":
                selected = free[0]
            else:
                distant = [j for j in free if abs(j-anchor)>=12]
                if not distant:
                    raise ValueError("No distant candidate")
                # Shared visual context helps link events. Exclude near-duplicate views.
                candidates = [j for j in distant if sim[anchor,j]<.98] or distant
                if method=="pair":
                    selected = max(candidates,key=lambda j:sim[anchor,j])
                else:
                    selected = candidates[np.random.default_rng(3900+int(anchor)).integers(len(candidates))]
            partners.append(selected)
        keys = list(map(int,anchors))+partners
        if len(set(keys))!=32:
            raise ValueError("Duplicate keyframe")
        pieces = [core]
        for t in keys:
            free = np.setdiff1d(np.arange(t*width,(t+1)*width),core)
            if len(free)<40:
                raise ValueError("Insufficient grid capacity")
            pieces.append(free[np.argsort(-priority[free],kind="stable")[:40]])
        idx = np.sort(np.concatenate(pieces))
        if len(np.unique(idx))!=3500 or len(idx)!=3500:
            raise ValueError("Budget mismatch")
        slots[method] = dict(idx=idx.tolist(),keys=keys)
    return slots


def classify(row):
    # Strict correct after mapping cyclic logits back to the semantic options.
    return int(row["gap"]>0)


def summarize(cases):
    records = []
    for case in cases:
        for q,item in case["questions"].items():
            rows = item["scores"]
            answer = item["answer"]
            for r in rows.values():
                check = metric(r["logits"],answer)
                if any(check[k]!=r[k] for k in check):
                    raise ValueError("Score mismatch")
            eligible = bool(classify(rows["both"]) and not any(
                classify(rows[k]) for k in ("only_a","only_b","text","neither")))
            for arm in ARMS:
                before,after = classify(rows["full"]),classify(rows[arm])
                records.append(dict(video=case["video"],question=q,eligible=eligible,kind=item["kind"],arm=arm,
                                    full=before,compressed=after,transition=f"{before}->{after}",
                                    full_gap=rows["full"]["gap"],compressed_gap=rows[arm]["gap"],
                                    full_pred=rows["full"]["pred"],compressed_pred=rows[arm]["pred"],
                                    retained=item["retained"][arm],
                                    gaps={k:rows[k]["gap"] for k in ("text","only_a","only_b","both","without_a","without_b","neither")}))
    summary = {}
    for subset in ("binding","dual_binding","joint","dual_joint"):
        summary[subset] = {}
        for arm in ARMS:
            subset_rows = [r for r in records if r["arm"]==arm and r["kind"]==subset.split("_")[-1]
                           and (not subset.startswith("dual") or r["eligible"])]
            table = [[sum(r["full"]==i and r["compressed"]==j for r in subset_rows)
                      for j in (1,0)] for i in (1,0)]
            n = len(subset_rows)
            summary[subset][arm] = dict(matrix=table,n=n,full=sum(table[0])/n if n else None,
                compressed=(table[0][0]+table[1][0])/n if n else None)
    return dict(order=["correct","wrong"],matrices=summary,
                flips=[r for r in records if r["full"]!=r["compressed"]],records=records)
