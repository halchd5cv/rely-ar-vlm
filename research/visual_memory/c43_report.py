"""Paired estimates on all questions, with videos as bootstrap units."""
import numpy as np
from research.visual_memory import c41
from research.visual_memory.c43_design import ARMS


def evidence(keys,windows):
    single = set(keys["query_single"])
    return {k:dict(k=len(set(v)-single),
                   both=all(any(i<=t<=j for t in v) for i,j in windows))
            for k,v in keys.items()}


def group(rows):
    common = [r for r in rows if None not in r["correct"].values()]
    accuracy = {}
    for arm in ARMS:
        labels = [r["correct"][arm] for r in rows]
        n = len(rows)-labels.count(None)
        accuracy[arm] = dict(correct=labels.count(1),resolved=n,
            accuracy=labels.count(1)/n if n else None,
            common=sum(r["correct"][arm] for r in common)/len(common) if common else None)
    return dict(n=len(rows),common_n=len(common),accuracy=accuracy)


def summarize(rows,manual=False):
    groups = dict(all=group(rows),dual=group([r for r in rows if r["split"]!="other"]),
                  strict=group([r for r in rows if r["split"]=="strict"]))
    evidence_stats = {}
    for arm in rows[0]["evidence"]:
        flags = [(r["evidence"]["query_single"]["both"],r["evidence"][arm]["both"]) for r in rows]
        evidence_stats[arm] = dict(both=sum(y for x,y in flags),
            gained=flags.count((False,True)),lost=flags.count((True,False)),
            mean_k=sum(r["evidence"][arm]["k"] for r in rows)/len(rows))
    videos,idx = np.unique([r["video"] for r in rows],return_inverse=True)
    draws = np.random.default_rng(43).integers(len(videos),size=(10000,len(videos)))
    denom = np.bincount(idx)[draws].sum(axis=1)
    comparisons = {}
    for arm in ARMS:
        if arm=="ours":
            continue
        pairs = [(r["correct"][arm],r["correct"]["ours"]) for r in rows]
        table = c41.matrix(pairs)
        for flip,label in [((0,1),"wins"),((1,0),"losses")]:
            table[label] = [r["id"] for r,p in zip(rows,pairs) if p==flip]
        table["net_resolved"] = len(table["wins"])-len(table["losses"])
        # Identical answers share a blinded label, even if unresolved.
        for bound,u in (("lower",0),("upper",1)):
            delta = [0 if r["review_ids"][arm]==r["review_ids"]["ours"] else
                     (y if y is not None else u)-(x if x is not None else 1-u)
                     for r,(x,y) in zip(rows,pairs)]
            totals = np.bincount(idx,weights=delta)
            samples = totals[draws].sum(axis=1)/denom
            table[bound] = dict(delta=sum(delta)/len(rows),ci95=np.percentile(samples,[2.5,97.5]).tolist())
        comparisons[arm] = table
    passed = evidence_stats["ours"]["lost"]<6 and all(
        v["lower"]["delta"]>0 and v["lower"]["ci95"][0]>0
        for k,v in comparisons.items() if k!="full")
    return dict(groups=groups,evidence=evidence_stats,baseline_to_ours=comparisons,
                order=["correct","wrong"],development_pass=passed if manual else None,records=rows)
