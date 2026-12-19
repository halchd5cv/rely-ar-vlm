"""C43. Selection receives only a frozen visual plan and question id."""
import numpy as np
from research.visual_memory import c39_links, c42_design

BASE = ("full","stc","query_single","query_pair","query_sham","query_diverse","query_contrast")
ARMS = (*BASE,"ours","matched","shift")


def choose(sim,anchors,single,partners):
    # D(a,j) > 0 iff a is the unique best anchor for nominee j.
    affinity = sim[np.ix_(anchors,partners)]

    def gate(rows):
        scores = affinity.copy()
        cols = np.arange(len(rows))
        own = scores[rows,cols].copy()
        scores[rows,cols] = -np.inf
        keep = partners[own > scores.max(axis=0)].tolist()
        return (keep+[int(t) for t in single if t not in keep])[:16]

    rows = np.arange(16)
    ours = gate(rows)
    inside = [t for t in ours if t in single]
    outside = [int(t) for t in partners if t not in single]
    # Hold the deleted set fixed, vary only which k new grids are admitted.
    return dict(ours=ours,matched=outside[:16-len(inside)]+inside,shift=gate(np.roll(rows,1)))


def masks(plan,qid):
    sim = np.asarray(plan["sim"])
    priority = np.asarray(plan["priority"])
    width = len(priority)//256
    core = np.asarray(plan["core"])
    old = c39_links.allocate(sim,np.asarray(plan["salience"][qid]),core,width,priority)
    keys = {"query_"+k:v["keys"] for k,v in old.items()}
    result = dict(full=np.arange(len(priority)),stc=np.asarray(plan["stc"]))
    result.update({"query_"+k:np.asarray(v["idx"]) for k,v in old.items()})
    result.update({"query_"+k:v for k,v in c42_design.extra(plan,qid).items()})
    anchors = keys["query_pair"][:16]
    single = np.array(keys["query_single"][16:])
    partners = np.array(keys["query_pair"][16:])
    for name,tail in choose(sim,anchors,single,partners).items():
        keys[name] = anchors+tail
        pieces = [core]
        for t in keys[name]:
            free = np.setdiff1d(np.arange(t*width,(t+1)*width),core)
            pieces.append(free[np.argsort(-priority[free],kind="stable")[:40]])
        result[name] = np.sort(np.concatenate(pieces))
    for name,idx in result.items():
        if (not np.all(np.diff(idx)>0) or idx[0]<0 or idx[-1]>=len(priority)
                or (name!="full" and len(idx)!=3500)):
            raise ValueError("Invalid grid selection "+name)
    return result,keys
