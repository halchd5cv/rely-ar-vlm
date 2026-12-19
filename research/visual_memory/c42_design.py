"""Diagnostic evidence windows and deployable anchor selection are separate."""
import numpy as np
from research.visual_memory import c41_eval as ev

MODES = ("blind","query")
ORACLE = ("both","high","random","low")


def extra(plan,key):
    """Ablate anchor affinity under the same redundancy penalty and candidate rules."""
    sim = np.asarray(plan["sim"])
    priority = np.asarray(plan["priority"])
    width = len(priority)//256
    core = np.asarray(plan["core"])
    reps = ev.design.medoids(sim)
    order = reps[np.argsort(-np.asarray(plan["salience"][key])[reps],kind="stable")]
    anchors = order[:16]
    out = {}
    for method in ("diverse","contrast"):
        chosen = []
        for a in anchors:
            distant = [t for t in order[16:] if t not in chosen and abs(t-a)>=12]
            pool = [t for t in distant if sim[a,t]<.98] or distant
            others = [t for t in anchors if t!=a]+chosen
            # Contrast = affinity to this anchor minus strongest competing similarity.
            penalty = sim[np.ix_(pool,others)].max(axis=1)
            score = sim[a,pool]-penalty if method=="contrast" else -penalty
            chosen.append(pool[int(score.argmax())])
        pieces = [core]
        for t in list(anchors)+chosen:
            free = np.setdiff1d(np.arange(t*width,(t+1)*width),core)
            pieces.append(free[np.argsort(-priority[free],kind="stable")[:40]])
        out[method] = np.sort(np.concatenate(pieces))
    return out


def deploy(plan,qid):
    masks = ev.masks(plan,qid)
    for tag,key in zip(MODES,("blind",qid)):
        for method,idx in extra(plan,key).items():
            masks[tag+"_"+method] = idx
    return masks


def diagnostic(plan,row):
    """Keep both scenes intact. Match background token counts per temporal stratum."""
    sim = np.asarray(plan["sim"])
    width = len(plan["priority"])//256
    both = np.concatenate(ev.regions(row,width))
    frames = np.unique(both//width)
    background = np.setdiff1d(np.arange(256),frames)
    affinity = sim[:,frames].max(axis=1)
    rng = np.random.default_rng(42000+int(row["id"][3:]))
    parts = {name:[both] for name in ORACLE[1:]}
    remaining = 3500-len(both)
    if remaining<=0:
        raise ValueError("Evidence exceeds budget")
    for j in range(16):
        pool = background[background//16==j]
        quota = (j+1)*remaining//16-j*remaining//16
        if len(pool)*width < quota:
            raise ValueError("Not enough context")
        spatial = rng.permutation(width)
        for name,order in (("high",pool[np.argsort(-affinity[pool],kind="stable")]),
                           ("low",pool[np.argsort(affinity[pool],kind="stable")]),
                           ("random",rng.permutation(pool))):
            parts[name].append((order[:,None]*width+spatial).ravel()[:quota])
    return dict(both=both,**{name:np.sort(np.concatenate(xs)) for name,xs in parts.items()})


def masks(plan,row):
    result = deploy(plan,row["id"])
    result.update(diagnostic(plan,row))
    n = len(plan["priority"])
    for name,x in result.items():
        if (not np.all(np.diff(x)>0) or x[0]<0 or x[-1]>=n or
                (name not in ("full","both") and len(x)!=3500)):
            raise ValueError("Invalid C42 selection "+name)
    return result
