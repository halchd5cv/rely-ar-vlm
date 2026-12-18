"""Frozen C36 candidate generator and video-cluster analysis."""
import numpy as np
from research.visual_memory.c35_design import displacement

PROMPTS = (
    "Where does most of this video take place? Begin with a specific place noun.",
    "Name the most prominent visible object or person. Start with its name.",
    "What is the main activity? Begin with a verb ending in -ing.",
    "What changes between the beginning and the end? Start with the subject that changes.",
)
SEEDS = tuple(range(3601, 3609))
TOP = 512


def candidates(idx, n, seeds):
    width = n // 256
    if n%256 or len(idx)!=3500 or idx[0]<0 or idx[-1]>=n or np.any(np.diff(idx)<=0):
        raise ValueError("Invalid frozen STC mask")
    masks = {"full":np.arange(n), "stc":idx}
    # Every variant exchanges exactly 350 STC points in identical temporal quotas.
    counts = np.diff(np.rint(np.linspace(0,350,257)).astype(int))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        changed = np.zeros(n,bool)
        changed[idx] = True
        for t, count in enumerate(counts):
            block = np.arange(t*width,(t+1)*width)
            src = block[changed[block]]
            free = block[~changed[block]]
            if min(len(src),len(free))<count:
                raise ValueError("Insufficient exchange slots")
            changed[rng.choice(src,count,replace=False)] = False
            changed[rng.choice(free,count,replace=False)] = True
        out = np.flatnonzero(changed)
        np.testing.assert_array_equal(out//width,idx//width)
        if len(np.setdiff1d(idx,out))!=350 or any(np.array_equal(out,a) for a in masks.values()):
            raise ValueError("Invalid candidate")
        masks[f"swap{seed}"] = out
    return masks


def distances(probes, keys):
    """Jensen-Shannon divergence on full reference's top tokens plus tail mass."""
    if len(probes)!=len(PROMPTS):
        raise ValueError("Probe count")
    scores = []
    for probe in probes:
        if len(set(probe["ids"]))!=TOP or set(probe["prob"])!=set(keys):
            raise ValueError("Invalid token support")
        p = np.array([probe["prob"][k] for k in keys],float)
        if p.shape!=(len(keys),TOP+1) or not np.isfinite(p).all() or p.min()<0:
            raise ValueError("Invalid probabilities")
        np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-8)
        def entropy(x):
            return -(x*np.log(np.maximum(x,1e-300))).sum(-1)
        scores.append(entropy((p+p[0])/2)-(entropy(p)+entropy(p[0]))/2)
    return dict(zip(keys,np.mean(scores,axis=0).tolist()))


def select(probes, visual, keys):
    scores = distances(probes,keys)
    pool = keys[1:]
    if set(visual)!=set(pool) or not np.isfinite(list(visual.values())).all():
        raise ValueError("Visual control mismatch")
    return dict(lm=min(pool,key=scores.get),far=max(pool,key=scores.get),
                visual=min(pool,key=visual.get),divergence=scores)


def video_metrics(case):
    rows = list(case["scores"].values())
    selection = case["selection"]
    pool = list(case["masks"])[1:]
    def acc(key):
        return float(np.mean([row[key]["gap"]>0 for row in rows]))
    def drift(key):
        return float(np.mean([displacement(row["full"],row[key]) for row in rows]))
    lm = selection["lm"]
    # Mechanism contrast excludes STC so both extremes have identical swap counts.
    order = sorted(pool[1:],key=selection["divergence"].get)
    chosen = acc(lm)
    uniform = float(np.mean([acc(k) for k in pool]))
    return dict(far_minus_near_drift=drift(order[-1])-drift(order[0]),
                mean_minus_lm_drift=float(np.mean([drift(k) for k in pool]))-drift(lm),
                lm_minus_stc_pp=100*(chosen-acc("stc")),
                lm_minus_uniform_pp=100*(chosen-uniform),
                lm_minus_visual_pp=100*(chosen-acc(selection["visual"])),
                shared_oracle_pp=100*max(acc(k) for k in pool),
                stc_pp=100*acc("stc"),lm_pp=100*chosen,full_pp=100*acc("full"))


def summary(cases):
    videos = {c["video"]:video_metrics(c) for c in sorted(cases,key=lambda c:c["video"])
              if c["split"]=="dev24"}
    if len(videos)!=24:
        raise ValueError("Incomplete dev24")
    names = list(next(iter(videos.values())))[:5]
    x = np.array([[row[k] for k in names] for row in videos.values()])
    rng = np.random.default_rng(3601)
    boots = x[rng.integers(len(x),size=(20000,len(x)))].mean(1)
    signs = rng.choice([-1,1],size=(99999,len(x)))
    p = (1+(np.abs(signs @ x)>=np.abs(x.sum(0))-1e-9).sum(0))/100000
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    tests = {k:dict(mean=float(x[:,i].mean()),ci95=np.quantile(boots[:,i],[.025,.975]).tolist(),
                    holm=float(adj[i])) for i,k in enumerate(names)}
    return dict(tests=tests,dev24=videos)
