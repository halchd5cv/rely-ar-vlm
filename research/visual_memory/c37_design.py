"""Visual-only candidates and teacher rank distillation for C37."""
from pathlib import Path
import json
import numpy as np
from research.visual_memory import c34_inputs, c36_design as teacher

TRAIN = {v:t for v,t in c34_inputs.TARGETS.items() if t["split"]=="dev24"}
TEST = json.loads(Path(__file__).with_name("c37_transfer.json").read_bytes())
FEATURES = ("mean_error","tail_error","max_error","miss","tail_miss","backup_gap",
            "redundancy","mean_affinity","spatial_std","first_quarter","last_quarter",
            "temporal_change","exchange_fraction")


def cohort(smoke):
    if len(TRAIN)!=24 or len(TEST)!=32 or set(TRAIN)&set(TEST):
        raise ValueError("Invalid video split")
    groups = {**TRAIN,**TEST}
    if len({t["frames"] for t in groups.values()})!=56:
        raise ValueError("Duplicate frame hashes")
    if smoke:
        return {v:groups[v] for v in sorted(TRAIN)[:2]+sorted(TEST)[:1]}
    return groups


def candidates(idx, sim):
    if sim.ndim!=3 or sim.shape[0]!=256 or sim.shape[1]!=sim.shape[2] or not np.isfinite(sim).all():
        raise ValueError("Invalid Gram matrix")
    width = sim.shape[1]
    masks = teacher.candidates(idx,256*width,teacher.SEEDS)
    # Retain the exact C36 pool, plus 12 multiscale and four geometry-guided alternatives.
    specs = [(pct,"random",i) for pct in (5,20,40) for i in range(4)]
    specs += [(pct,mode,0) for pct in (10,20) for mode in ("novel","central")]
    blocks = []
    for t,gram in enumerate(sim):
        kept = idx[idx//width==t]%width
        free = np.setdiff1d(np.arange(width),kept)
        sub = gram[np.ix_(kept,kept)].copy()
        np.fill_diagonal(sub,-np.inf)
        redundant = kept[np.argsort(-sub.max(1),kind="stable")]
        novel = free[np.argsort(gram[np.ix_(free,kept)].max(1),kind="stable")]
        central = free[np.argsort(-gram[free].mean(1,dtype=float),kind="stable")]
        blocks.append((kept,free,redundant,novel,central))
    for j,(pct,mode,rep) in enumerate(specs):
        rng = np.random.default_rng(3700+j)
        quotas = np.diff(np.rint(np.linspace(0,35*pct,257)).astype(int))
        pieces = []
        for t,(kept,free,redundant,novel,central) in enumerate(blocks):
            k = quotas[t]
            if min(len(kept),len(free))<k:
                raise ValueError("Insufficient exchange slots")
            if mode=="random":
                remove,add = rng.permutation(kept),rng.permutation(free)
            else:
                remove,add = redundant,novel if mode=="novel" else central
            pieces.append(t*width+np.sort(np.r_[np.setdiff1d(kept,remove[:k]),add[:k]]))
        out = np.concatenate(pieces)
        np.testing.assert_array_equal(out//width,idx//width)
        if len(np.setdiff1d(out,idx))!=35*pct or any(np.array_equal(out,a) for a in masks.values()):
            raise ValueError("Wrong or duplicate candidate")
        masks[f"{mode}_{pct}_{rep}"] = out
    return masks


def describe(sim,masks):
    """13 scalars per mask. No prompts, logits or item metadata."""
    width = sim.shape[1]
    gram = sim.astype(np.float64)
    result = {}
    for key,idx in masks.items():
        if key=="full":
            continue
        chosen = np.zeros((256,width),bool)
        chosen.flat[idx] = True
        weights = chosen/chosen.sum(1,keepdims=True)
        diff = weights-1/width
        err = np.einsum("ti,tij,tj->t",diff,gram,diff)
        scores = np.where(chosen[:,None,:],gram,-np.inf)
        top = np.partition(scores,-2,axis=2)[:,:,-2:]
        miss = 1-top[:,:,1]
        result[key] = [err.mean(),np.quantile(err,.9),err.max(),miss.mean(),np.quantile(miss,.9),
                       (top[:,:,1]-top[:,:,0]).mean(),np.einsum("ti,tij,tj->t",weights,gram,weights).mean(),
                       gram.mean(2)[chosen].mean(),chosen.mean(0).std(),err[:64].mean(),err[-64:].mean(),
                       np.abs(np.diff(err)).mean(),len(np.setdiff1d(idx,masks["stc"]))/3500]
    return {k:np.asarray(x).tolist() for k,x in result.items()}


def matrix(features):
    x = np.array(list(features.values()),float)
    if x.shape not in ((25,len(FEATURES)),(9,len(FEATURES))) or not np.isfinite(x).all():
        raise ValueError("Bad candidate feature matrix")
    return (x-x.mean(0))/np.maximum(x.std(0),1e-9)


def ranks(values):
    # Midranks, 0 is best. Ties share a target.
    a = np.asarray(values)
    delta = a[:,None]-a[None,:]
    return ((delta>0).sum(1)+.5*((delta==0).sum(1)-1))/(len(a)-1)


def fit(examples):
    """Minimize mean squared centered rank error + 0.1 * ||w||^2."""
    rng = np.random.default_rng(3701)
    xs,ys = [],[]
    for v in sorted(examples):
        if v not in TRAIN:
            raise ValueError("Test example in training")
        features, divergences = examples[v]
        xs.append(matrix(features))
        y = ranks([divergences[k] for k in features])-.5
        ys.append(np.column_stack([y,rng.permutation(y)]))
    x,y = np.vstack(xs),np.vstack(ys)
    w = np.linalg.solve(x.T@x/len(x)+.1*np.eye(x.shape[1]),x.T@y/len(x))
    return dict(train=sorted(examples),features=list(FEATURES),weights=w.tolist())


def choose(features,model):
    pred = matrix(features) @ np.array(model["weights"])
    names = list(features)
    small = matrix({k:features[k] for k in names[:9]}) @ np.array(model["weights"])[:,0]
    return dict(student=names[pred[:,0].argmin()],shuffled=names[pred[:,1].argmin()],
                small=names[small.argmin()],visual=min(names,key=lambda k:features[k][0]),
                prediction=pred[:,0].tolist())


def metrics(case):
    choice = case["choice"]
    names = list(case["features"])
    student = choice["student"]
    rows = list(case["scores"].values())
    acc = {k:float(np.mean([row[k]["gap"]>0 for row in rows])) for k in case["masks"]}
    js = case["teacher"]
    rank = ranks([js[k] for k in names])
    gain = lambda value: 100*(acc[student]-value)
    return dict(rank_gain=float(.5-rank[names.index(student)]),
                vs_stc_pp=gain(acc["stc"]),vs_random_pp=gain(np.mean([acc[k] for k in names])),
                vs_shuffled_pp=gain(acc[choice["shuffled"]]),vs_visual_pp=gain(acc[choice["visual"]]),
                vs_small_pp=gain(acc[choice["small"]]),student=acc[student],stc=acc["stc"],
                teacher=acc[min(names,key=js.get)],full=acc["full"],
                oracle=max(acc[k] for k in names),small_oracle=max(acc[k] for k in names[:9]))


def summary(cases):
    videos = {v:metrics(cases[v]) for v in sorted(TEST)}
    names = ["rank_gain","vs_stc_pp","vs_random_pp","vs_shuffled_pp","vs_visual_pp","vs_small_pp"]
    x = np.array([[row[k] for k in names] for row in videos.values()])
    rng = np.random.default_rng(3702)
    boots = x[rng.integers(len(x),size=(20000,len(x)))].mean(1)
    signs = rng.choice([-1,1],size=(99999,len(x)))
    p = (1+(np.abs(signs@x)>=np.abs(x.sum(0))-1e-9).sum(0))/100000
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    tests = {k:dict(mean=float(x[:,i].mean()),ci95=np.quantile(boots[:,i],[.025,.975]).tolist(),
                    holm=float(adj[i])) for i,k in enumerate(names)}
    return dict(tests=tests,videos=videos)
