"""C38 query-free kernel mean matching at the original per-grid STC budget."""
import heapq
import json
from pathlib import Path
import numpy as np
from research.visual_memory import c37_design as previous

MLVU = json.loads(Path(__file__).with_name("c38_mlvu.json").read_bytes())
MATCH = (3801,3802,3803)
LIMIT = 1400


def cohort(smoke):
    source = dict(sorted(previous.TEST.items()))
    target = MLVU["videos"]
    if smoke:
        source = dict(list(source.items())[:1])
        target = {k:v for k,v in target.items() if k.endswith("_01") and v["task"] in ("plotQA","count")}
    return {**source,**target}


def exchange(gram, idx, second=True, adaptive=True):
    """Take the largest feasible decrease in squared MMD, one swap at a time."""
    width = gram.shape[1]
    kernel = gram.astype(float)
    if second:
        kernel = (kernel + kernel**2)/2
    chosen = np.zeros((256,width),bool)
    chosen.flat[idx] = True
    remove, insert = chosen.copy(), ~chosen
    count = chosen.sum(1)
    diff = chosen/count[:,None]-1/width
    grad = np.einsum("tij,tj->ti",kernel,diff)
    initial = np.sum(grad*diff,axis=1)
    limits = np.minimum(count,width-count) if adaptive else np.diff(np.rint(np.linspace(0,LIMIT,257)).astype(int))
    changes = np.zeros(256,int)
    heap = []

    def offer(t):
        if changes[t]>=limits[t]:
            return
        a,b = np.flatnonzero(remove[t]),np.flatnonzero(insert[t])
        if not len(a) or not len(b):
            return
        k = kernel[t]
        # d' = d + (e_b-e_a)/count. Evaluate all feasible (a,b) without re-encoding.
        delta = 2*(grad[t,b][None,:]-grad[t,a,None])/count[t]
        delta += (k[a,a,None]+k[b,b][None,:]-2*k[np.ix_(a,b)])/count[t]**2
        i,j = np.unravel_index(delta.argmin(),delta.shape)
        if delta[i,j] < -1e-12:
            heapq.heappush(heap,(float(delta[i,j]),t,int(a[i]),int(b[j])))

    for t in range(256):
        offer(t)
    for _ in range(LIMIT):
        if not heap:
            break
        _,t,a,b = heapq.heappop(heap)
        remove[t,a] = insert[t,b] = False
        chosen[t,a],chosen[t,b] = False,True
        changes[t] += 1
        grad[t] += (kernel[t,b]-kernel[t,a])/count[t]
        offer(t)
    diff = chosen/count[:,None]-1/width
    final = np.einsum("ti,tij,tj->t",diff,kernel,diff)
    if np.any(final>initial+1e-10):
        raise ValueError("Distribution loss increased")
    selected = np.flatnonzero(chosen)
    np.testing.assert_array_equal(selected//width,idx//width)
    return selected,dict(initial=float(initial.mean()),final=float(final.mean()),changes=changes.tolist())


def controls(idx,gram,main,stats):
    width = gram.shape[1]
    pool = previous.candidates(idx,gram)
    # Reproduce the exact C37 visual criterion, including the original reduction order.
    features = previous.describe(gram,pool)
    visual = min(features,key=lambda k:features[k][0])
    keys = ["full","stc"]+[f"random_40_{i}" for i in range(4)]
    arms = {k:pool[k] for k in keys}
    arms["c37"] = pool[visual]
    arms["adaptive"] = main
    diagnostics = {"adaptive":stats,"c37_choice":visual}
    for name,second,adaptive in (("linear",False,True),("fixed",True,False)):
        arms[name],diagnostics[name] = exchange(gram,idx,second,adaptive)
    for seed in MATCH:
        rng = np.random.default_rng(seed)
        mask = np.zeros(256*width,bool)
        mask[idx] = True
        for t,n in enumerate(stats["changes"]):
            block = np.arange(t*width,(t+1)*width)
            kept,free = block[mask[block]],block[~mask[block]]
            mask[rng.choice(kept,n,replace=False)] = False
            mask[rng.choice(free,n,replace=False)] = True
        arms[f"matched_{seed}"] = np.flatnonzero(mask)
    for name,a in arms.items():
        if name!="full":
            np.testing.assert_array_equal(a//width,idx//width)
            if len(np.unique(a))!=3500:
                raise ValueError("Non-unique mask")
        if name.startswith("matched"):
            np.testing.assert_array_equal(np.bincount(np.setdiff1d(a,idx)//width,minlength=256),stats["changes"])
    return arms,diagnostics


def metrics(case):
    rows = list(case["scores"].values())
    acc = {k:float(np.mean([row[k]["gap"]>0 for row in rows])) for k in case["masks"]}
    acc["random40"] = float(np.mean([acc[f"random_40_{i}"] for i in range(4)]))
    acc["matched"] = float(np.mean([acc[f"matched_{s}"] for s in MATCH]))
    return acc


def summary(cases):
    videos = {v:metrics(cases[v]) for v in sorted(cases)}
    names = ["stc","c37","matched","linear","fixed","random40"]
    groups = {"video_mme":sorted(previous.TEST),"mlvu":sorted(MLVU["videos"])}
    means = {}
    for name,ids in groups.items():
        means[name] = {k:float(np.mean([videos[v][k] for v in ids])) for k in videos[ids[0]]}
    tasks = {v:t["task"] for v,t in MLVU["videos"].items()}
    for task in sorted(set(tasks.values())):
        ids = [v for v in groups["mlvu"] if tasks[v]==task]
        means[task] = {k:float(np.mean([videos[v][k] for v in ids])) for k in videos[ids[0]]}
    ids = groups["mlvu"]
    x = np.array([[100*(videos[v]["adaptive"]-videos[v][k]) for k in names] for v in ids])
    rng = np.random.default_rng(3800)
    boot = np.zeros((20000,len(names)))
    for task in sorted(set(tasks.values())):
        block = x[[tasks[v]==task for v in ids]]
        if len(block)!=10:
            raise ValueError("Unbalanced task strata")
        boot += block[rng.integers(10,size=(20000,10))].mean(1)/7
    signs = rng.choice([-1,1],size=(99999,len(x)))
    p = (1+(np.abs(signs@x)>=np.abs(x.sum(0))-1e-9).sum(0))/100000
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    tests = {k:dict(delta_pp=float(x[:,i].mean()),ci95=np.quantile(boot[:,i],[.025,.975]).tolist(),
                    holm=float(adj[i])) for i,k in enumerate(names)}
    return dict(tests=tests,means=means,videos=videos)
