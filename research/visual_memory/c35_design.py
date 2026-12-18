"""C35: query-free coverage loss and backup selection within each temporal grid."""
import numpy as np

SEEDS = (35, 135, 235)
BASES = ("stc", "coverage", "backup")
SWAPS = 350


def risk(sim, kept):
    """Exact drop in summed nearest-representative similarity for each deletion."""
    scores = sim[:, kept]
    first = scores.argmax(axis=1)
    best = scores[np.arange(len(sim)), first]
    scores[np.arange(len(sim)), first] = -np.inf
    return np.bincount(first, weights=best - scores.max(axis=1), minlength=len(kept))


def refill(sim, core, free, count, weight):
    """Greedy marginal gain of sum(top1 + weight * top2)."""
    top = np.sort(sim[:, core], axis=1)
    first, second = top[:, -1], top[:, -2]
    selected = []
    for _ in range(count):
        values = sim[:, free]
        gain = np.maximum(values - first[:, None], 0)
        gain += weight * np.maximum(np.minimum(values, first[:, None]) - second[:, None], 0)
        j = int(gain.sum(axis=0).argmax())
        selected.append(free[j])
        x = values[:, j]
        second = np.maximum(second, np.minimum(x, first))
        first = np.maximum(first, x)
        free = np.delete(free, j)
    return np.array(selected)


def plans(similarity, idx, seeds):
    grids, width, cols = similarity.shape
    if grids != 256 or width != cols or len(idx) != 3500 or not np.isfinite(similarity).all():
        raise ValueError("Bad geometry or features")
    if idx[0] < 0 or idx[-1] >= grids*width or np.any(np.diff(idx) <= 0):
        raise ValueError("Invalid STC indices")
    quotas = np.diff(np.rint(np.linspace(0, SWAPS, grids+1)).astype(int))
    rngs = {s:np.random.default_rng(s) for s in seeds}
    parts = {}
    for t, num in enumerate(quotas):
        sim = similarity[t].astype(np.float64)
        start = t*width
        kept = idx[idx//width == t] - start
        free = np.setdiff1d(np.arange(width), kept)
        if len(kept) < num+2 or len(free) < num:
            raise ValueError("Not enough slots")
        order = np.argsort(risk(sim, kept), kind="stable")
        low, high = order[:num], order[-num:]
        core = np.delete(kept, low)
        local = {"stc":kept}
        for name, weight in (("coverage", 0.), ("backup", .5)):
            extra = refill(sim, core, free, num, weight)
            local[name] = np.sort(np.r_[core,extra])
        for seed, rng in rngs.items():
            insert = rng.permutation(free)[:num]
            local[f"random_{seed}"] = np.sort(np.r_[core, insert])
            for side, slots in (("low", low), ("high", high)):
                # Same destination coordinates and same donor order in both arms.
                src = kept.copy()
                src[np.sort(slots)] = insert
                local[f"{side}_{seed}"] = src
            # Shared random priorities couple stress across the three memories.
            remove_order = rng.permutation(width)
            add_order = rng.permutation(width)
            for name in BASES:
                base = local[name]
                remove = np.argsort(remove_order[base])[:num]
                add = add_order[~np.isin(add_order, base)][:num]
                local[f"{name}_stress_{seed}"] = np.sort(np.r_[np.delete(base, remove),add])
        for key, a in local.items():
            parts.setdefault(key, []).append(a + start)

    arms = {"full":(np.arange(grids*width),)*2}
    for key, chunks in parts.items():
        src = np.concatenate(chunks)
        fixed = key.startswith(("low_", "high_"))
        pos = idx if fixed else src
        if len(np.unique(src)) != len(idx) or np.any(np.diff(pos)<=0):
            raise ValueError("Duplicate or unsorted positions")
        np.testing.assert_array_equal(src//width, idx//width)
        parent = key.split("_stress_")[0] if "_stress_" in key else "stc"
        original = np.concatenate(parts[parent])
        if len(np.setdiff1d(src, original)) != (0 if key=="stc" else SWAPS):
            raise ValueError("Unmatched perturbation size")
        arms[key] = (pos, src)
    return arms


def aligned(row):
    x = np.array([np.roll(a, -i) for i,a in enumerate(row["logits"])], float).mean(0)
    return x - x.mean()


def displacement(a, b):
    # Quarter-shift semantic logits, centered to remove common-mode drift.
    return float(np.abs(aligned(a)-aligned(b)).mean())


def contrasts(row):
    def drift(base, prefix):
        return np.mean([displacement(row[base], row[f"{prefix}_{s}"]) for s in SEEDS])
    def hit(key):
        return int(row[key]["gap"] > 0)
    return np.array([drift("stc","high")-drift("stc","low"),
                     drift("stc","stc_stress")-drift("backup","backup_stress"),
                     hit("backup")-hit("stc"), hit("backup")-hit("coverage"),
                     hit("backup")-np.mean([hit(f"random_{s}") for s in SEEDS])])


def summary(cases):
    videos = []
    for case in sorted(cases, key=lambda c:c["video"]):
        if case["split"]=="dev24":
            videos.append(np.mean([contrasts(case["scores"][q]) for q in sorted(case["scores"])], axis=0))
    if len(videos)!=24:
        raise ValueError("Expected 24 dev clusters")
    names = ["high_minus_low_drift","stc_minus_backup_drift",
             "backup_minus_stc_pp","backup_minus_coverage_pp","backup_minus_random_pp"]
    x = np.array(videos) * [1,1,100,100,100]
    rng = np.random.default_rng(3501)
    boots = x[rng.integers(len(x),size=(20000,len(x)))].mean(1)
    signs = rng.choice([-1,1],size=(99999,len(x)))
    p = (1+(np.abs(signs @ x)>=np.abs(x.sum(0))-1e-9).sum(0))/100000
    order = np.argsort(p)
    adj = np.empty(len(p))
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return {k:dict(mean=float(x[:,i].mean()),ci95=np.quantile(boots[:,i],[.025,.975]).tolist(),
                   holm=float(adj[i]),positive=int((x[:,i]>0).sum()),negative=int((x[:,i]<0).sum()))
            for i,k in enumerate(names)}
