"""Learn token utilities from within-question, equal-budget memory interventions."""
import numpy as np
from research.visual_memory import c48_design as previous

PRIMARY, CONTROL, SEED = "learned", "count_matched", 49
BASE = ("full", "stc", "tde65_single", "local", "gate", "query_gate", "no_query")
ARMS = (*BASE, CONTROL, "without_query", "without_link", PRIMARY)
FEATURES = ("priority", "priority2", "query", "link", "query_link", "priority_link", "priority_query")
COLUMNS = {PRIMARY: tuple(range(7)), "without_query": (0,1,3,5), "without_link": (0,1,2,6)}
TRIALS = 8


def slots(plan, grids, trace):
    priority = np.asarray(plan["priority"], dtype=float).reshape(256, -1)
    width = priority.shape[1]
    core = np.asarray(plan["core"])
    local, control = np.asarray(trace["scores"])
    prompt, generic = np.asarray(trace["prompt_scores"])
    for i,t in enumerate(grids):
        idx = np.setdiff1d(t*width+np.arange(width), core)
        idx = idx[np.argsort(-priority[t, idx % width], kind="stable")]
        cap = min(8, len(idx)-40) if trace["peers"][i][0] != t else 0
        # Only the bottom cap incumbents and previously excluded tokens compete.
        pool = idx[40-cap:]
        p = priority[t, pool % width]
        q = (prompt[i]-generic[i])[pool % width]
        a = np.maximum(local[i]-control[i], 0.)[pool % width]
        x = np.column_stack((p, p*p, q, a, q*a, p*a, p*q))
        yield pool, cap, x


def pack(single, drops, adds):
    idx = np.union1d(np.setdiff1d(single, drops), np.asarray(adds, dtype=int))
    if len(idx) != 3500 or len(np.setdiff1d(idx, single)) != len(adds):
        raise ValueError("Swap budget mismatch")
    return idx


def trials(single, groups, qid):
    """Baseline and randomized perturbations; no labels or windows used here."""
    rng = np.random.default_rng(490000+int(qid[3:]))
    changes = np.zeros((TRIALS+1, len(FEATURES)))
    masks = {"trial0": single}
    for j in range(1, TRIALS+1):
        drops, adds = [], []
        for pool, cap, x in groups:
            if not cap:
                continue
            k = rng.integers(0, cap+1)
            remove = rng.permutation(cap)[:k]
            insert = cap + rng.permutation(len(pool)-cap)[:k]
            drops.extend(pool[remove])
            adds.extend(pool[insert])
            changes[j] += x[insert].sum(0)-x[remove].sum(0)
        masks[f"trial{j}"] = pack(single, drops, adds)
    return masks, changes


def fit(examples):
    """Group-centered ridge: minimize mean (delta log p - delta X @ w)^2 + .1 ||w||²."""
    x, y = (np.stack(v) for v in zip(*examples))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid training data")
    # Remove question difficulty before estimating feature scales, using train only.
    x = (x-x.mean(axis=1, keepdims=True)).reshape(-1, len(FEATURES))
    y = (y-y.mean(axis=1, keepdims=True)).ravel()
    scale = np.maximum(x.std(axis=0), 1e-8)
    models = {}
    for name, cols in COLUMNS.items():
        z = (x/scale)[:, cols]
        w = np.linalg.solve(z.T@z + .1*len(y)*np.eye(len(cols)), z.T@y)
        weights = np.zeros(len(FEATURES))
        weights[list(cols)] = w/scale[list(cols)]
        models[name] = weights.tolist()
    return models


def order(x, cap, weights):
    score = x @ weights
    low = np.argsort(score[:cap], kind="stable")
    high = cap + np.argsort(-score[cap:], kind="stable")[:cap]
    return low, high, int(np.count_nonzero(score[high] > score[low]))


class Selector:
    PRIMARY, CONTROL, SEED, ARMS = PRIMARY, CONTROL, SEED, ARMS

    def __init__(self, models=None):
        self.models = models

    def masks(self, plan, qid, *, features=None, trace=None, probe=None):
        old, grids, history = previous.masks(plan, qid, features=features, trace=trace, probe=probe)
        single = old["tde65_single"]
        groups = list(slots(plan, grids, history))
        if self.models is None:
            masks, _ = trials(single, groups, qid)
            return masks, grids, history

        masks = {k:old[k] for k in BASE}
        counts = []
        for name in (*COLUMNS, CONTROL):
            drops, adds = [], []
            for i, (pool, cap, x) in enumerate(groups):
                if name == CONTROL:
                    # Same k per grid, ranked by C48's fixed p+q+a rule.
                    low, high, _ = order(x, cap, [1,0,1,1,0,0,0])
                    k = counts[i]
                else:
                    low, high, k = order(x, cap, self.models[name])
                    if name == PRIMARY:
                        counts.append(k)
                drops.extend(pool[low[:k]])
                adds.extend(pool[high[:k]])
            masks[name] = pack(single, drops, adds)
        if trace is not None and history.get("learned_counts") != counts:
            raise ValueError("Learned allocation drift")
        return masks, grids, dict(history, learned_counts=counts)
