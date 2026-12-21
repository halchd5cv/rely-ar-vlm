"""Spatial-only intervention on the frozen C45 alpha=.65 single grids."""
import numpy as np
from research.visual_memory import c45_design

BASE = ("full", "stc", "query_single", "c43_ours", "tde65_single", "tde65_ours", "tde65_matched")
ARMS = (*BASE, "local_control", "local")
PRIMARY, CONTROL, SEED = "local", "local_control", 46


def peers(sim, grids):
    # Same time support for both arms. Rank ties follow the frozen salience order.
    pairs = []
    for t in grids:
        far = [j for j in grids if abs(t-j) >= 12 and sim[t, j] < .98]
        far.sort(key=lambda j: -sim[t, j])
        pairs.append([far[0], far[len(far)//2]] if len(far) >= 2 else [t, t])
    return pairs


def local_scores(features, grids, pairs):
    """For unit tokens x,y, score x by max_y <x,y> minus the peer-grid mean."""
    source = features[grids]
    scores = []
    for partner in zip(*pairs):
        similarity = source @ features[list(partner)].transpose(0, 2, 1)
        scores.append(similarity.max(axis=2) - similarity.mean(axis=2))
    return np.asarray(scores)


def pack(plan, grids, pairs, scores):
    priority = np.asarray(plan["priority"])
    width = len(priority)//256
    core = np.asarray(plan["core"])
    if scores.shape != (2, 32, width) or not np.isfinite(scores).all():
        raise ValueError("Invalid local scores")
    parts = [[core], [core]]
    for i, t in enumerate(grids):
        free = np.setdiff1d(np.arange(t*width, (t+1)*width), core)
        ranked = free[np.argsort(-priority[free], kind="stable")]
        # Protect 32 slots and swap at most eight. Both arms delete the same tokens.
        k = min(8, len(free)-40) if pairs[i][0] != t else 0
        pool = ranked[40:]
        for arm in range(2):
            order = np.argsort(-scores[arm, i, pool % width], kind="stable")
            parts[arm].extend((ranked[:40-k], pool[order[:k]]))
    return [np.sort(np.concatenate(p)) for p in parts]


def masks(plan, qid, *, features=None, trace=None):
    old, keys = c45_design.masks(plan, qid)
    grids = keys["tde65_single"]
    pairs = peers(np.asarray(plan["sim"]), grids)
    if features is not None:
        scores = local_scores(features, grids, pairs)
        trace = dict(peers=pairs, scores=scores.tolist())
    else:
        if trace["peers"] != pairs:
            raise ValueError("Peer drift")
        scores = np.asarray(trace["scores"])
    result = {k: old[k] for k in BASE}
    result["local"], result["local_control"] = pack(plan, grids, pairs, scores)
    single = result["tde65_single"]
    width = len(plan["priority"])//256
    for arm in ("local", "local_control"):
        idx = result[arm]
        if len(idx) != 3500 or not np.all(np.diff(idx) > 0) or not np.array_equal(idx//width, single//width):
            raise ValueError("Invalid spatial budget")
    return result, grids, trace
