"""C47: admit a C46 swap only when its specific match pays for the displaced token."""
import numpy as np
from research.visual_memory import c46_design as local

BASE = local.ARMS
ARMS = (*BASE, "matched", "shift", "gate")
PRIMARY, CONTROL, SEED = "gate", "matched", 47


def proposals(priority, scores, available, eligible):
    """Return deletion and insertion order, C46 order, and profitable swap count."""
    ranked = available[np.argsort(-priority[available], kind="stable")]
    capacity = min(8, len(ranked)-40) if eligible else 0
    pool = ranked[40:]
    fixed = pool[np.argsort(-scores[0, pool], kind="stable")[:capacity]]
    # U = original priority + positive excess over the median-similarity peer.
    # Compare both sides: a strongly associated incumbent also merits protection.
    utility = priority + np.maximum(scores[0]-scores[1], 0.)
    tail = ranked[40-capacity:40][::-1]
    drop = tail[np.argsort(utility[tail], kind="stable")]
    add = fixed[np.argsort(-utility[fixed], kind="stable")]
    # Gains are nonincreasing. A tie always preserves the original token.
    k = int(np.count_nonzero(utility[add] > utility[drop]))
    return drop, add, fixed, k


def shifted_counts(proposals_by_grid):
    # Preserve the histogram and exact per-question budget, including small grids.
    counts = [p[3] for p in proposals_by_grid]
    for cap in range(1, 9):
        group = [i for i, p in enumerate(proposals_by_grid) if len(p[0]) == cap]
        for i, j in zip(group, group[-1:]+group[:-1]):
            counts[i] = proposals_by_grid[j][3]
    return counts


def masks(plan, qid, *, features=None, trace=None):
    result, grids, trace = local.masks(plan, qid, features=features, trace=trace)
    scores = np.asarray(trace["scores"], dtype=float)
    priority = np.asarray(plan["priority"], dtype=float).reshape(256, -1)
    width = priority.shape[1]
    core = np.asarray(plan["core"])
    proposals_by_grid = []
    for i, t in enumerate(grids):
        offset = t*width
        available = np.setdiff1d(np.arange(width)+offset, core)-offset
        proposals_by_grid.append(proposals(priority[t], scores[:, i], available, trace["peers"][i][0] != t))
    shifted = shifted_counts(proposals_by_grid)
    single = result["tde65_single"]
    counts = [p[3] for p in proposals_by_grid]
    for arm in ("gate", "matched", "shift"):
        removed, added = [], []
        for i, (drop, add, fixed, k) in enumerate(proposals_by_grid):
            if arm == "shift":
                k = shifted[i]
            removed.extend(grids[i]*width + drop[:k])
            added.extend(grids[i]*width + (fixed if arm == "matched" else add)[:k])
        idx = np.union1d(np.setdiff1d(single, removed), np.asarray(added, dtype=int))
        if (not np.array_equal(idx//width, single//width)
                or len(np.setdiff1d(idx, single)) != sum(counts)):
            raise ValueError("C47 budget mismatch")
        result[arm] = idx
    if features is None and "counts" in trace and trace["counts"] != counts:
        raise ValueError("Gate count drift")
    return result, grids, dict(trace, counts=counts)
