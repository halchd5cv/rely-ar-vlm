"""Query-dependent token exchange on the same 32 temporal grids as C47."""
import numpy as np
from research.visual_memory import c47_design as gate

BASE = gate.ARMS
PRIMARY, CONTROL, SEED = "query_gate", "query_matched", 48
ARMS = (*BASE, "no_query", "no_link", CONTROL, PRIMARY)


def rank_swaps(priority, link, query, free):
    """Maximize sum of retained utilities with at most eight swaps per grid."""
    ranked = free[np.argsort(-priority[free], kind="stable")]
    limit = min(8, len(ranked)-40)
    tail = ranked[40-limit:40][::-1]
    outside = ranked[40:]
    # Both new tokens and incumbents get the same question and association terms.
    utility = priority + link + query
    drop = tail[np.argsort(utility[tail], kind="stable")]
    add = outside[np.argsort(-utility[outside], kind="stable")[:limit]]
    count = int(np.count_nonzero(utility[add] > utility[drop]))
    return drop, add, count


def token_indices(grids, width):
    # The VLM must see chronological order. Map scores back to salience order.
    order = np.argsort(grids)
    idx = np.asarray(grids)[order, None]*width + np.arange(width)
    return idx.ravel(), np.argsort(order)


def masks(plan, qid, *, features=None, trace=None, probe=None):
    result, grids, history = gate.masks(plan, qid, features=features, trace=trace)
    p = np.asarray(plan["priority"], dtype=float).reshape(256, -1)
    width = p.shape[1]
    idx, inverse = token_indices(grids, width)
    if probe is not None:
        raw = np.asarray(probe(idx), dtype=float)
        if raw.shape != (2, len(idx)):
            raise ValueError("Token probe length mismatch")
        history["prompt_scores"] = raw.reshape(2, 32, width)[:, inverse].tolist()
    prompt = np.asarray(history["prompt_scores"], dtype=float)
    if prompt.shape != (2, 32, width) or not np.isfinite(prompt).all():
        raise ValueError("Invalid prompt scores")
    query = prompt[0] - prompt[1]
    local, control = np.asarray(history["scores"], dtype=float)
    link = np.maximum(local-control, 0.)
    core = np.asarray(plan["core"])
    single = result["tde65_single"]
    swaps = {name: ([], []) for name in ARMS[len(BASE):]}
    counts = []
    for i, t in enumerate(grids):
        offset = t*width
        free = np.setdiff1d(np.arange(width)+offset, core)-offset
        if history["peers"][i][0] == t:
            counts.append(0)
            continue
        full = rank_swaps(p[t], link[i], query[i], free)
        blind = rank_swaps(p[t], link[i], 0., free)
        unlinked = rank_swaps(p[t], 0., query[i], free)
        counts.append(full[2])
        # Matched keeps the same k in every grid but ranks both sides without Q.
        for name, (drop, add, k) in ((PRIMARY, full), ("no_query", blind),
                                      ("no_link", unlinked), (CONTROL, (*blind[:2], full[2]))):
            swaps[name][0].extend(offset + drop[:k])
            swaps[name][1].extend(offset + add[:k])
    for name, (removed, added) in swaps.items():
        mask = np.union1d(np.setdiff1d(single, removed), np.asarray(added, dtype=int))
        if (not np.array_equal(mask//width, single//width)
                or len(np.setdiff1d(mask, single)) != len(added)):
            raise ValueError("C48 budget mismatch")
        result[name] = mask
    if probe is None and trace.get("query_counts") != counts:
        raise ValueError("Query count drift")
    return result, grids, dict(history, query_counts=counts)
