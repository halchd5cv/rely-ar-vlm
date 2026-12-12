"""E13: intervene on merged visual features without changing retained positions."""
import numpy as np


ARMS = ["3800", "rare", "similar", "random", "matched"]


def interventions(kept, features, area):
    """features[i] is the merged vector at original slot kept[i]."""
    norm = np.linalg.norm(features, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Invalid merged features")
    unit = features / norm[:, None]
    rng = np.random.default_rng(42)
    source, donor, cosine, selected = [], [], [], []
    for t in np.unique(kept // area):
        ids = np.flatnonzero(kept // area == t)
        if len(ids) < 3:
            continue
        # Score = 1 - max cosine to any other retained vector in this grid.
        sim = unit[ids] @ unit[ids].T
        np.fill_diagonal(sim, -np.inf)
        nn = sim.argmax(axis=1)
        best = sim[np.arange(len(ids)), nn].clip(-1, 1)
        if best.max() - best.min() <= 1e-6 or best.min() <= -1 + 1e-6:
            continue
        order = rng.permutation(len(ids))
        rare = order[best[order].argmin()]
        similar = order[best[order].argmax()]
        selected.append(len(source) + np.array([rare, similar, rng.integers(len(ids))]))
        source.extend(ids)
        donor.extend(ids[nn])
        cosine.extend(best)
    if not selected:
        raise ValueError("No informative grids")
    source, donor, cosine = map(np.asarray, (source, donor, cosine))
    audit = dict(source=kept[source], donor=kept[donor], cosine=cosine)
    choices = np.stack(selected).T
    edits = {}
    for arm, idx in zip(ARMS[1:4], choices):
        i = source[idx]
        edits[arm] = kept[i], unit[donor[idx]] * norm[i, None]
    # Rotate rare toward its donor by the similar arm's angle, preserving norm.
    # On the unit sphere relative squared displacement is 2*(1-cos(theta)).
    hi, lo = choices[:2]
    i = source[hi]
    tangent = unit[donor[hi]] - cosine[hi, None] * unit[i]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    c = cosine[lo, None]
    edits["matched"] = kept[i], (c * unit[i] + np.sqrt(1 - c*c) * tangent) * norm[i, None]
    return edits, audit


def effects(rows):
    """Positive differences mean more damage from replacing rare features."""
    videos = sorted({r["video_id"] for r in rows})
    samples = np.random.default_rng(42).integers(len(videos), size=(10000, len(videos)))
    report = {}
    for metric in ("correct", "gt_margin"):
        means = {a: np.array([np.mean([r[metric] for r in rows
                                      if r["video_id"] == v and r["arm"] == a])
                              for v in videos]) for a in ARMS}
        report[metric] = {}
        for a, b in [("similar", "rare"), ("3800", "rare"), ("random", "rare"),
                     ("similar", "matched")]:
            d = means[a] - means[b]
            report[metric][a + "-" + b] = dict(delta=float(d.mean()),
                video_bootstrap_95=np.quantile(d[samples].mean(axis=1), [.025, .975]).tolist())
    return report
