"""Run 45 / E12: question-independent geometry probe on the Run 43 grid."""
import numpy as np


RANDOM_ARMS = [f"random{i}" for i in range(5)]


def coverage_swaps(kept, larger, hw):
    """One common removal and one addition per eligible two-frame grid."""
    y, x = np.indices(hw).reshape(2, -1)
    dist = (y[:, None] - y)**2 + (x[:, None] - x)**2
    remove = np.random.default_rng(42)
    controls = [np.random.default_rng(i) for i in range(5)]
    masks = np.zeros((2, 256, len(x)), dtype=bool)
    for mask, idx in zip(masks, (kept, larger)):
        mask.flat[idx] = True
    result = {arm: masks[0].copy() for arm in ["coverage", *RANDOM_ARMS]}
    for t, (c, d) in enumerate(zip(*masks)):
        candidates = np.flatnonzero(d & ~c)
        if len(candidates) < 2 or c.sum() < 2 or not (c & ~d).any():
            continue
        drop = remove.choice(np.flatnonzero(c & ~d))
        common = c.copy()
        common[drop] = False
        # L(S) = sum over all cells of squared distance to the nearest S cell.
        nearest = dist[common].min(axis=0)
        loss = np.minimum(nearest, dist[candidates]).sum(axis=1)
        best = remove.choice(candidates[loss == loss.min()])
        for mask, add in zip(result.values(), [best, *(r.choice(candidates) for r in controls)]):
            mask[t, drop] = False
            mask[t, add] = True
    return {arm: np.flatnonzero(mask) for arm, mask in result.items()}


def coverage_report(rows):
    """Average shifts, questions and random seeds within video before resampling."""
    videos = sorted({r["video_id"] for r in rows})
    samples = np.random.default_rng(42).integers(len(videos), size=(10000, len(videos)))
    report = {}
    for metric in ("correct", "gt_margin"):
        values = {}
        for vid in videos:
            scores = {arm: [] for arm in ("3800", "coverage", "random")}
            for row in rows:
                if row["video_id"] != vid:
                    continue
                arm = "random" if row["arm"] in RANDOM_ARMS else row["arm"]
                if arm in scores:
                    scores[arm].append(row[metric])
            values[vid] = {arm: float(np.mean(v)) for arm, v in scores.items()}
        report[metric] = {"per_video": values}
        for control in ("random", "3800"):
            delta = np.array([v["coverage"] - v[control] for v in values.values()])
            report[metric]["coverage-" + control] = dict(
                delta=float(delta.mean()),
                video_bootstrap_95=np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist())
    return report
