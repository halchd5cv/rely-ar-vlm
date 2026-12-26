"""Development only. Cross-fit on Perception Test train, never read test or valid."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.visual_memory import post78_evidence as ev

ORDER = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)]) / 256
NAMES = ("pair", "guarded", "independent", "ordered", "shuffled")


def systematic(marginal, u):
    """Intervals have lengths m_i <= 1, sum 2. Two points a unit apart
    give distinct cells with inclusion probabilities m_i for uniform u."""
    bounds = marginal.cumsum()
    bounds[-1] = 2
    return (ev.BITS[np.searchsorted(bounds, u, side="right")] |
            ev.BITS[np.searchsorted(bounds, u + 1, side="right")])


def schedules(pair, rng):
    guarded = (1-30/256)*pair + (30/256)/len(pair)
    m = np.bincount(ev.I, guarded, minlength=60) + np.bincount(ev.J, guarded, minlength=60)
    draws = rng.random((256, 256))
    masks = []
    for p in (pair, guarded):
        cdf = p.cumsum()
        cdf[-1] = 1
        masks.append(ev.PAIRS[np.searchsorted(cdf, draws, side="right")])
    # Every aligned 2**k block visits a shifted regular grid at step 2**(-k).
    # For k=8, the uniform floor m_i >= 1/256 guarantees a visit to every cell.
    ordered = systematic(m, (rng.random((256, 1)) + ORDER) % 1)
    return np.stack([*masks, systematic(m, draws), ordered, rng.permuted(ordered, axis=1)])


def video_scores(questions, masks):
    all_hit, edge, halves = [], [], []
    for q in questions:
        joint = np.ones(masks.shape[:2], dtype=bool)
        for obj in q:
            times = sorted(obj.cells)
            hit = (masks[:, :, times] & np.array([obj.cells[t] for t in times], dtype=np.int64)) != 0
            any_hit = hit.any(2)
            joint &= any_hit
            if obj.edge:
                edge.append(any_hit.mean(1))
            cut = len(times)//2
            if cut:
                halves.append((hit[:, :, :cut].any(2) & hit[:, :, cut:].any(2)).mean(1))
        all_hit.append(joint.mean(1))
    return {k: np.mean(rows, axis=0) for k, rows in
            (("all", all_hit), ("edge", edge), ("both_halves", halves)) if rows}


def describe(videos):
    result = {}
    for group in ("all", "edge", "both_halves"):
        rows = [v[group] for v in videos if group in v]
        result[group] = dict(videos=len(rows), pct=dict(zip(NAMES, 100*np.mean(rows, axis=0))))
    return result


def analyze(root):
    videos, _ = ev.load_split(root, "train", keep_empty=True)
    keys = sorted(videos, key=lambda v: hashlib.sha256(v.encode()).digest())
    rng = np.random.default_rng(79)
    pooled, folds = [], []
    for i in range(5):
        held = keys[i::5]
        train = {v: qs for v, qs in videos.items() if v not in held}
        pair = ev.distributions(ev.policies(train))["pair"]
        rows = [video_scores(videos[v], schedules(pair, rng)) for v in held]
        folds.append(describe(rows))
        pooled.extend(rows)
    scores = describe(pooled)
    y, edge = scores["all"]["pct"], scores["edge"]["pct"]
    delta = {k: y["ordered"] - y[k] for k in NAMES if k != "ordered"}
    return dict(split="train only, exploratory", folds=folds, pooled=scores, ordered_minus_pp=delta,
                candidate=bool(min(delta["shuffled"], delta["pair"]) > 0 and edge["ordered"] >= edge["pair"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    print(json.dumps(analyze(parser.parse_args().annotations), indent=2, allow_nan=False))
