"""Post-C78 geometry audit. Uses annotation JSON only, never frames or VLM responses.

Coordinates and splits: Pătrăucean et al., Perception Test (NeurIPS 2023),
https://github.com/google-deepmind/perception_test (CC BY 4.0 annotations).
The fixed protocol is in docs/superpowers/specs/2026-12-26-post78-evidence-design.md.
"""
import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np

DIGESTS = {
    "train": "80dff3388cae33cdfcc0948b7a2e4018c54b6418dcd431200e4e55452596439d",
    "valid": "11817178d8b93352eff8e4f84397c2190a296b090e2280a33a09c3dc81c09dfc",
}
# Each 6x10 subset fits in an int64. Each draw selects two distinct centers.
BITS = 1 << np.arange(60, dtype=np.int64)
I, J = np.triu_indices(60, 1)
PAIRS = BITS[I] | BITS[J]
POWERS = (0, .5, 1, 1.5, 2, 2.5, 3, 4)


class Target(NamedTuple):
    cells: dict[int, int]
    counts: np.ndarray
    edge: bool | None


def map_track(track, meta, *, keep_empty=False):
    """Map visible annotations to the padded grid. Never fill unobserved frames."""
    h, w = meta["resolution"]
    scale = min(280 / w, 168 / h)
    rw, rh = round(w * scale), round(h * scale)
    visible = ~np.asarray(track["is_masked"], dtype=bool)
    boxes = np.asarray(track["bounding_boxes"])[visible]
    if not len(boxes):
        return Target({}, np.zeros(60), None)
    center = np.median((boxes[:, :2] + boxes[:, 2:]) / 2, axis=0)
    edge = bool(np.any((center < .25) | (center > .75)))
    padded = boxes * [rw, rh, rw, rh] + [round((280-rw)/2), round((168-rh)/2)] * 2
    x1, y1, x2, y2 = padded.T[:, :, None] / 28
    x, y = np.arange(60) % 10 + .5, np.arange(60) // 10 + .5
    hit = (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    frames = np.asarray(track["frame_ids"])[visible]
    slots = np.rint(frames * 255 / (meta["num_frames"] - 1)).astype(int)
    cells = {}
    for t, m in zip(slots, hit @ BITS):
        if m or keep_empty:
            cells[int(t)] = cells.get(int(t), 0) | int(m)
    return Target(cells, hit.sum(0), edge)


def load_split(root, split, exclude=(), *, keep_empty=False):
    path = root / f"grounded_question_{split}_annotations.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[split]:
        raise ValueError(f"Unexpected {split} annotation archive")
    with ZipFile(path) as z:
        data = json.loads(z.read(f"grounded_question_{split}.json"))
    videos = {}
    for key, video in sorted(data.items()):
        meta = video["metadata"]
        if key != meta["video_id"] or meta["split"] != split:
            raise ValueError(f"Invalid metadata: {key}")
        if key in exclude:
            continue
        raw = {x["id"]: x for x in video["object_tracking"]}
        questions = [q["answers"] for q in video["grounded_question"]]
        targets = {i: map_track(raw[i], meta, keep_empty=keep_empty)
                   for i in sorted(set().union(*questions))}
        videos[key] = [[targets[i] for i in ids] for ids in questions]
    return videos, len(data) - len(videos)


def fit(objects, weights):
    """Minimize sum_i w_i exp(-A_i p) on the simplex by Frank-Wolfe.

    A_ij counts slots where position pair j hits target i, counting each slot once.
    With independent draws, P(miss i) = prod_t(1-hit_prob_it) <= exp(-A_i p).
    Summing bounds across objects bounds the probability of missing any target.
    """
    A = np.zeros((len(objects), len(PAIRS)))
    for row, obj in zip(A, objects):
        masks = np.asarray(list(obj.values()), dtype=np.int64)
        row[:] = ((masks[:, None] & PAIRS) != 0).sum(0)
    p = np.full(len(PAIRS), 1 / len(PAIRS))
    for k in range(300):
        # Most negative gradient, with lexicographic tie breaking.
        benefit = (weights * np.exp(-(A @ p))) @ A
        step = 2 / (k + 2)
        p *= 1 - step
        p[benefit.argmax()] += step
    return p


def weighted_pairs(w):
    """Two successive weighted draws without replacement, ignoring their order."""
    w = w / w.sum()
    return w[I] * w[J] * (1 / (1 - w[I]) + 1 / (1 - w[J]))


def policies(train):
    targets = [x for qs in train.values() for q in qs for x in q]
    weights = np.array([1 / len(qs) for qs in train.values() for q in qs for _ in q])
    p = fit([x.cells for x in targets], weights)
    freq = np.sum([x.counts for x in targets], axis=0).astype(np.int64)
    # Step 2/(k+2) gives integral weights in units of 1/(1+...+300).
    units = np.rint(p * 45150).astype(int)
    np.testing.assert_allclose(units / 45150, p, atol=1e-12, rtol=0)
    return dict(cell_counts=freq.tolist(),
                pair_units=[[int(j), int(units[j])] for j in np.flatnonzero(units)])


def distributions(policy):
    freq = np.array(policy["cell_counts"], dtype=float)
    freq /= freq.sum()
    p = np.zeros(len(PAIRS))
    for j, weight in policy["pair_units"]:
        p[j] = weight / 45150
    np.testing.assert_allclose(p.sum(), 1, atol=1e-12, rtol=0)
    marginal = np.bincount(I, p, minlength=60) + np.bincount(J, p, minlength=60)
    return {"pair": p, "marginal_redraw": weighted_pairs(marginal),
            **{f"power_{s}": weighted_pairs(freq**s) for s in POWERS}}


def question_coverage(objects, probs, miss_cache):
    """Exact P(all targets touched) by inclusion-exclusion, also P(touch i).

    Draws at different times are independent. All objects at a given time share
    the same sampled pair. For a subset to be missed, its union must be missed.
    """
    all_hit = np.ones(len(probs))
    individual = []
    for size in range(1, len(objects) + 1):
        for subset in combinations(objects, size):
            union = {}
            for obj in subset:
                for t, cells in obj.items():
                    union[t] = union.get(t, 0) | cells
            miss = np.ones(len(probs))
            for cells in union.values():
                if cells not in miss_cache:
                    miss_cache[cells] = np.clip(1 - probs @ ((PAIRS & cells) != 0), 0, 1)
                miss *= miss_cache[cells]
            all_hit += (-1)**size * miss
            if size == 1:
                individual.append(1 - miss)
    return np.clip(all_hit, 0, 1), np.asarray(individual)


def evaluate(videos, distributions):
    """Return video-level vectors. For subgroup summaries omit absent groups."""
    pos = np.linspace(0, 15359, 512, dtype=np.int64).reshape(256, 2) % 60
    flat = BITS[pos[:, 0]] | BITS[pos[:, 1]]
    center = np.full(256, BITS[24] | BITS[35])
    probs = np.stack(list(distributions.values()))
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-12, rtol=0)
    cache, totals = {}, Counter()
    values = {key: [] for key in ("all", "individual", "edge", "center")}
    for questions in videos.values():
        joint, separate = [], []
        groups = {"edge": [], "center": []}
        for q in questions:
            objects = [x.cells for x in q]
            both, single = question_coverage(objects, probs, cache)
            fixed = np.array([[any(mask[t] & m for t, m in obj.items())
                               for mask in (flat, center)] for obj in objects])
            joint.append(np.r_[both, fixed.all(0)])
            per_obj = np.column_stack([single, fixed])
            separate.append(per_obj.mean(0))
            for x, row in zip(q, per_obj):
                totals["targets"] += 1
                totals["unreachable"] += int(not x.cells)
                if x.edge is not None:
                    name = "edge" if x.edge else "center"
                    groups[name].append(row)
                    totals[name] += 1
            totals["questions"] += 1
        values["all"].append(np.mean(joint, axis=0))
        values["individual"].append(np.mean(separate, axis=0))
        for name, rows in groups.items():
            if rows:
                values[name].append(np.mean(rows, axis=0))
    names = [*distributions, "flat", "fixed_center"]
    result = {k: dict(zip(names, np.asarray(x).T)) for k, x in values.items()}
    totals.update(videos=len(videos), edge_videos=len(values["edge"]), center_videos=len(values["center"]))
    return result, dict(totals)


def compare(delta, draws=20000, flips=100000):
    """Columns are paired deltas. Sample videos jointly across methods."""
    rng = np.random.default_rng(79)
    n = len(delta)
    observed = delta.mean(0)
    boot = []
    for i in range(0, draws, 256):
        take = rng.integers(n, size=(min(256, draws-i), n))
        boot.append(delta[take].mean(1))
    lo, hi = np.percentile(np.vstack(boot) * 100, [2.5, 97.5], axis=0)
    more = np.zeros(len(observed), dtype=int)
    for i in range(0, flips, 512):
        sign = rng.choice([-1., 1.], size=(min(512, flips-i), n))
        more += (np.abs(sign @ delta / n) >= np.abs(observed) - 1e-12).sum(0)
    return [dict(delta_pp=float(d*100), ci95_pp=[float(a), float(b)], p=float((c+1)/(flips+1)))
            for d, a, b, c in zip(observed, lo, hi, more)]


def describe(results):
    return {k: {name: float(x.mean()*100) for name, x in policies_.items()}
            for k, policies_ in results.items()}


def analyze(root):
    train, _ = load_split(root, "train")
    policy = policies(train)
    dist = distributions(policy)
    dev, train_counts = evaluate(train, dist)
    strongest = max((f"power_{s}" for s in POWERS), key=lambda key: dev["all"][key].mean())
    valid, excluded = load_split(root, "valid", train)
    scores, valid_counts = evaluate(valid, dist)
    y = scores["all"]
    controls = list(dict.fromkeys(["flat", "power_2", strongest, "marginal_redraw"]))
    tests = dict(zip(controls, compare(np.column_stack([y["pair"] - y[key] for key in controls]))))
    # Exactly two primary contrasts, Holm step-down.
    first, last = sorted(("flat", "power_2"), key=lambda k: tests[k]["p"])
    tests[first]["holm"] = min(1, tests[first]["p"] * 2)
    tests[last]["holm"] = max(tests[first]["holm"], tests[last]["p"])
    edge = scores["edge"]
    edge_test = compare((edge["pair"] - edge["flat"])[:, None])[0]
    passed = all(tests[k]["delta_pp"] > 0 and tests[k]["holm"] < .05 for k in (first, last))
    beats_best = tests[strongest]["ci95_pp"][0] > 0
    harms_edge = edge_test["ci95_pp"][1] < 0
    result = dict(metric="annotation geometry only, video-equal percentages",
                  sha256=DIGESTS, valid_excluded=excluded,
                  train_counts=train_counts, valid_counts=valid_counts,
                  train_pct=describe(dev), valid_pct=describe(scores),
                  best_power_on_train=strongest, pair_minus_control=tests,
                  edge_pair_minus_flat=edge_test, primary_pass=passed,
                  beats_best_power=beats_best, edge_harm=harms_edge,
                  allow_gpu_integration=passed and beats_best and not harms_edge,
                  policy=policy)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="Directory containing the two official ZIPs")
    args = parser.parse_args()
    print(json.dumps(analyze(args.annotations), indent=2, allow_nan=False))
