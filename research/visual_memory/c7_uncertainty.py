"""C7: grouped offline uncertainty audit using frozen C3 and C5 records."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from research.visual_memory import c4_predictability as c4
from research.visual_memory import c5_residual_eval as c5
from research.visual_memory import c6_impact as c6

OUT = Path(__file__).resolve().parents[2] / "docs/research/c7-offline"
METHODS = "uniform cand add full c5 js state js_swap full_swap gate".split()


def weights(x):
    best = x == x.max(-1, keepdims=True)
    return best / best.sum(-1, keepdims=True)


def fit(x, gap, target, folds):
    """Use one training threshold for both train and test in each split."""
    thresholds = np.empty(len(folds))
    predictions = {k: np.empty_like(target, dtype=float) for k in ("add", "full")}
    for fold in np.unique(folds):
        test = folds == fold
        cut = np.median(gap[~test])
        thresholds[test] = cut
        state = np.where(gap <= cut, 1., -1.)[..., None, None]
        add = np.concatenate([x, np.broadcast_to(state, x.shape[:-1]+(1,))], axis=-1)
        full = np.concatenate([add, state*x], axis=-1)
        for key, design in (("add", add), ("full", full)):
            train = design[~test].reshape(-1, design.shape[-1])
            mu, sd = train.mean(0), train.std(0)
            sd[sd == 0] = 1
            a = (train-mu)/sd
            # C4 ridge: mean squared rank error + 0.01 * squared coefficient norm.
            gram = a.T @ a + len(a)*.01*np.eye(a.shape[1])
            coef = np.linalg.solve(gram, a.T @ target[~test].ravel())
            predictions[key][test] = ((design[test]-mu)/sd) @ coef
    return thresholds, predictions


def estimate(values, mask, draws):
    totals = (values*mask).sum(1)
    counts = mask.sum(1)
    n = counts[draws].sum(1)
    boot = np.divide(totals[draws].sum(1), n, out=np.full(n.shape, np.nan), where=n > 0)
    return totals.sum()/counts.sum(), boot


def interval(values, mask, draws, contrast=False):
    avg, boot = estimate(values, mask, draws)
    if contrast:
        low, samples = estimate(values, ~mask, draws)
        avg, boot = avg-low, boot-samples
    # Avoid reporting numerical cancellation as a strictly positive bound.
    return [0. if abs(v) < 1e-12 else v for v in (avg, *np.nanquantile(boot, [.025, .975]))]


def evaluate(mode, run, signals, folds, draws, tables):
    ids, _, features, utility, held, _ = run
    arrays = []
    for i in range(1, 33):
        with np.load(c4.DATA / f"c3_recovery_{mode}/video_{i:02}.npz") as rec:
            arrays.append(rec["logits"].astype(float))
    z = np.stack(arrays)
    labels = np.array([[c4.c3.LETTERS.index(a) for a in row[2]] for row in ids])
    gt = (labels[..., None]+np.arange(4)) % 4
    metrics, correct = c6.impact(z, gt)
    np.testing.assert_array_equal(correct[:, :, 1:].mean(2), held)
    np.testing.assert_array_equal(metrics["margin"][:, :, 0], utility)
    base = np.sort(z[:, :, 0, c6.U], axis=-1)
    gap = base[..., -1]-base[..., -2]
    x = np.concatenate([features["primary"], *(c4.standardize(s)[..., None]
                        for s in np.moveaxis(signals, -1, 0))], axis=-1)
    y = c4.ranks(utility)
    cuts, scores = fit(x, gap, y, folds)
    high = gap <= cuts[:, None]
    all_q = np.ones_like(high)
    scores["c5"] = c4.predict(x, y, folds, x)
    scores["js"] = metrics["js"][:, :, 0]
    routes = {k: weights(v) for k, v in scores.items()}
    routes["state"] = np.full_like(utility, 1/16)
    for k in ("js", "full"):
        routes[k+"_swap"] = (np.roll(routes[k], 1, 1)+np.roll(routes[k], 2, 1))/2

    u = c6.U
    pred = z[:, :, 1:].argmax(-1)
    changed = pred[..., :16] != pred[..., [u]]
    diff = metrics["flip"][:, :, 1:]
    baseline = correct[:, :, 1:, u]
    acc = {"uniform": baseline, "cand": correct[:, :, 1:, c6.ARMS.index("cand")]}
    split = weights(z[:, :, 1:])
    fair = np.take_along_axis(split, gt[:, :, 1:, None, None], axis=-1)[..., 0]
    fair_acc = {"uniform": fair[..., u], "cand": fair[..., c6.ARMS.index("cand")]}
    interventions = {}
    for name, w in routes.items():
        def select(arr):
            return (w[:, :, None, :]*arr).sum(-1)
        acc[name] = select(correct[:, :, 1:, :16])
        fair_acc[name] = select(fair[..., :16])
        effects = [select(a) for a in (changed, diff > 0, diff < 0, metrics["margin"][:, :, 1:])]
        interventions[name] = effects
        for group, mask in (("all", all_q), ("high", high), ("low", ~high)):
            n = mask.sum()*3
            right = baseline[mask].sum()
            change, fix, harm, margin = (a[mask].sum() for a in effects)
            tables["groups"].append([mode, name, group, n, n-right, right, change, fix, harm,
                                     margin/n, (fix-harm)*100/n, *[v.sum() for v in
                                     (acc[name]-baseline)[mask].T]])
    for outcome in (acc, fair_acc):
        outcome["gate"] = np.where(high[..., None], outcome["js"], outcome["uniform"])
    change, fix, harm, _ = interventions["js"]
    for key, v in (("answer_change", change), ("correctness_flip", fix+harm), ("gain", fix-harm)):
        tables["strata"].append([mode, key, *interval(v.mean(2)*100, high, draws, True)])
    for rule, outcome in (("argmax", acc), ("split", fair_acc)):
        for key, val in outcome.items():
            tables["accuracy"].append([mode, rule, key, val.mean()*100])
        for key, controls in (("full", ("c5", "add", "state", "full_swap", "uniform", "cand")),
                              ("gate", ("uniform", "js")), ("js", ("uniform", "js_swap"))):
            for control in controls:
                delta = (outcome[key]-outcome[control]).mean(2)*100
                tables["paired"].append([mode, rule, key, control, *interval(delta, all_q, draws)])
    for i, j in np.ndindex(high.shape):
        tables["questions"].append([mode, i+1, j+1, folds[i], cuts[i], gap[i,j], int(high[i,j]),
                                    *(acc[k][i,j].mean() for k in METHODS)])


def main():
    sums = (OUT.parent / "c3-audit/SHA256SUMS").read_text().splitlines()
    runs = {m: c4.load(m, {k:h for h,k in (s.split() for s in sums)}) for m in c4.MODES}
    ids = runs["orig"][0]
    assert ids == sorted(ids) == runs["T33"][0]
    folder = c4.DATA / "c5_residual"
    for line in (OUT.parent / "c5-residual/SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"C5 input changed: {name}")
    signals, _ = c5.load_features(folder, ids)
    folds = np.empty(32, int)
    folds[np.random.default_rng(55).permutation(32)] = np.arange(32)//4
    draws = np.random.default_rng(55).integers(32, size=(10000, 32))
    headers = dict(groups="mode method group n wrong right changed fixed broken mean_margin gain_pp net1 net2 net3",
                   strata="mode high_minus_low delta_pp lo hi",
                   paired="mode rule method control delta_pp lo hi",
                   accuracy="mode rule method pct",
                   questions="mode video question fold threshold gap high " + " ".join(METHODS))
    tables = {k: [] for k in headers}
    for mode, run in runs.items():
        evaluate(mode, run, signals, folds, draws, tables)
    for k, header in headers.items():
        with (OUT / f"{k}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(tables[k])


if __name__ == "__main__":
    main()
