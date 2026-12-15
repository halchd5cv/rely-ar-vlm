"""C8 offline four-segment selection. See docs/research/c8-offline/protocol.md."""
import csv
import hashlib
import itertools
import json

import numpy as np

from research.visual_memory import c4_predictability as c4
from research.visual_memory import c5_residual_eval as c5
from research.visual_memory import c6_impact as c6
from research.visual_memory import c7_uncertainty as c7

OUT = c7.OUT.parent / "c8-offline"
FOUR = np.array(list(itertools.combinations(range(16), 4)))
POOLS = ("random", "uniform4", "l26", "visual")


def top_sets(x):
    """All admissible four-element sets, including ties at the cutoff."""
    cutoff = np.sort(x)[-4]
    scores = x[FOUR]
    return FOUR[(scores.min(1) >= cutoff) & ((scores > cutoff).sum(1) == (x > cutoff).sum())]


def select(pool, score):
    # Each set gets equal mass, then each tied winner within that set.
    local = c7.weights(score[pool])
    return np.bincount(pool.ravel(), weights=local.ravel(), minlength=16)/len(pool)


def routes(js, utility, att, visual):
    out = {}
    for name in POOLS:
        w = {k: np.empty_like(js) for k in ("mean", "js", "swap", "oracle")}
        hit = np.empty(js.shape[:2])
        for i, j in np.ndindex(hit.shape):
            if name == "random":
                pool = FOUR
            elif name == "uniform4":
                pool = np.array([[2, 6, 10, 14]])
            else:
                pool = top_sets((att if name == "l26" else visual)[i,j])
            hit[i,j] = (utility[i,j][pool].max(1) == utility[i,j].max()).mean()
            w["mean"][i,j] = np.bincount(pool.ravel(), minlength=16)/pool.size
            w["js"][i,j] = select(pool, js[i,j])
            w["oracle"][i,j] = select(pool, utility[i,j])
            w["swap"][i,j] = sum(select(pool, js[i,k]) for k in range(3) if k != j)/2
        for route in w.values():
            np.testing.assert_allclose(route.sum(-1), 1.)
        out[name] = w, hit
    return out


def allocations(js, baseline, high):
    # Each question has probability H/96 under uniform sampling of exactly H questions.
    return np.where(high, js, baseline), baseline + high.mean()*(js-baseline)


def evaluate(mode, run, visual, draws, tables):
    ids, att, _, utility, held, _ = run
    records = []
    for i in range(1, 33):
        with np.load(c4.DATA / f"c3_recovery_{mode}/video_{i:02}.npz") as rec:
            records.append(rec["logits"].astype(float))
    z = np.stack(records)
    labels = np.array([[c4.c3.LETTERS.index(a) for a in row[2]] for row in ids])
    gt = (labels[..., None] + np.arange(4)) % 4
    metrics, correct = c6.impact(z, gt)
    np.testing.assert_array_equal(correct[:, :, 1:].mean(2), held)
    np.testing.assert_array_equal(metrics["margin"][:, :, 0], utility)
    js = metrics["js"][:, :, 0]
    pools = routes(js, utility, att, visual)
    split = np.take_along_axis(c7.weights(z), gt[..., None, None], axis=-1)[..., 0]
    with (c7.OUT / "questions.csv").open() as f:
        old = [r for r in csv.DictReader(f) if r["mode"] == mode]
    high = np.array([int(r["high"]) for r in old], bool).reshape(32, 3)
    folds = np.empty(32, int)
    folds[np.random.default_rng(55).permutation(32)] = np.arange(32)//4
    gaps = np.diff(np.sort(z[:, :, 0, c6.U])[..., -2:], axis=-1)[..., 0]
    for fold in range(8):
        test = folds == fold
        np.testing.assert_array_equal(high[test], gaps[test] <= np.median(gaps[~test]))
    folder = c4.DATA / f"c3_recovery_{mode}"
    ref = json.loads((folder / "summary.json").read_text())["accuracy"]
    for rule, all_scores in (("argmax", correct), ("split", split)):
        raw = all_scores[:, :, 1:]
        acc = raw.mean(2)
        u = acc[..., c6.U]
        full_js = c6.chosen(js, acc)
        full_gt = c6.chosen(utility, acc)
        if rule == "argmax":
            np.testing.assert_allclose(full_js, np.array([float(r["js"]) for r in old]).reshape(32, 3))
            np.testing.assert_allclose(full_gt.mean(), ref["conditional_gt"])
        random_js = (pools["random"][0]["js"]*acc[..., :16]).sum(-1)
        for name, (w, hit) in pools.items():
            methods = {k: (weights*acc[..., :16]).sum(-1) for k, weights in w.items()}
            methods["gate"], methods["equal"] = allocations(methods["js"], u, high)
            methods.update(U=u, cand=acc[..., c6.ARMS.index("cand")], random_js=random_js,
                           js16=full_js, oracle16=full_gt)
            for key, controls in (("js", ("U","cand","mean","swap","random_js","js16")),
                                  ("oracle", ("U","js","oracle16")), ("gate", ("U","equal","js"))):
                for control in controls:
                    delta = (methods[key]-methods[control])*100
                    tables["paired"].append([mode, rule, name, key, control,
                                             *c7.interval(delta, np.ones_like(high), draws)])
            diff = raw[..., :16] - raw[..., [c6.U]]
            fix, harm = [(w["js"]*np.maximum(sign*diff, 0).sum(2)).sum(-1) for sign in (1, -1)]
            np.testing.assert_allclose(fix-harm, (methods["js"]-u)*3, atol=1e-12)
            for group, mask in (("all", np.ones_like(high)), ("high", high), ("low", ~high)):
                tables["scores"].append([mode, rule, name, group, mask.sum(), hit[mask].mean()*100,
                                         fix[mask].sum(), harm[mask].sum(),
                                         *(methods[k][mask].mean()*100 for k in NAMES)])
            if rule == "argmax":
                for i, j in np.ndindex(high.shape):
                    tables["questions"].append([mode, name, i+1, j+1, int(high[i,j]), hit[i,j],
                                                fix[i,j], harm[i,j], *(methods[k][i,j] for k in NAMES)])


NAMES = "mean js swap oracle gate equal U cand random_js js16 oracle16".split()


def main():
    sums = (OUT.parent / "c3-audit/SHA256SUMS").read_text().splitlines()
    hashes = {k:h for h,k in (s.split() for s in sums)}
    runs = {m: c4.load(m, hashes) for m in c4.MODES}
    ids = runs["orig"][0]
    assert ids == sorted(ids) == runs["T33"][0]
    folder = c4.DATA / "c5_residual"
    for line in (OUT.parent / "c5-residual/SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        if hashlib.sha256((folder/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"C5 input changed: {filename}")
    signals, _ = c5.load_features(folder, ids)
    draws = np.random.default_rng(55).integers(32, size=(10000,32))
    headers = dict(scores="mode rule pool group n hit_pct fix harm "+" ".join(NAMES),
                   questions="mode pool video question high hit fix harm "+" ".join(NAMES),
                   paired="mode rule pool method control delta_pp low high")
    tables = {k: [] for k in headers}
    for mode, run in runs.items():
        evaluate(mode, run, signals[..., c5.gpu.SCORES.index("raw_cos")], draws, tables)
    for key, rows in tables.items():
        with (OUT / f"{key}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(headers[key].split())
            writer.writerows(rows)


if __name__ == "__main__":
    main()
