"""Independent ridge solve, historical replay and post-hoc video sensitivity."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[2]))
from research.visual_memory import c4_predictability as c4

with (out / "questions.csv").open() as f:
    questions = list(csv.DictReader(f))
with (out.parent / "c6-offline/per_video.csv").open() as f:
    old = list(csv.DictReader(f))
folder = c4.DATA / "c5_residual"
previous = json.loads((folder / "summary.json").read_text())
hashes = {k:h for h,k in (s.split() for s in (out.parent / "c3-audit/SHA256SUMS").read_text().splitlines())}
rows = []
for mode in c4.MODES:
    def col(k):
        return np.array([float(q[k]) for q in questions if q["mode"] == mode]).reshape(32, 3)

    for name in ("uniform", "js", "cand"):
        expected = [[float(r[q]) for q in ("q1","q2","q3")] for r in old
                    if r["mode"] == mode and r["method"] == name]
        np.testing.assert_allclose(col(name), expected)
    np.testing.assert_allclose(col("c5").mean(1), previous[mode]["per_video_accuracy"]["primary"])
    folds = np.array(previous["folds"])
    np.testing.assert_array_equal(col("fold"), np.repeat(folds[:, None], 3, axis=1))
    _, _, features, utility, held, _ = c4.load(mode, hashes)
    raw, gaps = [], []
    for i in range(1, 33):
        with np.load(folder / f"video_{i:02}.npz") as z:
            raw.append(z["scores"].astype(float))
        with np.load(c4.DATA / f"c3_recovery_{mode}/video_{i:02}.npz") as z:
            for logits in z["logits"][:, 0, 19]:
                first, second = sorted(map(float, logits), reverse=True)[:2]
                gaps.append(first-second)
    gap = np.reshape(gaps, (32, 3))
    np.testing.assert_array_equal(gap, col("gap"))
    raw = np.stack(raw)
    data = np.concatenate([features["primary"], (raw-raw.mean(2, keepdims=True)) /
                           np.maximum(raw.std(2, keepdims=True), 1e-12)], axis=-1)
    for f in range(8):
        test = folds == f
        cut = np.quantile(gap[~test], .5)
        assert np.all(col("threshold")[test] == cut)
        state = np.where(gap <= cut, 1., -1.)
        np.testing.assert_array_equal(col("high")[test], state[test] > 0)
        group = np.broadcast_to(state[..., None, None], data[..., :1].shape)
        design = np.concatenate([data, group, group*data], axis=-1)
        train = design[~test].reshape(-1, design.shape[-1])
        mu, sd = train.mean(0), train.std(0)
        sd[sd == 0] = 1
        a = np.vstack([(train-mu)/sd, np.eye(len(mu))*np.sqrt(.01*len(train))])
        y = np.r_[c4.ranks(utility[~test]).ravel(), np.zeros(len(mu))]
        pred = (design[test]-mu)/sd @ np.linalg.lstsq(a, y, rcond=None)[0]
        assert ((pred == pred.max(-1, keepdims=True)).sum(-1) == 1).all()
        actual = np.take_along_axis(held[test], pred.argmax(-1)[..., None], -1)[..., 0]
        np.testing.assert_allclose(col("full")[test], actual)

    high = col("high").astype(bool)
    np.testing.assert_allclose(col("gate"), np.where(high, col("js"), col("uniform")))
    print(mode, "threshold range", col("threshold").min(), col("threshold").max())
    for control in ("uniform", "js_swap", "state"):
        diff = (col("js")-col(control))*100
        for keep in (np.arange(32), np.delete(np.arange(32), 7)):
            mask = high[keep]
            draws = np.random.default_rng(55).integers(len(keep), size=(10000, len(keep)))
            def grouped(m):
                total = (diff[keep]*m).sum(1)
                return total[draws].sum(1)/m.sum(1)[draws].sum(1)
            upper, lower = grouped(mask), grouped(~mask)
            high_mean = diff[keep][mask].mean()
            for key, point, boot in (("high", high_mean, upper),
                                     ("high_minus_low", high_mean-diff[keep][~mask].mean(), upper-lower)):
                rows.append([mode, len(keep), control, key, point, *np.quantile(boot, [.025, .975])])
with (out / "sensitivity.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow("mode videos control group js_minus_pp low high".split())
    writer.writerows(rows)
