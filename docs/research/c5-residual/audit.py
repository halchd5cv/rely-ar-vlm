"""Run from repository root after c5_residual_eval. No fitting choices are tuned here."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[2]))
from research.visual_memory import c5_residual_eval as e

d = e.c4.DATA / "c5_residual"
for line in (out / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((d / name).read_bytes()).hexdigest() == digest
r = json.loads((d / "summary.json").read_text())
hashes = {k: h for h, k in (s.split() for s in (out.parent / "c3-audit/SHA256SUMS").read_text().splitlines())}
folds = np.asarray(r["folds"])
assert np.bincount(folds).tolist() == [4]*8
for mode in e.c4.MODES:
    ids, _, features, u, held, margin = e.c4.load(mode, hashes)
    signals, _ = e.load_features(d, ids)
    cols = [e.c4.standardize(s)[..., None] for s in np.moveaxis(signals, -1, 0)]
    choices = {}
    for key, extra in [("c4", []), ("no_residual", cols[:2]), ("primary", cols)]:
        x = np.concatenate([features["primary"], *extra], axis=-1)
        scores = np.empty_like(u)
        for f in range(8):
            mask = folds == f
            a = x[~mask].reshape(-1, x.shape[-1])
            mu, sd = a.mean(0), a.std(0)
            sd[sd == 0] = 1
            design = np.vstack([(a-mu)/sd, np.eye(len(mu))*np.sqrt(len(a)*.01)])
            target = np.r_[e.c4.ranks(u[~mask]).ravel(), np.zeros(len(mu))]
            scores[mask] = ((x[mask]-mu)/sd) @ np.linalg.lstsq(design, target, rcond=None)[0]
        np.testing.assert_allclose(scores, e.c4.predict(x, e.c4.ranks(u), folds, x), atol=1e-9)
        assert (scores == scores.max(-1, keepdims=True)).sum() == 96
        choices[key] = pick = scores.argmax(-1)
        acc = np.take_along_axis(held, pick[..., None], -1)[..., 0]
        np.testing.assert_allclose(acc.mean(1), r[mode]["per_video_accuracy"][key])
        _, rho, recall = e.c4.evaluate(scores, margin, held)
        print(mode, key, "same triples", (pick == pick[:, :1]).all(1).sum(),
              "first", (pick == 0).sum(), "held rho, recall", np.nanmean(rho), recall.mean())
    changed = choices["primary"] != choices["no_residual"]
    delta = acc - np.take_along_axis(held, choices["no_residual"][..., None], -1)[..., 0]
    print("changed, better, worse", changed.sum(), (delta > 0).sum(), (delta < 0).sum())
    print("nonconstant questions", (np.ptp(held[..., :16], axis=-1) > 0).sum())
    draws = np.random.default_rng(55).integers(32, size=(10000, 32))
    counts = np.rint(acc * 3).astype(int)
    swap = sum(np.rint(3*np.take_along_axis(held, np.roll(pick, j, axis=1)[..., None], -1)[..., 0])
               .astype(int) for j in (1, 2))
    diff = (2*counts - swap).sum(1)
    ci = np.quantile(diff[draws].sum(1), [.025, .975])*100/576
    np.testing.assert_allclose(ci, r[mode]["primary_minus"]["swap_mean"]["ci95_pp"], atol=1e-10)
    print("swap integer CI", ci)
    print("C3 GPU", json.loads((d.parent / f"c3_recovery_{mode}/run.json").read_text())["gpu"])
