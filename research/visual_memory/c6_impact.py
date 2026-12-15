"""C6 offline distribution impact audit. Run from repository root as a module."""
import csv
import json

import numpy as np
from scipy.special import log_softmax

from research.visual_memory import c4_predictability as c4

OUT = c4.OUT.parent / "c6-offline"
ARMS = c4.c3.ARMS
U = ARMS.index("uniform")


def impact(z, gt):
    # [video, question, shift, arm, letter]. Compare arms within each shift.
    logp = log_softmax(z, axis=-1)
    p, q = logp[..., :16, :], logp[..., [U], :]
    mid = np.logaddexp(p, q) - np.log(2)
    kl = (np.exp(p) * (p-q)).sum(-1)
    js = (np.exp(p)*(p-mid) + np.exp(q)*(q-mid)).sum(-1)/2
    diff = z[..., :16, :] - z[..., [U], :]
    mask = gt[..., None, None] == np.arange(4)
    margin = np.where(mask, z, -np.inf).max(-1) - np.where(mask, -np.inf, z).max(-1)
    correct = (z.argmax(-1) == gt[..., None]).astype(float)
    return dict(js=np.maximum(js, 0), kl=np.maximum(kl, 0), rms=diff.std(-1),
                margin=margin[..., :16]-margin[..., [U]],
                log_gt=np.where(mask, p-q, 0).sum(-1),
                flip=correct[..., :16]-correct[..., [U]]), correct


def load(mode, hashes):
    ids, _, _, utility, held, _ = c4.load(mode, hashes)
    folder = c4.DATA / f"c3_recovery_{mode}"
    arrays = []
    for i in range(1, 33):
        with np.load(folder / f"video_{i:02}.npz") as z:
            arrays.append(z["logits"].astype(float))
    labels = np.array([[c4.c3.LETTERS.index(a) for a in row[2]] for row in ids])
    signals, correct = impact(np.stack(arrays), (labels[..., None]+np.arange(4)) % 4)
    np.testing.assert_array_equal(signals["margin"][:, :, 0], utility)
    np.testing.assert_array_equal(correct[:, :, 1:].mean(2), held)
    return ids, signals, held


def rho(x, y):
    a, b = c4.ranks(x), c4.ranks(y)
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a*b).sum(-1), norm, out=np.full_like(norm, np.nan), where=norm > 0)


def interval(x, draws):
    # Keep all three questions together. Undefined ranks stay missing.
    n = np.isfinite(x).sum(1)
    total = np.nansum(x, axis=1)
    counts = n[draws].sum(1)
    boot = total[draws].sum(1)[counts > 0] / counts[counts > 0]
    return [n.sum(), total.sum()/n.sum(), *np.quantile(boot, [.025, .975])]


def chosen(score, held):
    top = score == score.max(-1, keepdims=True)
    return (top * held[..., :16]).sum(-1)/top.sum(-1)


def main():
    sums = (OUT.parent / "c3-audit/SHA256SUMS").read_text().splitlines()
    hashes = {k: h for h, k in (s.split() for s in sums)}
    runs = {m: load(m, hashes) for m in c4.MODES}
    assert runs["orig"][0] == runs["T33"][0]
    draws = np.random.default_rng(55).integers(32, size=(10000, 32))
    correlations, comparisons, directions, videos = [], [], [], []
    for mode, other in (c4.MODES, c4.MODES[::-1]):
        _, s, held = runs[mode]
        for target in (mode, other):
            t = runs[target][1]
            pairs = [(k, k) for k in ("js", "kl", "rms", "margin", "log_gt")]
            for a, b in pairs + [("js", "margin"), ("js", "abs_margin"), ("js", "log_gt")]:
                x = s[a][:, :, 0]
                y = (abs(t["margin"]) if b == "abs_margin" else t[b])[:, :, 1:].mean(2)
                same = rho(x, y)
                swap = sum(rho(np.roll(x, j, axis=1), y) for j in (1, 2))/2
                for key, v in [("same", same), ("swap", swap), ("gain", same-swap)]:
                    correlations.append([mode, target, a, b, key, *interval(v, draws)])
        js = s["js"][:, :, 0]
        acc = {k: held[..., ARMS.index(k)] for k in ("uniform", "cand")}
        acc.update(mean=held[..., :16].mean(-1), oracle=chosen(s["margin"][:, :, 0], held),
                   swap=sum(chosen(np.roll(js, j, axis=1), held) for j in (1, 2))/2,
                   js=chosen(js, held))
        ref = json.loads((c4.DATA / f"c3_recovery_{mode}/summary.json").read_text())["accuracy"]
        np.testing.assert_allclose(acc["oracle"].mean(), ref["conditional_gt"])
        for key, values in acc.items():
            comparisons.append([mode, key, values.mean()*100, *interval((acc["js"]-values)*100, draws)])
            for i, row in enumerate(values):
                videos.append([mode, i+1, key, *row])
        for key, weights in [("all", np.ones_like(js)), ("top4", c4.top4(js))]:
            w = weights[:, :, None, :]
            m, f = (s[k][:, :, 1:] for k in ("margin", "flip"))
            counts = [(w*test).sum() for x in (m, f) for test in (x > 0, x < 0, x == 0)]
            means = [(w*s[k][:, :, 1:]).sum()/(3*w.sum()) for k in ("js", "kl", "margin", "log_gt")]
            directions.append([mode, key, *counts, *means])
    for name, header, rows in [
        ("ranks", "source target x y contrast n estimate low high", correlations),
        ("accuracy", "mode method accuracy_pct n js_minus_pp low high", comparisons),
        ("direction", "mode group improve hurt tie fix break unchanged js kl margin log_gt", directions),
        ("per_video", "mode video method q1 q2 q3", videos),
    ]:
        with (OUT / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)


if __name__ == "__main__":
    main()
