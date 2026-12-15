"""Independent check via rank counts and SciPy. Post-hoc Visual vs random comparisons."""
import csv
from math import comb
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.special import softmax

out = Path(__file__).resolve().parent
data = out.parents[2] / "research/results/baselines_2026"


def random_weights(x):
    # A tied group wins when all four draws are at or below it, but not all below.
    return np.array([(comb(int((x <= v).sum()), 4)-comb(int((x < v).sum()), 4)) /
                     (1820*(x == v).sum()) for v in x])


def check():
    with (out / "questions.csv").open() as f:
        rows = list(csv.DictReader(f))
    extra = []
    draws = np.random.default_rng(55).integers(32, size=(10000, 32))
    for mode in ("orig", "T33"):
        def values(pool, key):
            return np.array([float(r[key]) for r in rows if r["pool"] == pool and
                             r["mode"] == mode]).reshape(32, 3)

        for v in range(32):
            with np.load(data / f"c3_recovery_{mode}/video_{v+1:02}.npz") as z:
                logits = z["logits"].astype(float)
                gt = np.array(["ABCD".index(s) for s in z["answers"]])
            with np.load(data / f"c5_residual/video_{v+1:02}.npz") as z:
                cos = z["scores"][:, :, 0]
            p = softmax(logits[:, 0], axis=-1)
            js = jensenshannon(p[:, :16], p[:, [19]], axis=-1)**2
            for j in range(3):
                # Undo each cyclic shift after argmax.
                correct = np.stack([(logits[j,s].argmax(-1)-s) % 4 == gt[j] for s in (1,2,3)])
                acc = correct[:, :16].mean(0)
                raw = logits[j,0,:16]
                margin = raw[:,gt[j]]-np.delete(raw, gt[j], axis=1).max(1)
                for key, score in (("js", js[j]), ("oracle", margin)):
                    np.testing.assert_allclose(random_weights(score)@acc, values("random", key)[v,j], atol=1e-12)
                hit = 1-comb(int((margin < margin.max()).sum()), 4)/1820
                np.testing.assert_allclose(hit, values("random", "hit")[v,j])
                ids = np.argsort(-cos[j])
                assert cos[j,ids[3]] > cos[j,ids[4]]
                subset = ids[:4]
                best = subset[js[j,subset] == js[j,subset].max()]
                np.testing.assert_allclose(acc[best].mean(), values("visual","js")[v,j])
                np.testing.assert_allclose(acc[subset[margin[subset]==margin[subset].max()]].mean(),
                                           values("visual","oracle")[v,j])
        for key in ("hit", "oracle", "js"):
            d = (values("visual",key)-values("random",key)).mean(1)*100
            extra.append([mode, key, d.mean(), *np.quantile(d[draws].mean(1), [.025,.975])])
        delta = (values("visual","js")-values("visual","U"))*100
        kept = np.delete(delta.mean(1), 7)
        ix = np.random.default_rng(55).integers(31, size=(10000,31))
        extra.append([mode, "js_minus_U_without8", kept.mean(), *np.quantile(kept[ix].mean(1), [.025,.975])])
    with (out / "sensitivity.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mode","contrast","delta_pp","low","high"])
        writer.writerows(extra)


if __name__ == "__main__":
    check()
