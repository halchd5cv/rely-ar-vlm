"""Independent C6 JS check and post-hoc sensitivity to tied answers."""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.special import softmax

out = Path(__file__).resolve().parent
data = out.parents[2] / "research/results/baselines_2026"
with (out / "per_video.csv").open() as f:
    records = list(csv.DictReader(f))
for mode in ("orig", "T33"):
    z, labels = [], []
    for i in range(1, 33):
        with np.load(data / f"c3_recovery_{mode}/video_{i:02}.npz") as a:
            z.append(a["logits"].astype(float))
            labels.append(["ABCD".index(k) for k in a["answers"]])
    z = np.stack(z)
    p = softmax(z[:, :, 0], axis=-1)
    # C3 arms 0..15 focal, 16..18 random, 19 uniform.
    js = jensenshannon(p[:, :, :16], p[:, :, [19]], axis=-1)**2
    best = js == js.max(-1, keepdims=True)
    print(mode, "tied routes", (best.sum(-1)>1).sum())
    gt = np.array(labels)
    for split in (False, True):
        changes = []
        for shift in range(1, 4):
            logits = z[:, :, shift]
            if split:
                top = logits == logits.max(-1, keepdims=True)
                credit = top / top.sum(-1, keepdims=True)
            else:
                credit = np.eye(4)[logits.argmax(-1)]
            aligned = np.roll(credit, -shift, axis=-1)
            acc = np.take_along_axis(aligned, gt[..., None, None], axis=-1)[..., 0]
            selected = (best*acc[..., :16]).sum(-1)/best.sum(-1)
            changes.append(selected-acc[..., 19])
        delta = np.stack(changes)
        video = delta.mean((0, 2))*100
        draws = np.random.default_rng(55).integers(32, size=(10000, 32))
        print("split", split, "gain", video.mean(), "CI", np.quantile(video[draws].mean(1), [.025,.975]))
        if not split:
            def scores(name):
                return np.array([[float(row[q]) for q in ("q1","q2","q3")] for row in records
                                 if row["mode"] == mode and row["method"] == name])
            np.testing.assert_allclose(delta.mean(0), scores("js")-scores("uniform"), atol=1e-12)
            print("weighted corrected, broken", delta[delta>0].sum(), -delta[delta<0].sum(),
                  "by shift", delta.sum((1,2)), "videos +/-", (video>0).sum(), (video<0).sum())
            print("video net", delta.sum((0,2)))
