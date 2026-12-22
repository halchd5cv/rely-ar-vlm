"""DEPRECATED / HALTED — C54: add within-question pairwise ranking to C53's regression objective.

Halted before cloud execution due to repeated reuse of the 21-video (68-question)
held-out split, teacher logp / auto-grade proxy inversion against human blind review,
and lack of net gain over zero-training ``tde65_single`` across C46-C53.
Superseded by C55 external validation: ``research/visual_memory/c55.py``.
Kept intact solely for reproducibility and auditability.
"""
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c51, c53
from research.visual_memory.c53 import b, checkpoint, design


def pair_gradient(pred, teacher):
    # L = MSE + mean softplus(-(p_i-p_j)) over ordered pairs y_i > y_j.
    # Strict comparison counts each pair once and excludes teacher ties.
    better = teacher[:, :, None] > teacher[:, None, :]
    gap = pred[:, :, None] - pred[:, None, :]
    slope = -better.astype(float) * np.exp(-np.logaddexp(0., gap))
    return (slope.sum(axis=2) - slope.sum(axis=1)) / max(1, better.sum())


def fit(src, _pilot):
    raw = (src/"qa.json").read_bytes()
    train, held = c53.split(raw)
    config = checkpoint(src, "config")
    if (config["train"] != train or config["cohort"] != held or config["qa"] != b.digest(raw)
            or config["commit"] != "3595253d2e2cc95fd973a433c9c891d08c8e606f"):
        raise ValueError("Expected original C53 training data")
    print("Fitting C54 on 60 questions and 16 leave-one-video-out folds", flush=True)
    return dict(mse=checkpoint(src, "student"), rank=c53.fit(src, train, pair_gradient))


class Selector:
    SEED = 54
    PRIMARY = "rank_gate"
    CONTROL = "mlp_gate"
    ARMS = ("tde65_single", "mlp", CONTROL, "rank", PRIMARY)

    def __init__(self, models):
        self.models = {"mlp":c53.Selector(models["mse"]), "rank":c53.Selector(models["rank"])}

    def masks(self, plan, qid, *, features=None, trace=None, probe=None):
        old, grids, history = design.previous.masks(plan, qid, features=features, trace=trace, probe=probe)
        base = old["tde65_single"]
        swaps = {a:([], []) for a in self.ARMS[1:]}
        counts = []
        for pool, cap, x in design.slots(plan, grids, history):
            for name, model in self.models.items():
                low, high, active = model.proposals(x, cap)
                swaps[name][0].extend(pool[low])
                swaps[name][1].extend(pool[high])
                swaps[name+"_gate"][0].extend(pool[low[active]])
                swaps[name+"_gate"][1].extend(pool[high[active]])
                if name == "rank":
                    counts.append(int(active.sum()))
        if trace is not None and trace["learned_counts"] != counts:
            raise ValueError("C54 gate drift "+qid)
        masks = {name:design.pack(base, *pair) for name,pair in swaps.items()}
        masks["tde65_single"] = base
        return masks, grids, dict(history, learned_counts=counts)


if __name__ == "__main__":
    if sys.argv[1] == "--review":
        out = Path(sys.argv[2])
        result = c51.c46.apply_review(*c51.audit(out, Selector), Path(sys.argv[3]), Selector)
        b.save(out/"reviewed.json", result)
        print(result["accuracy"], result["baseline_to_rank_gate"])
    else:
        c51.run(Path(sys.argv[1]), Path(sys.argv[2]), Selector, fit, "C54_COMMIT")
