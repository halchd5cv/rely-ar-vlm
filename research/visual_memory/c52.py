"""C52: gate the C49 residual swaps by leave-one-training-video-out stability."""
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c49, c49_design as design, c51


def fit(src, train):
    weights = c49.frozen(src, train).models["learned"]
    groups = [c49.training_examples(src, [entry]) for entry in train]
    folds = []
    for i in range(len(groups)):
        examples = [sample for j, group in enumerate(groups) if j != i for sample in group]
        folds.append(design.fit(examples)["learned"])
    return dict(weights=weights, folds=folds)


def gate(delta, weights, folds):
    # Estimated change in mean answer log probability for each candidate swap.
    # Jackknife SE = sqrt((n-1)/n * sum_i (gain_i - mean_gain)^2).
    # One SE is a fixed risk penalty, not a confidence interval.
    gains = delta @ np.asarray(folds).T
    penalty = np.sqrt(len(folds)-1) * gains.std(axis=1)
    return delta @ weights > penalty


class Selector:
    SEED = 52
    PRIMARY = "adaptive"
    CONTROL = "margin_matched"
    ARMS = ("tde65_single", "learned", CONTROL, PRIMARY)

    def __init__(self, models):
        self.models = models

    def masks(self, plan, qid, *, features=None, trace=None, probe=None):
        old, grids, history = design.previous.masks(plan, qid, features=features, trace=trace, probe=probe)
        single = old["tde65_single"]
        swaps = {name: ([], []) for name in self.ARMS[1:]}
        counts, proposed = [], []
        for pool, cap, x in design.slots(plan, grids, history):
            low, high, k = design.order(x, cap, self.models["weights"])
            low, high = low[:k], high[:k]
            active = np.flatnonzero(gate(x[high]-x[low], **self.models))
            proposed.append(k)
            counts.append(len(active))
            # Control takes the same number per grid, in original C49 margin order.
            for name, indices in (("learned", slice(None)), (self.CONTROL, slice(len(active))),
                                  (self.PRIMARY, active)):
                drops, adds = swaps[name]
                drops.extend(pool[low[indices]])
                adds.extend(pool[high[indices]])
        masks = {"tde65_single": single}
        for name, (drops, adds) in swaps.items():
            masks[name] = design.pack(single, drops, adds)
        if trace is not None and (trace["learned_counts"] != counts or trace["proposed"] != proposed):
            raise ValueError("C52 gate drift "+qid)
        return masks, grids, dict(history, learned_counts=counts, proposed=proposed)


if __name__ == "__main__":
    if sys.argv[1] == "--review":
        out = Path(sys.argv[2])
        result = c51.c46.apply_review(*c51.audit(out, Selector), Path(sys.argv[3]), Selector)
        c51.b.save(out/"reviewed.json", result)
        print(result["accuracy"], result["baseline_to_adaptive"], result["development_pass"])
    else:
        c51.run(Path(sys.argv[1]), Path(sys.argv[2]), Selector, fit, "C52_COMMIT")
