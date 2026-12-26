"""Post-hoc ablation. How much does simple spatial separation explain?"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from research.visual_memory import c79, post78_evidence as ev, post78_transfer as transfer


def analyze(root):
    dist = c79.frozen_distributions()
    # Each column contributes one incidence to each endpoint. Solve the LP
    # max distance @ p subject to incidence @ p = inclusion and p >= 0.
    incidence = np.eye(60)[ev.I].T + np.eye(60)[ev.J].T
    distance = np.hypot(ev.I % 10 - ev.J % 10, ev.I // 10 - ev.J // 10)
    for source, name in (("pair", "spread"), ("power_2.5", "power_spread")):
        target = incidence @ dist[source]
        sol = linprog(-distance, A_eq=incidence, b_eq=target, method="highs")
        if not sol.success:
            raise ValueError(sol.message)
        np.testing.assert_allclose(incidence @ sol.x, target, atol=1e-10, rtol=0)
        dist[name] = sol.x
    units = np.rint(dist["spread"] * 90300).astype(int)
    np.testing.assert_allclose(units / 90300, dist["spread"], atol=1e-12, rtol=0)
    train, _ = ev.load_split(root, "train")
    valid, _ = ev.load_split(root, "valid", train)
    raw = (root / "V_STaR_test.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != transfer.SHA:
        raise ValueError("Unexpected V-STaR annotations")
    external = defaultdict(list)
    for r in json.loads(raw):
        obj, _ = transfer.map_row(r, Counter())
        external[r["vid"]].append([obj])
    results = {}
    for name, videos in (("train", train), ("valid", valid), ("vstar", external)):
        scores, _ = ev.evaluate(videos, dist)
        y = scores["all"]
        controls = ("spread", "power_spread")
        delta = np.column_stack([y["pair"] - y[k] for k in controls])
        results[name] = dict(pct=ev.describe(scores)["all"],
                             pair_minus_control=dict(zip(controls, ev.compare(delta))))
    power = dist["power_spread"]
    return dict(exploratory=True, mean_distance={k: float(distance @ p) for k, p in dist.items()},
                power_spread=[[int(j), float(power[j])] for j in np.flatnonzero(power)],
                spread_units=[[int(j), int(units[j])] for j in np.flatnonzero(units)], results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    print(json.dumps(analyze(parser.parse_args().annotations), indent=2, allow_nan=False))
