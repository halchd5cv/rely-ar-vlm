"""Recompute C77/78 flips and mask geometry without running a model."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.visual_memory import c73, c74, c79, post78_evidence as ev
from research.visual_memory.a1_oracle_headroom import uniform_indices

RESULTS = Path(__file__).resolve().parents[1] / "results/baselines_2026"


def replay(review_path=None):
    m, cases = c74._load_cases_from_source(RESULTS / "c77_joint_reduction_gate_474328399399.tar.gz")
    n, other = c74._load_cases_from_source(RESULTS / "c78_uniform_slim_pareto_c47daf4d8239.tar.gz")
    assert m["targets"] == n["targets"] and m["manifest_sha256"] == n["manifest_sha256"]
    u = "uniform_512_kv"
    pairs = defaultdict(list)
    labels = []
    comparisons = ("stc_512_kv", "kv_uni28_grid_512")
    geometry = {}
    masks = {}
    for b in (512, 256, 220):
        idx = uniform_indices(15360, b)
        masks[b] = c73._layer_mask_hash([idx] * 28)
        slots = [set(idx[idx // 60 == i] % 60) for i in range(256)]
        geometry[b] = dict(active_slots=sum(map(bool, slots)),
                           same_adjacent=sum(x == y for x, y in zip(slots, slots[1:])),
                           mean_distinct_in_8=float(np.mean([len(set.union(*slots[i:i+8])) for i in range(249)])),
                           overlap_with_512=int(len(np.intersect1d(idx, uniform_indices(15360, 512)))))
    for ref, new in zip(cases, other, strict=True):
        assert ref["video"] == new["video"] and ref["n"] == new["n"] == 15360
        for b, h in masks.items():
            assert new["banks"][f"uniform_{b}_kv"]["mask_hash"] == h
        assert ref["banks"][u]["mask_hash"] == masks[512]
        index = defaultdict(dict)
        for case in (ref, new):
            for r in case["rows"]:
                key = (r["question_id"], r["shift"])
                z = (r["logits"], (r["answer_idx"] + r["shift"]) % r["num_options"])
                assert index[key].setdefault(r["arm"], z) == z
        video = defaultdict(list)
        for (qid, _), entries in index.items():
            def credit(*arms):
                logits = np.mean([entries[k][0] for k in arms], axis=0)
                gt = entries[u][1]
                assert all(entries[k][1] == gt for k in arms)
                return float(logits[gt] == logits.max()) / int((logits == logits.max()).sum())
            video[qid].append([credit("full_kv"), credit(u), credit("uniform_256_kv", "uniform_220_kv"),
                               *(credit(k) for k in comparisons)])
        for qid, rows in video.items():
            pairs[ref["video"]].append(np.mean(rows, axis=0))
            labels.append((ref["video"], qid))
    scores = np.vstack(list(pairs.values()))
    f, a = scores[:, :2].T
    macro = np.mean([np.mean(x, 0) for x in pairs.values()], 0)
    losses = np.mean([np.maximum(np.array(x)[:, 0] - np.array(x)[:, 1], 0).mean() for x in pairs.values()])
    diffs = np.array([np.mean(x, 0)[2] - np.mean(x, 0)[1] for x in pairs.values()])
    rng = np.random.default_rng(79)
    ci = np.percentile(rng.choice(diffs, size=(50000, len(diffs))).mean(1), [2.5, 97.5])
    if review_path:
        # Only the identifiers, in blinded order. No direction, predictions or answers.
        with review_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["video_id", "question_id"])
            for i in rng.permutation(np.flatnonzero(np.abs(f - a) == 1)):
                writer.writerow(labels[i])
    lost, gained = (f == 1) & (a == 0), (f == 0) & (a == 1)
    recovery = {}
    for j, name in enumerate(comparisons, 3):
        x = scores[:, j]
        recovery[name] = dict(video_equal_pct=float(100*macro[j]),
                              recovered_full=int(sum(x[lost] == 1)),
                              recovered_any=int(sum(x[lost] > 0)),
                              retained_gain=int(sum(x[gained] == 1)),
                              all_full_one_to_zero=int(sum((f == 1) & (x == 0))),
                              all_full_zero_to_one=int(sum((f == 0) & (x == 1))))
    return dict(geometry=geometry, videos=len(pairs), questions=len(f),
                full_uniform_dual_pct=(macro[:3] * 100).tolist(), exploratory_recovery=recovery,
                loss_gain_pp=[float(losses*100), float((losses - macro[0] + macro[1])*100)],
                lower_same_higher=[int(z.sum()) for z in (a < f, a == f, a > f)],
                full_uniform_zero_one=[[int(((f == i) & (a == j)).sum()) for j in (1, 0)] for i in (1, 0)],
                all_correct_crosstab=[[int((((f == 1) == i) & ((a == 1) == j)).sum())
                                       for j in (True, False)] for i in (True, False)],
                dual_minus_uniform_ci95_pp=(ci * 100).tolist())


def posthoc(root):
    """Exploratory diagnostics added after the locked coverage study."""
    train, _ = ev.load_split(root, "train")
    valid, _ = ev.load_split(root, "valid", train)
    d = c79.frozen_distributions()
    scores, _ = ev.evaluate(valid, d)
    marginal = np.bincount(ev.I, d["pair"], minlength=60) + np.bincount(ev.J, d["pair"], minlength=60)
    support = ev.BITS[marginal > 0].sum()
    pos = uniform_indices(15360, 512).reshape(256, 2) % 60
    flat = ev.BITS[pos[:, 0]] | ev.BITS[pos[:, 1]]
    blind = [x for qs in valid.values() for q in qs for x in q
             if x.cells and not any(support & mask for mask in x.cells.values())]
    contrasts = [("all", "pair", "matched"), ("all", "guarded", "pair"),
                 ("edge", "guarded", "pair"), ("all", "guarded", "power_2.5")]
    # The tuned frequency control is called power_2.5, directly from the artifact.
    stats = {}
    for group, a, b in contrasts:
        z = scores[group]
        stats[f"{group}_{a}_minus_{b}"] = ev.compare((z[a] - z[b])[:, None])[0]
    return dict(exploratory=True, pct=ev.describe(scores), cell_prob=marginal.tolist(),
                nonzero_cells=int(sum(marginal > 0)), additional_blind=len(blind),
                blind_at_edge=sum(x.edge for x in blind),
                blind_but_flat_hit=sum(any(flat[t] & m for t, m in x.cells.items()) for x in blind),
                comparisons=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, help="Write a new local blind review list")
    parser.add_argument("--annotations", type=Path, help="Add explicitly post-hoc coverage diagnostics")
    args = parser.parse_args()
    result = replay(args.review)
    if args.annotations:
        result["posthoc"] = posthoc(args.annotations)
    print(json.dumps(result, indent=2, allow_nan=False))
