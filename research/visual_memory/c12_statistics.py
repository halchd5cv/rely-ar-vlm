"""Paired video-level inference for C11 and C12. No accuracy-based arm selection."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def holm(p):
    p = np.asarray(p)
    order = p.argsort()
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, adjusted[order.argsort()])


def analyze(rows, out: Path):
    lookup = {}
    answers = {}
    for r in rows:
        q = r["video_id"], r["question_id"]
        s = r["shift"]
        k = q, s, r["mode"], r["arm"]
        x = np.roll(np.array(r["logits"], dtype=float), -s)
        gt = "ABCD".index(r["answer"])
        pred = (int(np.roll(x, s).argmax()) - s) % 4
        if (k in lookup or x.shape != (4,) or not np.isfinite(x).all()
                or answers.setdefault(q, gt) != gt or r["pred"] != "ABCD"[pred]
                or r["correct"] != int(pred == gt)
                or r["margin"] != x[gt] - np.delete(x, gt).max()):
            raise ValueError(f"Invalid paired score {k}")
        lookup[k] = r
    if len(answers) != 96 or set(Counter(v for v, q in answers).values()) != {3}:
        raise ValueError("Expected 32 complete video clusters")
    arms = {r["arm"] for r in rows}
    flux = "fluxmem_cap1900" if "fluxmem_cap1900" in arms else "fluxmem"
    comparators = ["uniform_1900", "stc_1900", flux, "videomemcomp"]
    blind = ["merge_1900", *comparators]
    specs = [(a, "T33", a, "orig") for a in ["full", *blind]]
    for mode in ("orig", "T33"):
        specs += [("merge_1900", mode, b, mode) for b in comparators]
        specs += [(a, mode, "full", mode) for a in blind]
        for cap in (1900, 3800):
            merge = f"merge_{cap}"
            raw = f"raw_{cap}"
            if raw in arms:
                specs += [(raw, mode, "full", mode), (merge, mode, raw, mode)]
            for variant in ("d_1d", "d_tpack", "visual_1d", "no_hw"):
                name = f"{variant}_{cap}"
                if name in arms:
                    specs.append((name, mode, merge, mode))

    # All contrasts, both metrics and both splits form ONE multiplicity family.
    differences, results, common = [], [], []
    for q in sorted(answers):
        for s in range(4):
            ref = lookup[q,s,"T33","full"]
            if ref["correct"] and not any(lookup[q,s,"T33",a]["correct"] for a in blind):
                common.append(dict(video=q[0], question=q[1], shift=s, answer=ref["answer"],
                                   full_margin=ref["margin"], **{a:lookup[q,s,"T33",a]["pred"] for a in blind}))
    for tag, shifts in [("all4", range(4)), ("held123", range(1,4))]:
        for a, ma, b, mb in specs:
            for metric in ("correct", "margin"):
                d = np.array([lookup[q,s,ma,a][metric]-lookup[q,s,mb,b][metric]
                              for q in sorted(answers) for s in shifts], dtype=float)
                if metric == "correct":
                    d *= 100
                differences.append(d.reshape(32, -1).mean(axis=1))
                results.append(dict(split=tag, left=a, mode_left=ma, right=b, mode_right=mb,
                                    metric="acc_pp" if metric == "correct" else metric))
    delta = np.array(differences)
    rng = np.random.default_rng(55)
    observed = delta.mean(1)
    draws = rng.integers(32, size=(10000,32))
    ci = np.array([np.quantile(d[draws].mean(1), [.025,.975]) for d in delta]).T
    # Paired two-sided randomization under sign symmetry. Never permute individual answers.
    exceed = np.zeros(len(delta))
    for _ in range(20):
        signs = rng.choice([-1., 1.], size=(32,5000))
        exceed += (np.abs(np.einsum("ij,jk->ik", delta, signs) / 32) >= np.abs(observed[:,None])-1e-10).sum(1)
    p = (exceed + 1)/100001
    for i, adj in enumerate(holm(p)):
        results[i].update(delta=round(observed[i],6), low=round(ci[0,i],6), high=round(ci[1,i],6),
                          p=round(p[i],6), holm=round(adj,6))
    for name, fields, records in [
        ("adjusted.csv", list(results[0]), results),
        ("common_T33.csv", ["video","question","shift","answer","full_margin",*blind], common),
    ]:
        with (out/name).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
