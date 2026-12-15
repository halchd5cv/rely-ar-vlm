"""Join C5 features to local C3 labels only after validating candidate identities."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.visual_memory import c4_predictability as c4
from research.visual_memory import c5_residual_features as gpu


def load_features(folder, ids):
    meta = json.loads((folder / "run.json").read_text(encoding="utf8"))
    if (meta["stage"], meta["scores"], meta["manifest_sha256"], meta["positions"], meta["precision"]) != (
            "c5", list(gpu.SCORES), gpu.c3.a1.DEV32_MANIFEST_SHA256, "orig", "int4"):
        raise ValueError("Unexpected feature protocol")
    scores, alignment = [], []
    for i, (vid, questions, _) in enumerate(ids):
        path = folder / f"video_{i+1:02}.npz"
        with np.load(path) as z:
            def items(j):
                v, qs, _ = ids[j % len(ids)]
                return [{"video_id": v, "question_id": q} for q in qs]

            gpu.validate(z, items(i), items(i+1))
            for mode in c4.MODES:
                with np.load(c4.DATA / f"c3_recovery_{mode}" / path.name) as scan:
                    if not np.array_equal(z["grid"], scan["grid"]) or not np.array_equal(
                            z["backbone"], scan["idx_cand_1900"]):
                        raise ValueError(f"Grid or backbone mismatch: {mode} {vid}")
                    for k, row in enumerate(z["focal"]):
                        if not np.array_equal(np.union1d(z["common"], row), scan["plans"][k]):
                            raise ValueError(f"Candidate mismatch: {mode} {vid} segment {k}")
            scores.append(z["scores"].astype(float))
            alignment.append(z["alignment"].astype(float))
    return np.stack(scores), np.stack(alignment)


def alignment_check(values):
    # Video i-1 was also scored on the three questions of video i.
    diff = values[:, :3] - np.roll(values[:, 3:], 1, axis=0)
    return {name: dict(mean_delta=float(d.mean()), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                       questions=d.size)
            for name, d in zip(("cosine", "log_probability"), diff.transpose(2, 0, 1))}


def evaluate(run, signals, folds):
    _, att, x, u, held, _ = run
    raw = dict(zip(gpu.SCORES, np.moveaxis(signals, -1, 0)))
    scores = dict(raw, l26=att, oracle_gt=u)
    for name, cols in [
        ("c4", ()), ("no_residual", ("raw_cos", "raw_ll")),
        ("cheap", ("raw_cos", "gap", "res_cos")), ("primary", gpu.SCORES),
    ]:
        design = np.concatenate([x["primary"], *(c4.standardize(raw[k])[..., None] for k in cols)], axis=-1)
        scores[name] = c4.predict(design, c4.ranks(u), folds, design)
    for j in (1, 2):
        scores[f"swap{j}"] = np.roll(scores["primary"], -j, axis=1)
    acc = {k: held[..., gpu.c3.ARMS.index(k)] for k in ("cand", "uniform", "v2_l26")}
    table = {}
    for name, pred in scores.items():
        a, rho, recall = c4.evaluate(pred, u, held)
        acc[name] = a
        valid = np.isfinite(rho)
        table[name] = dict(spearman=float(rho[valid].mean()) if valid.any() else None,
                           valid_questions=int(valid.sum()), recall4=float(recall.mean()))
    acc["swap_mean"] = (acc["swap1"] + acc["swap2"]) / 2
    for k, a in acc.items():
        table.setdefault(k, {})["accuracy"] = float(a.mean())
    draws = np.random.default_rng(55).integers(len(folds), size=(10000, len(folds)))
    contrasts = {}
    for k, a in acc.items():
        if k != "primary":
            diff, lo, hi, pos, neg = c4.contrast(acc["primary"], a, draws)
            contrasts[k] = dict(delta_pp=float(diff), ci95_pp=[float(lo), float(hi)], positive=pos, negative=neg)
    passed = (all(contrasts[k]["ci95_pp"][0] > 0 for k in ("no_residual", "swap_mean"))
              and all(contrasts[k]["delta_pp"] > 0 for k in ("cand", "uniform")))
    return dict(metrics=table, primary_minus=contrasts, position_pass=passed,
                per_video_accuracy={k: a.mean(1).tolist() for k, a in acc.items()})


def analyze(folder):
    sums = c4.OUT.parent / "c3-audit/SHA256SUMS"
    hashes = {k: h for h, k in (s.split() for s in sums.read_text().splitlines())}
    runs = {m: c4.load(m, hashes) for m in c4.MODES}
    ids = runs["orig"][0]
    if ids != sorted(ids) or ids != runs["T33"][0]:
        raise ValueError("C3 order mismatch")
    features, check = load_features(folder, ids)
    folds = np.empty(32, int)
    folds[np.random.default_rng(55).permutation(32)] = np.arange(32) // 4
    report = dict(alignment=alignment_check(check), folds=folds.tolist())
    for m, run in runs.items():
        report[m] = evaluate(run, features, folds)
    report["gate_pass"] = all(report[m]["position_pass"] for m in runs)
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=c4.DATA / "c5_residual")
    result = analyze(parser.parse_args().folder)
    print("Alignment:", result["alignment"])
    for mode in c4.MODES:
        print(mode, result[mode]["metrics"]["primary"], result[mode]["position_pass"])
    print("Both positions pass:", result["gate_pass"])
