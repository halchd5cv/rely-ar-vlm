"""CPU replay: dev32 C9 paired SDPA shifts 1–3. E1 is a separate historical check."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from research.visual_memory.analyze_compression_flips import (
    ARM_LABELS, DEFAULT_E1_PATHS, _index_by_key, _load_jsonl, validate_prediction_records,
)
from research.visual_memory.c3_conditional_recovery import plans
from research.visual_memory.c9_common3300 import winners

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/research/c10-failures"
C9 = OUT.parent / "c9-anatomy/sdpa"
DATA = ROOT / "research/results/baselines_2026/cycle2_c9_paired_sdpa"
MODES = ("orig", "T33")
ARMS = ("teacher", "cand", "uniform", "logits")


def decode(scores, label):
    """Undo option rotation AFTER argmax to preserve the recorded first-index tie rule."""
    if scores.shape != (4, 4) or not np.isfinite(scores).all():
        raise ValueError("Invalid C9 scores")
    pred = (scores.argmax(1) - np.arange(4)) % 4
    aligned = np.array([np.roll(row, -i) for i, row in enumerate(scores)])
    margin = aligned[:, label] - np.delete(aligned, label, axis=1).max(1)
    return pred, margin


def repeat(mask):
    """Minimum count across positions, and count at identical shifts. Axes Q x 2 x 3."""
    return mask.sum(2).min(1), mask.all(1).sum(1)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trace_883(paths):
    """Compare indices only. C9 uses a hybrid archive, E11m recomputed merges."""
    path = DATA.parent / "cycle2_evidence_dev3_run44_e11m/results/video_03.npz"
    log = path.with_suffix(".jsonl")
    records = _load_jsonl(log)
    assert {r["question_id"] for r in records} == {"883-1"}
    vid = records[0]["video_id"]
    rows = []
    with np.load(path) as old:
        for f in paths:
            with np.load(f) as z:
                if str(z["video_id"]) != vid:
                    continue
                j = list(z["question_ids"]).index("883-1")
                np.testing.assert_array_equal(old["grid"], z["grid"])
                np.testing.assert_array_equal(old["3800"], z["idx_cand_3800"])
                pool = plans(15360, z["idx_cand_1900"], vid)
                best = winners(z["screen"][j], z["answers"][j])
                for g in best:
                    for seed in range(5):
                        name = f"region{seed}"
                        added = np.setdiff1d(old[name], old["3800"])
                        correct = [r["correct"] for r in records if r["arm"] == name]
                        assert len(correct) == 4 and len(added) == 16
                        rows.append(dict(mode=f.parent.name, seed=seed, e11m_correct_of4=sum(correct),
                                         added_segment_ids=" ".join(map(str, np.unique(added // 960))),
                                         c9_segment=int(g), added_in_plan=np.isin(added, pool[g]).sum(),
                                         shared_with_region=np.isin(old[name], pool[g]).sum(),
                                         shared_with_cand=np.isin(old["3800"], pool[g]).sum()))
    write_csv("883_overlap.csv", rows)
    return [path, log]


def contrasts(t, b):
    """Bootstrap videos, keeping three questions, all shifts and both settings together."""
    transitions = Counter(tuple(map(int, pair)) for pair in
                          np.stack([t[:, 0], b[:, 0], t[:, 1], b[:, 1]], -1).reshape(-1, 4))
    write_csv("transitions.csv", [dict(orig_full=a, orig_cand=b0, T33_full=c, T33_cand=d, count=n)
                                  for (a, b0, c, d), n in sorted(transitions.items())])
    draw = np.random.default_rng(55).integers(32, size=(10000, 32))
    rows = []
    for label, values in (("full", t), ("cand", b), ("harm", t & ~b), ("fix", ~t & b)):
        rates = values.reshape(32, 3, 2, 3).mean((1, 3))
        delta = 100 * (rates[:, 1] - rates[:, 0])
        low, high = np.percentile(delta[draw].mean(1), [2.5, 97.5])
        rows.append(dict(metric=label, delta_pp=round(delta.mean(), 3),
                         low=round(low, 3), high=round(high, 3),
                         orig_only=(values[:, 0] & ~values[:, 1]).sum(),
                         T33_only=(values[:, 1] & ~values[:, 0]).sum(),
                         both=values.all(1).sum()))
    write_csv("position.csv", rows)


def main():
    paths = [DATA / mode / f"video_{i:02}.npz" for mode in MODES for i in range(1, 33)]
    hashes = {path: digest for digest, path in
              (line.split() for line in (C9 / "SHA256SUMS").read_text().splitlines())}
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Changed C9 archive: {path}")
    audit = {(r["mode"], int(r["video"]), int(r["q"])): r for r in
             csv.DictReader((C9 / "questions.csv").read_text(encoding="utf8").splitlines())}
    meta = _index_by_key(_load_jsonl(DEFAULT_E1_PATHS["meta"]), "meta")
    keys = sorted(meta)
    assert len(keys) == 96 and all(len(set(v for v, q in keys[i:i+3])) == 1 for i in range(0,96,3))
    assert len(set(v for v, q in keys)) == 32
    historical = {}
    for arm in ("full512", *ARM_LABELS):
        records = _index_by_key(_load_jsonl(DEFAULT_E1_PATHS[arm]), arm)
        assert records.keys() == meta.keys()
        validate_prediction_records(records, meta, arm)
        historical[arm] = np.array([int(records[key]["correct"]) for key in keys], bool)

    preds, margins, credits = {}, {}, {}
    for mode in MODES:
        for i in range(1, 33):
            with np.load(DATA / mode / f"video_{i:02}.npz") as z:
                for j, q in enumerate(z["question_ids"]):
                    key = str(z["video_id"]), str(q)
                    assert (key, mode) not in preds and z["answers"][j] == meta[key]["answer"]
                    label = "ABCD".index(meta[key]["answer"])
                    pred, margin = map(np.array, zip(*(decode(z[k][j], label) for k in ARMS)))
                    check = audit[mode, i, j+1]
                    ok = pred[:, 1:] == label
                    assert [int(check[k]) for k in ("teacher", "cand", "uniform", "common")] == ok.sum(1).tolist()
                    y = z["selected_credit"][j]
                    assert (ok[0] & ~ok[1]).sum() == int(check["broken"])
                    np.testing.assert_allclose(y[ok[0] & ~ok[1]].sum(), float(check["recovered"]))
                    preds[key, mode], margins[key, mode], credits[key, mode] = pred, margin, y
    # Q x position x arm x permutation. Shift zero selected the oracle, never score it here.
    def stack(data):
        return np.array([[data[key, mode] for mode in MODES] for key in keys])

    pred, margin, y = stack(preds), stack(margins), stack(credits)
    answers = np.array(["ABCD".index(meta[k]["answer"]) for k in keys])
    ok = pred == answers[:, None, None, None]
    t, b, u, c = ok[:, :, :, 1:].transpose(2, 0, 1, 3)
    mt, mb = margin[:, :, :2, 1:].transpose(2, 0, 1, 3)
    harm, fix = t & ~b, ~t & b
    masks = dict(harm=harm, fix=fix, uniform_harm=t & ~u, both=harm & ~u,
                 all_three=harm & ~u & ~c, no_tie=harm & (mt > 0) & (mb < 0),
                 strong=harm & (mt > .5) & (mb < -.5))
    rows = [dict(video=v, question=q, task=meta[v, q]["task_type"]) for v, q in keys]
    for name, mask in masks.items():
        minimum, same = repeat(mask)
        for i, row in enumerate(rows):
            row[name+"_min"] = int(minimum[i])
            row[name+"_same"] = int(same[i])
    for i, row in enumerate(rows):
        for j, mode in enumerate(MODES):
            for a, arm in enumerate(("teacher", "cand", "uniform", "common")):
                row[f"{mode}_{arm}"] = "".join("ABCD"[x] for x in pred[i, j, a, 1:])
            row[mode+"_harm"] = int(harm[i, j].sum())
            row[mode+"_fix"] = int(fix[i, j].sum())
            row[mode+"_recovered"] = round(float(y[i, j][harm[i, j]].sum()), 6)
        row["answer"] = meta[keys[i]]["answer"]
        row.update({"E1_"+a: int(x[i]) for a, x in historical.items()})

    tasks = np.array([r["task"] for r in rows])
    groups = []
    for task in ["ALL", *sorted(set(tasks))]:
        idx = np.ones(len(rows), bool) if task == "ALL" else tasks == task
        for j, mode in enumerate(MODES):
            full, cand = t[idx, j], b[idx, j]
            h, f = harm[idx, j], fix[idx, j]
            groups.append(dict(task=task, mode=mode, videos=len({keys[i][0] for i in np.flatnonzero(idx)}),
                               questions=int(idx.sum()), full_ok=full.sum(), full_wrong=(~full).sum(),
                               harm=h.sum(), fix=f.sum(), net=f.sum()-h.sum(),
                               harm_questions=h.any(1).sum(), harm_2plus=(h.sum(1)>=2).sum(),
                               uniform_also_wrong=(h & ~u[idx,j]).sum(),
                               recovered=round(float(y[idx,j][h].sum()), 6),
                               order_sensitive_full=(full.any(1) & ~full.all(1)).sum(),
                               order_sensitive_cand=(cand.any(1) & ~cand.all(1)).sum()))
    OUT.mkdir(exist_ok=True)
    write_csv("questions.csv", rows)
    write_csv("by_task.csv", groups)
    contrasts(t, b)
    inputs = paths + [DEFAULT_E1_PATHS[k] for k in ("meta", *historical)] + [C9 / "questions.csv"]
    inputs += trace_883(paths)
    (OUT / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
        for p in inputs), encoding="utf8")


if __name__ == "__main__":
    main()
