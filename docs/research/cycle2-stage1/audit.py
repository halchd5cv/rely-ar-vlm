"""CPU-only inventory and E5 screening. Run from any directory with NumPy."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
RESEARCH = OUT.parents[2] / "research"
ROOT = RESEARCH / "results/baselines_2026"
PILOT = ROOT.parent / "visual_memory_pilot_archive"
SCAN = ROOT / "cycle2_position_scan_dev32_run43"
AXES = ROOT / "cycle2_axis_controls_dev32_run44_e9"


def write(name, header, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def inventory():
    def ids(path):
        return {json.loads(line)["video_id"] for line in path.read_text(encoding="utf8").splitlines() if line.strip()}

    with (OUT / "videomme_ids.csv").open(encoding="utf8") as f:
        catalog = dict(csv.reader(list(f)[1:]))
    history = ids(RESEARCH / "data/manifests/excluded_history_videos.jsonl")
    sealed = ids(ROOT / "blind_long_512f_run39/manifests/videomme_blind_long_512f_run39.jsonl")
    dev = ids(PILOT / "videomme_unseen_long32_128f.jsonl")
    assert history == ids(PILOT / "videomme_pilot_20v.jsonl") | ids(PILOT / "videomme_unseen_all.jsonl")
    assert len(history) == 116 and len(sealed) == 60 and not history & sealed
    assert len(dev) == 32 and dev <= history and history | sealed <= catalog.keys()
    assert Counter(catalog.values()) == {"short": 300, "medium": 300, "long": 300}
    seen = set()
    for path in ROOT.parent.rglob("*.jsonl"):
        if "run39" not in str(path):
            seen.update(re.findall(r'"video_id"\s*:\s*"([^"]+)"', path.read_text(encoding="utf8")))
    assert seen & catalog.keys() <= history | sealed, "Newly exposed video IDs require review"
    write("long_registry.csv", ["video_id", "status"],
          ((v, "sealed39" if v in sealed else "dev32" if v in dev else
            "history" if v in history else "reserve") for v in sorted(catalog) if catalog[v] == "long"))
    return dev


def load(folder, names):
    cells = {a: {} for a in names}
    for path in sorted(folder.glob("video_*.jsonl")):
        for line in path.read_text(encoding="utf8").splitlines():
            x = json.loads(line)
            if x["arm"] not in cells:
                continue
            key = x["video_id"], x["question_id"], x["shift"]
            arm = cells[x["arm"]]
            assert key not in arm and x["shift"] in range(4)
            # Undo cyclic option order before comparing distributions.
            logits = np.roll([x["option_logits"][k] for k in "ABCD"], -x["shift"])
            y, pred = ["ABCD".index(x[k]) for k in ("original_answer", "original_pred")]
            assert np.isfinite(logits).all() and logits[pred] == logits.max()
            assert (pred == y) == x["correct"] and (y+x["shift"]) % 4 == "ABCD".index(x["answer"])
            arm[key] = (logits.tolist(), pred, y)
    return cells


def screen(dev):
    cells = load(SCAN, ["A1", "B1", "C1"])
    cells.update(load(AXES, ["full_orig", "full_T", "full_H", "full_W", "full_HW", "full_THW"]))
    assert cells.pop("A1") == cells["full_orig"]
    keys = sorted(cells["full_orig"])
    assert Counter(v for v, q, s in keys) == {v: 12 for v in dev}
    assert all(sorted(c) == keys for c in cells.values())
    assert len({(v, q) for v, q, s in keys}) == 96
    y = np.array([cells["full_orig"][k][2] for k in keys])
    assert (y.reshape(-1, 4) == y.reshape(-1, 4)[:, :1]).all()
    metrics, probs, stable = {}, {}, {}
    for a, c in cells.items():
        z, pred, labels = map(np.array, zip(*(c[k] for k in keys)))
        assert np.array_equal(labels, y)
        p = np.exp(z-z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        probs[a] = p
        # Four-option temperature 1. Multiclass Brier sums over classes.
        metrics[a] = np.column_stack([pred == y, -np.log(p[np.arange(len(y)), y]),
                                      ((p-np.eye(4)[y])**2).sum(axis=1)])
        stable[a] = int((np.ptp(pred.reshape(-1, 4), axis=1) == 0).sum())
    draws = np.random.default_rng(55).integers(32, size=(10000, 32))
    rows, pairs = [], []
    for a, x in metrics.items():
        diff = (x-metrics["full_orig"]).reshape(32, 12, 3).mean(axis=1)
        lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975], axis=0)
        rows.append([a, *x.mean(axis=0), stable[a], *lo, *hi])
        if a.startswith("full"):
            for b in ("B1", "C1"):
                # Count teacher rescues and regressions on identical question/order pairs.
                delta = x[:, 0]-metrics[b][:, 0]
                kl = (probs[a]*np.log(probs[a]/probs[b])).sum(axis=1)
                pairs.append([a, b, int((delta > 0).sum()), int((delta < 0).sum()), kl.mean()])
    write("teacher.csv", ["arm", "accuracy", "nll", "brier", "stable_questions",
                          "delta_acc_lo", "delta_nll_lo", "delta_brier_lo",
                          "delta_acc_hi", "delta_nll_hi", "delta_brier_hi"], rows)
    write("teacher_pairs.csv", ["teacher", "budget_arm", "teacher_only_correct",
                                "compressed_only_correct", "mean_kl_teacher_to_compressed"], pairs)
    source = ROOT / "dev32_compression_flips_e1/dev32_all_questions.json"
    groups = {(x["video_id"], x["question_id"]): x["quadrant"]
              for x in json.loads(source.read_text(encoding="utf8"))["questions"]}
    tags = np.array([groups[v, q] for v, q, s in keys])
    for i in range(0, len(keys), 4):
        assert tags[i] == f'f{int(metrics["full_orig"][i, 0])}_c{int(metrics["B1"][i, 0])}'
    write("teacher_groups.csv", ["E1_quadrant", "questions", "arm", "accuracy", "nll", "brier", "correct_shifts_123"],
          ((tag, int((tags == tag).sum()//4), a, *x[tags == tag].mean(axis=0),
            int(x[tags == tag, 0].reshape(-1, 4)[:, 1:].sum()))
           for tag in sorted(set(tags)) for a, x in metrics.items()))


if __name__ == "__main__":
    screen(inventory())
    files = ["videomme_ids.csv", "long_registry.csv", "teacher.csv", "teacher_pairs.csv", "teacher_groups.csv"]
    (OUT / "SHA256SUMS").write_bytes("".join(
        f"{hashlib.sha256((OUT / f).read_bytes()).hexdigest()}  {f}\n" for f in files).encode())
