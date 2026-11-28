"""Recompute the local B/32 table from verified six-decimal archived scores."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
RESEARCH = RESULTS.parent
sys.path[:0] = [str(RESEARCH / "eval"), str(RESEARCH / "methods")]
from gla_calibrator import cross_validate_gla
from metrics import ece, fpr_at_tpr, macro_f1
from report import softmax


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


manifest = RESEARCH / "data/manifests/rely-diag-v2.csv"
rows = read_csv(manifest)
original = read_csv(RESEARCH / "data/manifests/rely-diag-v1.csv")
ids = [r["id"] for r in rows]
labels = np.array([r["label"] for r in rows])
domains = np.array([r["domain"] for r in rows])
known = labels != "other"
near = domains == "near-ood"
archives = {}
for file in sorted(RESULTS.glob("rely-diag-v1-*/predictions.jsonl")):
    records = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    by_id = {r["id"]: r for r in records}
    assert len(records) == len(by_id) == len(original)
    for row in original:
        assert all(by_id[row["id"]][k] == row[k] for k in ("sha256", "domain", "label"))
    archives[file.parent.name.removeprefix("rely-diag-v1-")] = [by_id[i] for i in ids]

categories = list(next(iter(archives.values()))[0]["cos"])
classes = [c for c in categories if c != "other"]
assert categories == classes + ["other"]


def cosine(name):
    return np.array([[r["cos"][c] for c in categories] for r in archives[name]])


adapter_runs = {
    "fp32-onnx-oof5": ("causal_gla_adapter", "fp32-onnx-zeroshot"),
    "int8-qaat-oof5": ("causal_gla_adapter_int8", "clip-b32-zeroshot"),
    "trained-causal-gla-onnx-int8": ("causal_gla_adapter", "clip-b32-zeroshot"),
}
table = []
folds = {}
predictions = []
for name, recs in archives.items():
    refit = name.endswith("-oof5") or name in adapter_runs
    if refit:
        logits = 100.0 * cosine(name)
        if name in adapter_runs:
            weight, baseline = adapter_runs[name]
            with np.load(RESULTS / "trained-causal-gla" / (weight + ".npz")) as w:
                tuned = float(w["logit_scale"]) * cosine(name)
                native = 100.0 * cosine(baseline)
                tuned[:, :-1] -= float(w.get("gamma_src_infer", w["gamma_src"])) * np.log(w["prior_src"].clip(1e-6))
                native[:, :-1] -= float(w["gamma_zs"]) * np.log(w["prior_zs"].clip(1e-6))
                logits = (tuned + native) / 2  # all three archived runs specify lambda_zs=1
        fit = cross_validate_gla(logits[:, :-1], logits[:, -1], labels, domains, classes,
                                 n_splits=5, seed=42, max_ood_far=0.06)
        decision, probs, score = fit["decisions"], fit["probs"], fit["knownness"]
        folds[name] = fit["fold_configs"]
    else:
        decision = np.array([r["decision"] for r in recs])
        if "probs" in recs[0]:
            probs = np.array([[r["probs"][c] for c in classes] for r in recs])
            score = np.array([r["knownness"] for r in recs])
        else:
            logits = 100 * cosine(name)
            probs = softmax(logits[:, :-1])
            score = softmax(logits)[:, :-1].max(axis=1)
    context = domains == "context"
    clean = domains == "clean"
    ctx_classes = [c for c in classes if (labels[context] == c).any()]
    fa = int(((decision != "other") & ~known).sum())
    correct = np.array(classes)[probs.argmax(axis=1)] == labels
    table.append([name, "v2-OOF5" if refit else "fixed",
                  macro_f1(labels, decision, classes), macro_f1(labels[clean], decision[clean], classes),
                  macro_f1(labels[context], decision[context], ctx_classes), fa,
                  fa / (~known).sum(), fpr_at_tpr(score[known], score[near]),
                  ece(probs[known].max(axis=1), correct[known])])
    for i, row in enumerate(rows):
        predictions.append(dict(method=name, id=row["id"], label=row["label"], decision=str(decision[i]),
                                knownness=float(score[i]), probs=dict(zip(classes,probs[i].tolist()))))

with (OUT / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["method","protocol","known_macro_f1","clean_f1_7","context_f1_supported",
                     "false_accepts","far","near_fpr95","ece_known_conditional"])
    writer.writerows(table)
(OUT / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
(OUT / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8")
print("manifest", hashlib.sha256(manifest.read_bytes()).hexdigest(), "context", ctx_classes)
for row in table:
    print(row[0], *[round(x, 4) for x in row[2:]])
