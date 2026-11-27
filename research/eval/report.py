"""Compute all metrics from a run's predictions.jsonl. No model is needed.

    .venv\\Scripts\\python.exe research\\eval\\report.py research\\results\\<run>

Writes metrics.json and report.md next to the raw predictions.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import UNKNOWN, aurc, auroc, bootstrap_ci, ece, fpr_at_tpr, macro_f1

# CLIP turns cosine similarity into logits with a learned temperature;
# for ViT-B/32 exp(logit_scale) is clamped at 100.
LOGIT_SCALE = 100.0
SMALL_SAMPLE = 200


def softmax(x):
    z = np.exp(x - x.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def evaluate(records):
    categories = list(records[0]["cos"])
    known = [c for c in categories if c != UNKNOWN]
    known_idx = [categories.index(c) for c in known]
    labels = np.array([r["label"] for r in records])
    decisions = np.array([r["decision"] for r in records])
    cos = np.array([[r["cos"][c] for c in categories] for r in records])

    # p = softmax(100 · cos) over all groups, including the explicit "other" prompts.
    probs = softmax(LOGIT_SCALE * cos)[:, known_idx]
    msp = probs.max(axis=1)                       # maximum softmax probability
    maxcos = cos[:, known_idx].max(axis=1)        # raw similarity, no temperature
    top1 = np.array(known)[probs.argmax(axis=1)]  # closed-set guess ignoring thresholds
    is_known = labels != UNKNOWN
    correct = top1 == labels                      # always False for unknown images

    def rate(mask, subset):
        return float(np.mean(mask[subset])) if subset.any() else float("nan")

    f1_ci = bootstrap_ci(lambda t, p: macro_f1(t, p, known), labels, decisions)
    auroc_ci = bootstrap_ci(lambda s, k: auroc(s[k], s[~k]), msp, is_known)
    metrics = {
        "n": len(records), "n_known": int(is_known.sum()), "n_unknown": int((~is_known).sum()),
        "operating_point": {
            "known_macro_f1": macro_f1(labels, decisions, known),
            "known_macro_f1_ci95": f1_ci,
            "known_accept_accuracy": rate(decisions == labels, is_known),
            "known_false_reject_rate": rate(decisions == UNKNOWN, is_known),
            "known_confusion_rate": rate((decisions != labels) & (decisions != UNKNOWN), is_known),
            "unknown_false_accept_rate": rate(decisions != UNKNOWN, ~is_known),
        },
        "threshold_free": {
            "closed_set_top1_accuracy": rate(correct, is_known),
            "auroc_msp": auroc(msp[is_known], msp[~is_known]),
            "auroc_msp_ci95": auroc_ci,
            "auroc_maxcos": auroc(maxcos[is_known], maxcos[~is_known]),
            "fpr_at_95tpr_msp": fpr_at_tpr(msp[is_known], msp[~is_known]),
            "aurc_msp": aurc(msp, correct),
            "ece_known_msp_15bins": ece(msp[is_known], correct[is_known]),
        },
        "latency_ms": {
            "median": float(np.median([r["latency_ms"] for r in records])),
            "p95": float(np.percentile([r["latency_ms"] for r in records], 95)),
        },
    }
    rows = [(r["id"], r["label"], r["decision"], t, m, c)
            for r, t, m, c in zip(records, top1, msp, maxcos)]
    return metrics, rows


def fmt(value):
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(fmt(v) for v in value) + "]"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def main():
    run = Path(sys.argv[1])
    records = [json.loads(line) for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    metrics, rows = evaluate(records)
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    lines = [f"# Report: {run.name}", ""]
    if metrics["n"] < SMALL_SAMPLE:
        lines += [f"> 样本量 n={metrics['n']} < {SMALL_SAMPLE}：仅用于验证评测流程，置信区间极宽，不能作为论文结论。", ""]
    lines += [f"n = {metrics['n']}（已知 {metrics['n_known']} / 未知 {metrics['n_unknown']}）", ""]
    for group in ["operating_point", "threshold_free", "latency_ms"]:
        lines += [f"## {group}", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {fmt(v)} |" for k, v in metrics[group].items()] + [""]
    lines += ["## per-sample", "", "| id | label | decision | top1 | msp | maxcos |", "|---|---|---|---|---|---|"]
    lines += [f"| {i} | {l} | {d} | {t} | {m:.4f} | {c:.4f} |" for i, l, d, t, m, c in rows]
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
