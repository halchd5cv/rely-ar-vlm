"""Compute overall, domain-stratified, and per-class metrics from predictions.jsonl.

No model is needed: every number is derived deterministically from raw cosine
scores and decisions saved by run_baseline.py.

    .venv\\Scripts\\python.exe research\\eval\\report.py research\\results\\<run>
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import UNKNOWN, aurc, auroc, bootstrap_ci, ece, fpr_at_tpr, macro_f1

LOGIT_SCALE = 100.0
SMALL_SAMPLE = 200


def softmax(x):
    z = np.exp(x - x.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def rate(mask, subset):
    return float(np.mean(mask[subset])) if subset.any() else float("nan")


def calibration_table(confidence, correct, bins=10):
    """Reliability diagram summary across equal-width confidence bins."""
    c, y = np.asarray(confidence, float), np.asarray(correct, float)
    if not len(c):
        return []
    index = np.clip(np.ceil(c * bins).astype(int) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = index == b
        if m.any():
            conf_m, acc_m = float(c[m].mean()), float(y[m].mean())
            rows.append({
                "bin": f"({b / bins:.1f}, {(b + 1) / bins:.1f}]",
                "n": int(m.sum()),
                "mean_conf": round(conf_m, 4),
                "accuracy": round(acc_m, 4),
                "overconfidence": round(conf_m - acc_m, 4),
            })
    return rows


def evaluate(records):
    categories = list(records[0]["cos"])
    known = [c for c in categories if c != UNKNOWN]
    known_idx = [categories.index(c) for c in known]
    labels = np.array([r["label"] for r in records])
    domains = np.array([r.get("domain", "default") for r in records])
    decisions = np.array([r["decision"] for r in records])
    cos = np.array([[r["cos"][c] for c in categories] for r in records])

    has_probs = all("probs" in r for r in records)
    if has_probs:
        probs = np.array([[r["probs"][c] for c in known] for r in records], dtype=float)
    else:
        probs = softmax(LOGIT_SCALE * cos)[:, known_idx]
    msp = probs.max(axis=1)
    maxcos = cos[:, known_idx].max(axis=1)
    has_knownness = all("knownness" in r for r in records)
    score_ood = np.array([float(r["knownness"]) for r in records], dtype=float) if has_knownness else msp
    conditional = probs if has_probs else softmax(LOGIT_SCALE * cos[:, known_idx])
    known_confidence = conditional.max(axis=1)
    top1 = np.array(known)[conditional.argmax(axis=1)]
    is_known = labels != UNKNOWN
    correct = top1 == labels

    f1_ci = bootstrap_ci(lambda t, p: macro_f1(t, p, known), labels, decisions)
    auroc_ci = (
        bootstrap_ci(lambda s, k: auroc(s[k], s[~k]), msp, is_known)
        if is_known.any() and (~is_known).any()
        else (float("nan"), float("nan"))
    )
    auroc_kn_ci = (
        bootstrap_ci(lambda s, k: auroc(s[k], s[~k]), score_ood, is_known)
        if has_knownness and is_known.any() and (~is_known).any()
        else None
    )

    # 1. Stratified domain analysis (Clean vs Context-Biased, Near-OOD vs Far-OOD)
    by_domain = {}
    for dom in sorted(set(domains)):
        sub = domains == dom
        sub_known = sub & is_known
        sub_unk = sub & (~is_known)
        entry = {"n": int(sub.sum()), "n_known": int(sub_known.sum()), "n_unknown": int(sub_unk.sum())}
        if sub_known.any():
            entry.update({
                "known_macro_f1": macro_f1(labels[sub], decisions[sub], known),
                "known_accept_accuracy": rate(decisions == labels, sub_known),
                "closed_set_top1_accuracy": rate(correct, sub_known),
                "known_false_reject_rate": rate(decisions == UNKNOWN, sub_known),
                "known_confusion_rate": rate((decisions != labels) & (decisions != UNKNOWN), sub_known),
                "ece_known_msp_15bins": ece(known_confidence[sub_known], correct[sub_known]),
            })
        if sub_unk.any():
            entry.update({
                "unknown_false_accept_rate": rate(decisions != UNKNOWN, sub_unk),
                "mean_msp": float(msp[sub_unk].mean()),
                "auroc_vs_all_known_msp": auroc(msp[is_known], msp[sub_unk]) if is_known.any() else float("nan"),
                "fpr_at_95tpr_vs_all_known": fpr_at_tpr(score_ood[is_known], score_ood[sub_unk]) if is_known.any() else float("nan"),
            })
            if has_knownness:
                entry["auroc_vs_all_known_knownness"] = (
                    auroc(score_ood[is_known], score_ood[sub_unk]) if is_known.any() else float("nan")
                )
        by_domain[dom] = entry

    # Context bias gap Δ = metric(clean) - metric(context)
    bias_diagnosis = {}
    if "clean" in by_domain and "context" in by_domain:
        c_dom, x_dom = by_domain["clean"], by_domain["context"]
        bias_diagnosis = {
            "macro_f1_drop_clean_to_context": round(c_dom["known_macro_f1"] - x_dom["known_macro_f1"], 4),
            "closed_top1_drop_clean_to_context": round(c_dom["closed_set_top1_accuracy"] - x_dom["closed_set_top1_accuracy"], 4),
            "confusion_increase_clean_to_context": round(x_dom["known_confusion_rate"] - c_dom["known_confusion_rate"], 4),
            "false_reject_increase_clean_to_context": round(x_dom["known_false_reject_rate"] - c_dom["known_false_reject_rate"], 4),
        }

    # 2. Per-class breakdown
    by_class = {}
    for cls in known:
        sub = labels == cls
        if not sub.any():
            continue
        wrong_accepted = sub & (decisions != cls) & (decisions != UNKNOWN)
        top_conf = "-"
        if wrong_accepted.any():
            vals, cnts = np.unique(decisions[wrong_accepted], return_counts=True)
            top_conf = f"{vals[np.argmax(cnts)]} ({int(cnts.max())})"
        tp = int(np.sum((decisions == cls) & sub))
        fp = int(np.sum((decisions == cls) & ~sub))
        fn = int(np.sum((decisions != cls) & sub))
        f1_c = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        by_class[cls] = {
            "n": int(sub.sum()),
            "f1": round(float(f1_c), 4),
            "accept_acc": round(rate(decisions == cls, sub), 4),
            "closed_top1_acc": round(rate(correct, sub), 4),
            "false_reject": round(rate(decisions == UNKNOWN, sub), 4),
            "confusion": round(rate(wrong_accepted, sub), 4),
            "top_confused_as": top_conf,
        }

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
            **({
                "auroc_knownness": auroc(score_ood[is_known], score_ood[~is_known]),
                "auroc_knownness_ci95": auroc_kn_ci,
                "fpr_at_95tpr_knownness": fpr_at_tpr(score_ood[is_known], score_ood[~is_known]),
                "aurc_knownness": aurc(score_ood, correct),
            } if has_knownness else {}),
            "auroc_maxcos": auroc(maxcos[is_known], maxcos[~is_known]),
            "fpr_at_95tpr_msp": fpr_at_tpr(msp[is_known], msp[~is_known]),
            "aurc_msp": aurc(msp, correct),
            "ece_known_msp_15bins": ece(known_confidence[is_known], correct[is_known]),
        },
        "bias_diagnosis": bias_diagnosis,
        "by_domain": by_domain,
        "by_class": by_class,
        "calibration_bins_known": calibration_table(known_confidence[is_known], correct[is_known], bins=10),
        "latency_ms": {
            "median": float(np.median([r["latency_ms"] for r in records])),
            "p95": float(np.percentile([r["latency_ms"] for r in records], 95)),
        },
    }
    rows = [(r["id"], r.get("domain", "-"), r["label"], r["decision"], t, float(m), float(c))
            for r, t, m, c in zip(records, top1, msp, maxcos)]
    return metrics, rows


def fmt(value):
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(fmt(v) for v in value) + "]"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def render_markdown(name, metrics, rows):
    lines = [f"# Report: {name}", ""]
    if metrics["n"] < SMALL_SAMPLE:
        lines += [f"> 样本量 n={metrics['n']} < {SMALL_SAMPLE}：仅用于验证评测流程，置信区间极宽，不能作为论文结论。", ""]
    lines += [f"n = {metrics['n']}（已知 {metrics['n_known']} / 未知 {metrics['n_unknown']}）", ""]

    for group in ["operating_point", "threshold_free", "bias_diagnosis", "latency_ms"]:
        if not metrics.get(group):
            continue
        lines += [f"## {group}", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {fmt(v)} |" for k, v in metrics[group].items()] + [""]

    if metrics["by_domain"]:
        lines += ["## by_domain", "", "| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for dom, d in metrics["by_domain"].items():
            cell = lambda k: fmt(d[k]) if k in d else "-"
            lines.append(
                f"| {dom} | {d['n']} | {cell('known_macro_f1')} | {cell('known_accept_accuracy')} | "
                f"{cell('closed_set_top1_accuracy')} | {cell('known_false_reject_rate')} | {cell('known_confusion_rate')} | "
                f"{cell('unknown_false_accept_rate')} | {cell('auroc_vs_all_known_msp')} | {cell('fpr_at_95tpr_vs_all_known')} |"
            )
        lines.append("")

    if metrics["by_class"]:
        lines += ["## by_class", "", "| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for cls, c in metrics["by_class"].items():
            lines.append(
                f"| {cls} | {c['n']} | {fmt(c['f1'])} | {fmt(c['accept_acc'])} | {fmt(c['closed_top1_acc'])} | "
                f"{fmt(c['false_reject'])} | {fmt(c['confusion'])} | {c['top_confused_as']} |"
            )
        lines.append("")

    if metrics["calibration_bins_known"]:
        lines += ["## calibration_bins_known (10 equal-width MSP bins)", "",
                  "| bin | n | mean_conf | accuracy | overconfidence |", "|---|---:|---:|---:|---:|"]
        for b in metrics["calibration_bins_known"]:
            lines.append(f"| {b['bin']} | {b['n']} | {fmt(b['mean_conf'])} | {fmt(b['accuracy'])} | {fmt(b['overconfidence'])} |")
        lines.append("")

    shown = rows if len(rows) <= 60 else [r for r in rows if r[2] != r[3]][:50]
    heading = "per-sample" if len(rows) <= 60 else f"error-samples (showing {len(shown)} of {sum(r[2] != r[3] for r in rows)} errors)"
    lines += [f"## {heading}", "", "| id | domain | label | decision | top1 | msp | maxcos |", "|---|---|---|---|---|---:|---:|"]
    lines += [f"| {i} | {dom} | {l} | {d} | {t} | {m:.4f} | {c:.4f} |" for i, dom, l, d, t, m, c in shown]
    return "\n".join(lines) + "\n"


def main():
    run = Path(sys.argv[1])
    records = [json.loads(line) for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    metrics, rows = evaluate(records)
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(run.name, metrics, rows)
    (run / "report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
