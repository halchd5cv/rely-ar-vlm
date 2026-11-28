"""Paired statistical comparison between two open-set evaluation runs.

Computes exact two-sided McNemar test and paired bootstrap 95% confidence
intervals for deltas in Macro-F1, Context-F1, Clean->Context drop, Known ECE,
and Near-OOD FPR@95TPR.

Usage:
    .venv\\Scripts\\python.exe research\\eval\\compare.py \\
        research\\results\\rely-diag-v1-clip-b32-zeroshot \\
        research\\results\\rely-diag-v1-causal-gla-oof5
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import UNKNOWN, bootstrap_ci, ece, fpr_at_tpr, macro_f1, mcnemar
from report import LOGIT_SCALE, softmax


def _load(run_dir):
    rows = [json.loads(line) for line in (Path(run_dir) / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    indexed = {r["id"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate prediction IDs in {run_dir}")
    return indexed


def _extract_arrays(records):
    categories = list(records[0]["cos"])
    known = [c for c in categories if c != UNKNOWN]
    known_idx = [categories.index(c) for c in known]
    labels = np.array([r["label"] for r in records])
    domains = np.array([r.get("domain", "default") for r in records])
    decisions = np.array([r["decision"] for r in records])
    cos = np.array([[r["cos"][c] for c in categories] for r in records])
    if all("probs" in r for r in records):
        probs = np.array([[r["probs"][c] for c in known] for r in records], dtype=float)
    else:
        probs = softmax(LOGIT_SCALE * cos)[:, known_idx]
    msp = probs.max(axis=1)
    conditional = probs if "probs" in records[0] else softmax(LOGIT_SCALE * cos[:, known_idx])
    top1 = np.array(known)[conditional.argmax(axis=1)]
    ood_score = np.array([float(r["knownness"]) for r in records], dtype=float) if all("knownness" in r for r in records) else msp
    return known, labels, domains, decisions, conditional.max(axis=1), top1, ood_score


def compare_runs(base_dir, cand_dir, n_boot=2000, seed=0, source_groups=None):
    base_map, cand_map = _load(base_dir), _load(cand_dir)
    if base_map.keys() != cand_map.keys():
        raise ValueError("Paired runs have different sample IDs")
    ids = sorted(base_map)
    for i in ids:
        for field in ("sha256", "label", "domain"):
            if not base_map[i].get(field) or base_map[i][field] != cand_map[i].get(field):
                raise ValueError(f"Paired sample {i} disagrees on {field}")
    if not ids:
        raise ValueError("No overlapping sample ids between runs.")
    groups = [source_groups[i] for i in ids] if source_groups is not None else None
    base_rows = [base_map[i] for i in ids]
    cand_rows = [cand_map[i] for i in ids]

    known, labels, domains, dec_a, msp_a, top1_a, ood_a = _extract_arrays(base_rows)
    _, _, _, dec_b, msp_b, top1_b, ood_b = _extract_arrays(cand_rows)

    correct_a = dec_a == labels
    correct_b = dec_b == labels
    ctx = domains == "context"
    cln = domains == "clean"
    is_known = labels != UNKNOWN
    near_ood = domains == "near-ood"

    b_all, c_all, p_all = mcnemar(correct_a, correct_b)
    b_ctx, c_ctx, p_ctx = mcnemar(correct_a[ctx], correct_b[ctx]) if ctx.any() else (0, 0, 1.0)

    def delta_f1(y, pa, pb):
        return macro_f1(y, pb, known) - macro_f1(y, pa, known)

    def delta_ctx_f1(y, d, pa, pb):
        m = d == "context"
        return macro_f1(y[m], pb[m], known) - macro_f1(y[m], pa[m], known) if m.any() else float("nan")

    def delta_ece(y, ca, ta, cb, tb):
        k = y != UNKNOWN
        return (ece(cb[k], tb[k] == y[k]) - ece(ca[k], ta[k] == y[k])) if k.any() else float("nan")

    def delta_near_fpr(y, d, sa, sb):
        k, n_ood = y != UNKNOWN, d == "near-ood"
        if not (k.any() and n_ood.any()):
            return float("nan")
        return fpr_at_tpr(sb[k], sb[n_ood]) - fpr_at_tpr(sa[k], sa[n_ood])

    d_f1 = delta_f1(labels, dec_a, dec_b)
    d_f1_ci = bootstrap_ci(delta_f1, labels, dec_a, dec_b, n_boot=n_boot, seed=seed, groups=groups)
    d_ctx = delta_ctx_f1(labels, domains, dec_a, dec_b)
    d_ctx_ci = bootstrap_ci(delta_ctx_f1, labels, domains, dec_a, dec_b, n_boot=n_boot, seed=seed, groups=groups)
    d_ece = delta_ece(labels, msp_a, top1_a, msp_b, top1_b)
    d_ece_ci = bootstrap_ci(delta_ece, labels, msp_a, top1_a, msp_b, top1_b, n_boot=n_boot, seed=seed, groups=groups)
    d_fpr = delta_near_fpr(labels, domains, ood_a, ood_b)
    d_fpr_ci = bootstrap_ci(delta_near_fpr, labels, domains, ood_a, ood_b, n_boot=n_boot, seed=seed, groups=groups)

    return {
        "n_paired": len(ids),
        "bootstrap_unit": "sample" if groups is None else "source_group",
        "n_units": len(ids) if groups is None else len(set(groups)),
        "baseline": Path(base_dir).name,
        "candidate": Path(cand_dir).name,
        "mcnemar_overall": {"base_only_right": b_all, "cand_only_right": c_all, "p_value": p_all},
        "mcnemar_context": {"base_only_right": b_ctx, "cand_only_right": c_ctx, "p_value": p_ctx},
        "delta_macro_f1": {"delta": round(d_f1, 4), "ci95": [round(x, 4) for x in d_f1_ci]},
        "delta_context_macro_f1": {"delta": round(d_ctx, 4), "ci95": [round(x, 4) for x in d_ctx_ci]},
        "delta_known_ece": {"delta": round(d_ece, 4), "ci95": [round(x, 4) for x in d_ece_ci]},
        "delta_near_ood_fpr95": {"delta": round(d_fpr, 4), "ci95": [round(x, 4) for x in d_fpr_ci]},
    }


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python research/eval/compare.py <baseline_dir> <candidate_dir>")
    res = compare_runs(sys.argv[1], sys.argv[2])
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
