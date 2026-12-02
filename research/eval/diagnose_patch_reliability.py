"""Replay frozen B/16 scores to study rejection and class confusion on development data.

Run from any directory: python research/eval/diagnose_patch_reliability.py
No image inference is required. The 191 known images are used only for historical
decisions; threshold sweeps and grouped calibration use rely-diag-v2.
"""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from product_vision import PROMPTS
from research.data.context_identity import build_source_groups, load_source_groups
from research.methods.gla_calibrator import GLAConfig, fit_gla_fold, predict_open_set
from research.eval.metrics import macro_f1

KNOWN = [label for label in PROMPTS if label != "other"]
RESULTS = ROOT / "research/results/patch-reliability-20261202"
HISTORY = ROOT / "research/results/rely-ctx-indep-audit"
MANIFESTS = ROOT / "research/data/manifests"
V2_SHA = "483ac8da1cdb1e4df68277ff3d5063ab7626fd0fa7bbbf9ca8c02a1ff662333d"
V2_METHODS = {
    "raw_global": "fp32-global-gla-oof5",
    "raw_local": "fp32-patch-local-oof5",
    "global_adapter": "fp32-global-adapter-only-oof5",
    "global_adapter_raw_patch": "fp32-patch-adapter-global-oof5",
    "joint": "fp32-patch-adapter-both-oof5",
}
HISTORY_METHODS = {
    "native": "fp32-zeroshot-native", "global_adapter": "global-source-fixed",
    "global_adapter_raw_patch": "patch-adapter-global-source-fixed",
    "patch_local": "patch-local-source-fixed", "joint": "joint-source-fixed",
}


def read_manifest(name):
    with (MANIFESTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def aligned(rows, manifest):
    """Align by ID, then check content identity. File order is not an identity."""
    by_id = {r["id"]: r for r in rows}
    ids = [r["id"] for r in manifest]
    if len(by_id) != len(rows) or len(set(ids)) != len(ids) or by_id.keys() != set(ids):
        raise ValueError("Missing, extra or duplicate prediction/manifest ID")
    ordered = [by_id[i] for i in ids]
    for rec, ref in zip(ordered, manifest):
        if any(rec[k] != ref[k] for k in ("sha256", "domain", "label")):
            raise ValueError(f"Image, domain or label mismatch at {ref['id']}")
    return ordered


def logits(rows):
    # Adapter branches also save raw global cosines. Only z_known/z_other reproduce their ranking.
    known = np.array([[r["z_known"][c] for c in KNOWN] for r in rows])
    other = np.array([r["z_other"] for r in rows])
    if not (np.isfinite(known).all() and np.isfinite(other).all()):
        raise ValueError("Nonfinite archived logit")
    return known, other


def states(labels, decisions):
    return np.where(decisions == "other", "R", np.where(decisions == labels, "C", "W"))


def fixed_counts(labels, decisions, top):
    accepted = decisions != "other"
    wrong = int(np.count_nonzero(accepted & (decisions != labels)))
    correct_top = top == labels
    return dict(n=len(labels), correct=int((decisions == labels).sum()), wrong=wrong,
                rejected=int((~accepted).sum()), top1_correct=int(correct_top.sum()),
                rejected_top1_correct=int((correct_top & ~accepted).sum()),
                coverage=float(accepted.mean()), selective_risk=wrong / int(accepted.sum()) if accepted.any() else None)


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def history_report(out):
    manifest = read_manifest("rely-ctx-indep-final.csv")
    labels = np.array([r["label"] for r in manifest])
    if len(manifest) != 191 or not np.isin(labels, KNOWN).all():
        raise ValueError("Expected the historical 191 known images")
    groups = load_source_groups(manifest, HISTORY / "source-groups.csv")
    hashes = json.loads((HISTORY / "archive-provenance.json").read_text("utf-8"))["files"]
    details = [dict(id=r["id"], sha256=r["sha256"], source_group=groups[r["id"]], label=r["label"]) for r in manifest]
    summary, decisions = {}, {}
    for name, dirname in HISTORY_METHODS.items():
        raw, meta = [(HISTORY / "runs" / dirname / filename).read_bytes() for filename in ("predictions.jsonl", "run.json")]
        for filename, data in (("predictions.jsonl", raw), ("run.json", meta)):
            if hashlib.sha256(data).hexdigest() != hashes[f"{dirname}/{filename}"]:
                raise ValueError(f"Archive hash differs for {dirname}/{filename}")
        rows = aligned([json.loads(line) for line in raw.splitlines()], manifest)
        if name == "native":
            cos = np.array([[r["cos"][c] for c in [*KNOWN, "other"]] for r in rows])
            order = np.argsort(cos, axis=1)
            sorted_cos = np.take_along_axis(cos, order, axis=1)
            top = np.array(KNOWN)[cos[:, :-1].argmax(axis=1)]
            gates = {"other_first": order[:, -1] == len(KNOWN), "cosine": sorted_cos[:, -1] < 0.195,
                     "margin": sorted_cos[:, -1] - sorted_cos[:, -2] < 0.012}
            dec = np.where(np.logical_or.reduce(list(gates.values())), "other", top)
        else:
            cfg = GLAConfig(**json.loads(meta)["source_fixed"])
            dec, prob, score, _ = predict_open_set(*logits(rows), KNOWN, config=cfg)
            top = np.array(KNOWN)[prob.argmax(axis=1)]
            gates = {"knownness": score < cfg.tau_ood, "margin": np.diff(np.sort(prob)[:, -2:], axis=1)[:, 0] < cfg.min_margin}
        if not np.array_equal(dec, [r["decision"] for r in rows]):
            raise ValueError(f"Saved decisions not reproduced for {name}")
        decisions[name] = dec
        summary[name] = fixed_counts(labels, dec, top)
        for j, detail in enumerate(details):
            detail[f"{name}_top1"] = top[j]
            detail[f"{name}_decision"] = dec[j]
            detail[f"{name}_failed_gates"] = "+".join(g for g, failed in gates.items() if failed[j])
    transitions = {}
    for a, b in (("native", "patch_local"), ("native", "joint"), ("patch_local", "joint")):
        left, right = states(labels, decisions[a]), states(labels, decisions[b])
        transitions[f"{a}_to_{b}"] = {i: {j: int(((left == i) & (right == j)).sum()) for j in "CWR"} for i in "CWR"}
    changed = (decisions["native"] == "other") & (states(labels, decisions["patch_local"]) == "W")
    with (RESULTS / "cooccurrence-review.csv").open(encoding="utf-8", newline="") as stream:
        review = list(csv.DictReader(stream))
    expected = {(r["id"], r["sha256"], r["label"], r["patch_local_decision"])
                for r, selected in zip(details, changed) if selected}
    reviewed = {(r["id"], r["sha256"], r["label"], r["competitor"]) for r in review}
    if reviewed != expected or len(review) != len(expected):
        raise ValueError("Visual review does not match all newly accepted errors")
    write_csv(out / "historical-cases.csv", details)
    return {"n_source_groups": len(set(groups.values())), "methods": summary, "transitions": transitions,
            "cooccurrence_review": dict(Counter(r["assessment"] for r in review)),
            "new_wrong_competitors": dict(Counter(decisions["patch_local"][changed]))}


def coverage_curve(labels, domain, probs, knownness, min_margin):
    """Empirical thresholds at each distinct, margin-eligible Context score. Keep entire ties."""
    top = np.array(KNOWN)[probs.argmax(axis=1)]
    eligible = np.diff(np.sort(probs)[:, -2:], axis=1)[:, 0] >= min_margin
    context = (domain == "context") & (labels != "other")
    unknown = labels == "other"
    curve = []
    for tau in np.unique(knownness[eligible & context])[::-1]:
        accept = eligible & (knownness >= tau)
        k = int((context & accept).sum())
        wrong = int((context & accept & (top != labels)).sum())
        curve.append(dict(tau=float(tau), accepted_context=k, n_context=int(context.sum()),
                          wrong_context=wrong, risk=wrong/k, false_accepts=int((accept & unknown).sum()),
                          n_unknown=int(unknown.sum()), false_accepts_near=int((accept & unknown & (domain == "near-ood")).sum()),
                          false_accepts_far=int((accept & unknown & (domain == "far-ood")).sum())))
    return curve


def v2_counts(labels, domains, dec, top):
    return {"known_macro_f1_open_set": macro_f1(labels, dec, KNOWN),
            **{d: fixed_counts(labels[domains == d], dec[domains == d], top[domains == d]) for d in ("clean", "context")},
            **{d: {"n": int((domains == d).sum()), "false_accepts": int(((domains == d) & (dec != "other")).sum())}
               for d in ("near-ood", "far-ood")}}


def v2_report(archive, out):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != V2_SHA:
        raise ValueError("v2 score archive differs from its recorded SHA-256")
    manifest = read_manifest("rely-diag-v2.csv")
    labels = np.array([r["label"] for r in manifest])
    domain = np.array([r["domain"] for r in manifest])
    groups = build_source_groups(manifest)
    grp = np.array([groups[r["id"]] for r in manifest])
    if len(set(r["sha256"] for r in manifest)) != len(manifest):
        raise ValueError("Repeated v2 image hash; revise the development split")
    # Stratify by the four domains. Two of the item-by-domain strata have just one image.
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(labels, domain, grp))
    fold_id = np.zeros(len(labels), dtype=int)
    for i, (train, held) in enumerate(folds, 1):
        if set(grp[train]) & set(grp[held]):
            raise ValueError("Shared source group between fit and evaluation")
        fold_id[held] = i
    cases = [dict(id=r["id"], sha256=r["sha256"], domain=r["domain"], label=r["label"], source_group=g, fold=int(i))
             for r, g, i in zip(manifest, grp, fold_id)]
    fixed, matched, refits, all_points = {}, {}, {}, []
    with tarfile.open(archive, "r:gz") as tf:
        def read_member(name):
            return tf.extractfile(name).read()

        archive_manifest = read_member("rely-diag-v2.csv")
        local_manifest = (MANIFESTS / "rely-diag-v2.csv").read_bytes()
        if local_manifest.replace(b"\r\n", b"\n") != archive_manifest.replace(b"\r\n", b"\n"):
            raise ValueError("Different local and archived v2 manifests")
        reference = json.loads(read_member("patch/joint-source-fixed/run.json"))
        cfg = GLAConfig(**reference["source_fixed"])
        for name, tag in {"native": "fp32-zeroshot-native", **V2_METHODS}.items():
            meta = json.loads(read_member(f"patch/{tag}/run.json"))
            if any(meta[k] != reference[k] for k in ("manifest_sha256", "adapter_sha256", "backbone", "git_commit", "n_patches")):
                raise ValueError(f"v2 run metadata differs for {tag}")
            if meta["manifest_sha256"] != hashlib.sha256(archive_manifest).hexdigest():
                raise ValueError("v2 run points to a different manifest")
            rows = aligned([json.loads(line) for line in read_member(f"patch/{tag}/predictions.jsonl").splitlines()], manifest)
            if name == "native":
                dec = np.array([r["decision"] for r in rows])
                top = np.array([max(KNOWN, key=r["cos"].__getitem__) for r in rows])
            else:
                # In these OOF files the z fields were saved BEFORE any target-fold fit.
                zk, zo = logits(rows)
                dec, probs, score, _ = predict_open_set(zk, zo, KNOWN, config=cfg)
                top = np.array(KNOWN)[probs.argmax(axis=1)]
                if name in ("global_adapter", "joint"):
                    original = "global" if name == "global_adapter" else "joint"
                    old = aligned([json.loads(line) for line in read_member(f"patch/{original}-source-fixed/predictions.jsonl").splitlines()], manifest)
                    if not np.array_equal(dec, [r["decision"] for r in old]):
                        raise ValueError(f"v2 fixed-rule replay differs for {name}")

            fixed[name] = v2_counts(labels, domain, dec, top)
            for j, case in enumerate(cases):
                case[f"{name}_fixed"] = dec[j]
                case[f"{name}_top1"] = top[j]

            if name not in ("raw_global", "raw_local"):
                continue
            points = coverage_curve(labels, domain, probs, score, cfg.min_margin)
            all_points.extend(dict(method=name, **p) for p in points)
            by_count = {p["accepted_context"]: p for p in points}
            n_context = int((domain == "context").sum())
            matched[name] = {str(rate): by_count.get(int(n_context * rate + .5)) for rate in (.30, .40, .60)}

            oof_dec, oof_top = np.empty(len(labels), object), np.empty(len(labels), object)
            fits = []
            for i, (train, held) in enumerate(folds, 1):
                # Equal search budget: relearn T,w,tau,m with no prior change in either arm.
                _, fitted = fit_gla_fold(zk[train], zo[train], labels[train], KNOWN, max_ood_far=0.06, fit_prior=False)
                train_dec, *_ = predict_open_set(zk[train], zo[train], KNOWN, config=fitted)
                n = int((labels[train] == "other").sum())
                fa = int(((labels[train] == "other") & (train_dec != "other")).sum())
                if fa / n > 0.06:
                    raise ValueError(f"Training fold {i} violates empirical FAR constraint")
                fits.append(dict(fold=i, config=asdict(fitted), train_unknown=n, train_false_accepts=fa))
                oof_dec[held], held_probs, _, _ = predict_open_set(zk[held], zo[held], KNOWN, config=fitted)
                oof_top[held] = np.array(KNOWN)[held_probs.argmax(axis=1)]
            refits[name] = dict(pooled=v2_counts(labels, domain, oof_dec, oof_top), folds=fits)
            for j, case in enumerate(cases):
                case[f"{name}_group_oof"] = oof_dec[j]
    write_csv(out / "v2-cases.csv", cases)
    write_csv(out / "risk-coverage.csv", all_points)
    return dict(archive_sha256=V2_SHA, archive_manifest_sha256=reference["manifest_sha256"],
                adapter_recorded_sha256=reference["adapter_sha256"], n_source_groups=len(set(grp)),
                source_config=asdict(cfg), fixed=fixed, matched_context_budgets=matched, grouped_refit=refits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-archive", type=Path, default=RESULTS / "rely-v2-results.tar.gz")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    result = {"historical_191": history_report(args.out), "development_v2": v2_report(args.v2_archive, args.out)}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Replayed 191 historical and 341 v2 images. Results: {args.out}")


if __name__ == "__main__":
    main()
